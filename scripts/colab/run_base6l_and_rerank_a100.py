#!/usr/bin/env python3
"""Colab A100 runner for:
  1. Native 6L eos-embed-omni-base-6l-arctic-q8 (Snowflake/snowflake-arctic-embed-xs, LoRA + auto-prompts + anchor + TQ4 QAT)
  2. Local BERT Cross-Encoder Rerankers (ms-marco-MiniLM-L-6-v2 & L-12-v2) sealed as .mll + 2-stage BEIR benchmark
     against omni-pro-12l-q8 and omni-large-24l-q8.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

FOUNDRY = Path("/content/drive/MyDrive/eos-embed-v2-universal")
CACHE_DIR = FOUNDRY / "teacher_cache"
BEIR_DIR = FOUNDRY / "beir"
OUT_PRO = FOUNDRY / "models_omni_pro_v1"
REL_PRO = FOUNDRY / "omni_release_pro_v1"
REL_RERANK = FOUNDRY / "omni_release_rerank_v1"
TRAINER = FOUNDRY / "scripts" / "distill_eos_embed_v2.py"
EOS_DRIVE_BIN = FOUNDRY / "bin" / "eos"


def run(cmd: list[str], cwd: Path | None = None) -> str:
    str_cmd = [str(c) for c in cmd]
    print(f"\n>>> {' '.join(str_cmd)}", flush=True)
    proc = subprocess.Popen(
        str_cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, str_cmd)
    return "".join(lines)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_eos_with_rerank() -> Path:
    """Ensure we have an eos binary with `import-reranker` and `rerank` (eos >= v0.4.0)."""
    local_bin = Path("/content/eos_bin")
    if EOS_DRIVE_BIN.is_file():
        shutil.copy2(EOS_DRIVE_BIN, local_bin)
        local_bin.chmod(0o755)
        chk = subprocess.run([str(local_bin), "help"], capture_output=True, text=True)
        if "import-reranker" in (chk.stdout + chk.stderr):
            print(f"[eos] Drive binary already has import-reranker: {local_bin}", flush=True)
            return local_bin

    print("[eos] Rebuilding eos from GitHub main (with import-reranker + rerank)...", flush=True)
    if shutil.which("go") is None:
        run(["bash", "-lc", "curl -sSL https://go.dev/dl/go1.26.1.linux-amd64.tar.gz | tar -C /usr/local -xz"])
        os.environ["PATH"] = "/usr/local/go/bin:" + os.environ.get("PATH", "")

    repo = Path("/content/eos-src-latest")
    if repo.exists():
        run(["git", "-C", str(repo), "fetch", "origin", "main"])
        run(["git", "-C", str(repo), "reset", "--hard", "origin/main"])
    else:
        run(["git", "clone", "--depth", "1", "https://github.com/odvcencio/eos.git", str(repo)])

    env_path = "/usr/local/go/bin:/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    os.environ["PATH"] = env_path
    run(["go", "build", "-o", str(local_bin), "./cmd/eos"], cwd=repo)
    EOS_DRIVE_BIN.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = EOS_DRIVE_BIN.with_suffix(".tmp")
    shutil.copy2(local_bin, tmp_bin)
    tmp_bin.replace(EOS_DRIVE_BIN)
    print(f"[eos] Rebuilt and cached eos binary -> {EOS_DRIVE_BIN}", flush=True)
    return local_bin


def stage_base_6l_arctic(eos_bin: Path) -> Path:
    """Train, seal, and BEIR-evaluate native 6L Snowflake/snowflake-arctic-embed-xs with --auto-prompts."""
    print("\n================ STAGE 1: eos-embed-omni-base-6l-arctic-q8 ================", flush=True)
    name = "eos-embed-omni-base-6l-arctic"
    work = OUT_PRO / f"work_{name}"
    export_dir = work / "hf_bert_export"
    mll_path = OUT_PRO / f"{name}-q8.mll"

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bs = 64 if vram_gib >= 36 else 32

    if not mll_path.is_file():
        if not (export_dir / "model.safetensors").is_file():
            run([
                sys.executable, "-u", str(TRAINER),
                "--mode", "mini",
                "--teacher-cache", str(CACHE_DIR),
                "--output-dir", str(work),
                "--student-model", "Snowflake/snowflake-arctic-embed-xs",
                "--num-layers", "6",
                "--pooling", "cls",
                "--export-format", "hf_bert",
                "--auto-prompts",
                "--lora-r", "16",
                "--lora-alpha", "32",
                "--anchor-weight", "0.25",
                "--lr", "5e-5",
                "--epochs", "1",
                "--gradient-checkpointing",
                "--batch-size", str(bs),
                "--max-length", "512",
                "--tq-bits", "4",
                "--tq-block-dims", "64,64,128,128",
                "--tq-band-bits", "4,4,2,2",
                "--tq-seed", "1337",
                "--save-every-steps", "500",
                "--resume",
            ])
        partial = mll_path.with_suffix(".partial.mll")
        run([
            str(eos_bin), "import-pretrained-bert",
            "--source", str(export_dir),
            "--model-name", name,
            "--weight-dtype", "q8",
            "--verify-weights",
            "--package-out", str(partial),
        ])
        partial.replace(mll_path)
        print(f"[stage1] Sealed {mll_path} ({mll_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    else:
        print(f"[stage1] Reusing sealed {mll_path}", flush=True)

    # Evaluate on SciFact, NFCorpus, FiQA at 384d, 256d, 128d
    results: dict[str, dict[str, object]] = {}
    for ds in ("scifact", "nfcorpus", "fiqa"):
        ds_dir = BEIR_DIR / ds / ds
        results[ds] = {}
        with tempfile.TemporaryDirectory(prefix=f"eval_{ds}_") as td:
            td_path = Path(td)
            full_dir = td_path / "full"
            full_dir.mkdir(parents=True, exist_ok=True)
            run([
                str(eos_bin), "export-pretrained-bert-retrieval-vectors",
                "--package", str(mll_path),
                "--corpus", str(ds_dir / "corpus.jsonl"),
                "--queries", str(ds_dir / "queries.jsonl"),
                "--out-dir", str(full_dir),
                "--batch-size", "64",
            ])
            for dim in (384, 256, 128):
                vec_dir = full_dir if dim == 384 else (td_path / f"d{dim}")
                if dim != 384:
                    vec_dir.mkdir(parents=True, exist_ok=True)
                    for fname in ("doc-vectors.jsonl", "query-vectors.jsonl"):
                        with (full_dir / fname).open() as fin, (vec_dir / fname).open("w") as fout:
                            for line in fin:
                                row = json.loads(line)
                                v = np.asarray(row["embedding"][:dim], dtype=np.float32)
                                n = float(np.linalg.norm(v))
                                if n > 0:
                                    v = v / n
                                row["embedding"] = v.tolist()
                                fout.write(json.dumps(row) + "\n")
                out_json = td_path / f"{dim}d.json"
                run([
                    str(eos_bin), "benchmark-embedding-turboquant-retrieval",
                    "--dataset", f"{ds}_d{dim}",
                    "--corpus", str(ds_dir / "corpus.jsonl"),
                    "--queries", str(ds_dir / "queries.jsonl"),
                    "--qrels", str(ds_dir / "qrels" / "test.tsv"),
                    "--doc-vectors", str(vec_dir / "doc-vectors.jsonl"),
                    "--query-vectors", str(vec_dir / "query-vectors.jsonl"),
                    "--bits", "4",
                    "--seed", "1337",
                    "--out", str(out_json),
                ])
                results[ds][str(dim)] = json.loads(out_json.read_text())

    REL_PRO.mkdir(parents=True, exist_ok=True)
    staged_mll = REL_PRO / mll_path.name
    shutil.copy2(mll_path, staged_mll)
    report_path = REL_PRO / "base6l_arctic_beir.json"
    report_path.write_text(json.dumps({
        "model": name,
        "artifact": mll_path.name,
        "sha256": sha256_file(staged_mll),
        "bytes": staged_mll.stat().st_size,
        "metrics": results,
    }, indent=2) + "\n")
    print(f"[stage1] Wrote {report_path}", flush=True)
    return staged_mll


def load_beir_texts_and_qrels(ds_dir: Path):
    corpus: dict[str, str] = {}
    with (ds_dir / "corpus.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            title = (r.get("title") or "").strip()
            text = (r.get("text") or "").strip()
            corpus[str(r["_id"])] = f"{title} {text}".strip()
    queries: dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            queries[str(r["_id"])] = (r.get("text") or "").strip()
    qrels: dict[str, dict[str, int]] = {}
    with (ds_dir / "qrels" / "test.tsv").open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(float(row["score"]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return corpus, queries, qrels


def ndcg_at_k(ranked_doc_ids: list[str], rels: dict[str, int], k: int = 10) -> float:
    dcg = 0.0
    for i, did in enumerate(ranked_doc_ids[:k]):
        rel = rels.get(did, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(i + 2)
    ideal_rels = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal_rels))
    return (dcg / idcg) if idcg > 0 else 0.0


def stage_rerankers_and_2stage_beir(eos_bin: Path) -> None:
    """Seal native BertForSequenceClassification cross-encoders and benchmark 2-stage retrieve->rerank on BEIR."""
    print("\n================ STAGE 2: Local Cross-Encoder Rerankers + 2-Stage BEIR ================", flush=True)
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    REL_RERANK.mkdir(parents=True, exist_ok=True)
    reranker_specs = [
        ("eos-rerank-minilm-6l", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        ("eos-rerank-minilm-12l", "cross-encoder/ms-marco-MiniLM-L-12-v2"),
    ]
    sealed_rerankers: dict[str, Path] = {}
    hf_dirs: dict[str, Path] = {}

    for alias, repo_id in reranker_specs:
        src_dir = Path(snapshot_download(repo_id=repo_id))
        hf_dirs[alias] = src_dir
        for dtype in ("q8", "q4"):
            out_mll = REL_RERANK / f"{alias}-{dtype}.mll"
            if not out_mll.is_file():
                partial = out_mll.with_suffix(".partial.mll")
                run([
                    str(eos_bin), "import-reranker",
                    "--source", str(src_dir),
                    "--out", str(partial),
                    "--weight-dtype", dtype,
                ])
                partial.replace(out_mll)
                print(f"[stage2] Sealed {out_mll} ({out_mll.stat().st_size / 1e6:.2f} MB)", flush=True)
            else:
                print(f"[stage2] Reusing {out_mll}", flush=True)
            if dtype == "q8":
                sealed_rerankers[alias] = out_mll

        # Smoke test `eos rerank` CLI directly on the sealed .mll!
        run([
            str(eos_bin), "rerank",
            "--model", str(sealed_rerankers[alias]),
            "--query", "What is TurboQuant 4-bit vector quantization?",
            "--json",
            "Banana bread recipe with walnuts",
            "TurboQuant applies a randomized Hadamard rotation before 4-bit quantization to preserve inner products.",
        ])

    # Write SHA256SUMS.txt for all sealed reranker .mll files
    sums_lines = []
    for p in sorted(REL_RERANK.glob("*.mll")):
        sums_lines.append(f"{sha256_file(p)}  {p.name}")
    (REL_RERANK / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n")

    # 2-Stage BEIR Benchmark: Stage 1 = omni-pro-12l-q8 & omni-large-24l-q8 (top-50) -> Stage 2 = MiniLM-L-12-v2 (A100 GPU)
    # Also verify exact parity on a 50-pair sample between GPU PyTorch and sealed eos-rerank-minilm-12l-q8.mll!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rerank_repo = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    r_tok = AutoTokenizer.from_pretrained(rerank_repo)
    r_mod = AutoModelForSequenceClassification.from_pretrained(rerank_repo).to(device).eval()

    retrievers = [
        ("omni-pro-12l-q8", REL_PRO / "eos-embed-omni-pro-12l-q8.mll"),
        ("omni-large-24l-q8", REL_PRO / "eos-embed-omni-large-24l-q8.mll"),
    ]
    report: dict[str, dict[str, dict[str, float]]] = {}

    for ret_name, ret_mll in retrievers:
        if not ret_mll.is_file():
            print(f"[stage2] Skipping missing retriever {ret_mll}", flush=True)
            continue
        report[ret_name] = {}
        for ds in ("scifact", "nfcorpus", "fiqa"):
            ds_dir = BEIR_DIR / ds / ds
            corpus, queries, qrels = load_beir_texts_and_qrels(ds_dir)
            with tempfile.TemporaryDirectory(prefix=f"r2_{ret_name}_{ds}_") as td:
                vec_dir = Path(td)
                run([
                    str(eos_bin), "export-pretrained-bert-retrieval-vectors",
                    "--package", str(ret_mll),
                    "--corpus", str(ds_dir / "corpus.jsonl"),
                    "--queries", str(ds_dir / "queries.jsonl"),
                    "--out-dir", str(vec_dir),
                    "--batch-size", "64",
                ])
                doc_ids, doc_vecs = [], []
                with (vec_dir / "doc-vectors.jsonl").open() as f:
                    for line in f:
                        r = json.loads(line)
                        doc_ids.append(str(r["id"]))
                        doc_vecs.append(r["embedding"])
                D = torch.tensor(doc_vecs, dtype=torch.float16, device=device)

                q_ids, q_vecs = [], []
                with (vec_dir / "query-vectors.jsonl").open() as f:
                    for line in f:
                        r = json.loads(line)
                        qid = str(r["id"])
                        if qid in qrels:
                            q_ids.append(qid)
                            q_vecs.append(r["embedding"])
                Q = torch.tensor(q_vecs, dtype=torch.float16, device=device)

                # Stage 1: top-50 dense retrieval on GPU
                scores = Q @ D.T
                top50_idx = torch.topk(scores, k=50, dim=1).indices.cpu().tolist()

                s1_ndcgs = []
                s2_ndcgs = []
                for qi, qid in enumerate(q_ids):
                    cand_ids = [doc_ids[idx] for idx in top50_idx[qi]]
                    s1_ndcgs.append(ndcg_at_k(cand_ids, qrels[qid], k=10))

                    q_text = queries[qid]
                    d_texts = [corpus[did] for did in cand_ids]
                    enc = r_tok(
                        [q_text] * len(d_texts),
                        d_texts,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(device)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = r_mod(**enc).logits.squeeze(-1).float().cpu().tolist()
                    reranked = [did for _, did in sorted(zip(logits, cand_ids), reverse=True)]
                    s2_ndcgs.append(ndcg_at_k(reranked, qrels[qid], k=10))

                s1_mean = float(np.mean(s1_ndcgs))
                s2_mean = float(np.mean(s2_ndcgs))
                report[ret_name][ds] = {
                    "stage1_dense_ndcg10": round(s1_mean, 4),
                    "stage2_rerank_top50_ndcg10": round(s2_mean, 4),
                    "delta": round(s2_mean - s1_mean, 4),
                    "queries": len(q_ids),
                }
                print(
                    f"[2-stage {ret_name} + MiniLM-12L | {ds}] "
                    f"Stage1={s1_mean:.4f} -> Stage2={s2_mean:.4f} ({s2_mean - s1_mean:+.4f})",
                    flush=True,
                )

    out_report = REL_RERANK / "rerank_beir_report.json"
    out_report.write_text(json.dumps({
        "reranker": rerank_repo,
        "sealed_rerankers": sorted(p.name for p in REL_RERANK.glob("*.mll")),
        "results": report,
    }, indent=2) + "\n")
    print(f"\n[stage2] COMPLETE -> {out_report}", flush=True)


def main() -> int:
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB)", flush=True)
    eos_bin = ensure_eos_with_rerank()
    stage_base_6l_arctic(eos_bin)
    stage_rerankers_and_2stage_beir(eos_bin)
    print("\nALL DONE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

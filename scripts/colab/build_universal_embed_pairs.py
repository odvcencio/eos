#!/usr/bin/env python3
"""Build a balanced 4-pillar universal ("Embed Anything") retrieval & similarity corpus.

Pillars (default weights = 0.40 / 0.25 / 0.20 / 0.15):
  1. passage (40%): Web & knowledge search queries + passages
     (MS MARCO / Natural Questions / GooAQ via Hugging Face streaming)
  2. nli (25%): Symmetric semantic similarity, paraphrase & clustering triplets
     (All-NLI / Quora Duplicates / SNLI via Hugging Face streaming)
  3. qa (20%): Technical docs, Q&A, and general encyclopedia knowledge
     (StackExchange Duplicates / Wiki-Sections / Simple-Wiki via Hugging Face streaming)
  4. code (15%): Multi-language source code retrieval pairs
     (from `--code-pairs` JSONL emitted by `eos-code-corpus --mode embed-pairs`,
      with clean fallback redistribution if `--code-pairs` has fewer rows or is omitted)

Enforces strict normalized SHA-256 leakage checks against held-out BEIR eval directories
(scifact, nfcorpus, fiqa) and writes both the shuffled training JSONL and a sibling
`*.manifest.json` provenance summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "eos.colab.universal_embed_pairs.v1"

DEFAULT_WEIGHTS = {
    "passage": 0.40,
    "nli": 0.25,
    "qa": 0.20,
    "code": 0.15,
}

# Ordered streaming HF candidates per pillar. Each spec is (repo, config_or_None, split, extractor_kind).
HF_PILLAR_CANDIDATES: dict[str, list[tuple[str, str | None, str, str]]] = {
    "passage": [
        ("sentence-transformers/msmarco-bm25", "triplet", "train", "triplet"),
        ("sentence-transformers/msmarco-bm25", "triplet-hard", "train", "triplet"),
        ("sentence-transformers/natural-questions", "pair", "train", "pair"),
        ("sentence-transformers/gooaq", "pair", "train", "pair"),
    ],
    "nli": [
        ("sentence-transformers/all-nli", "triplet", "train", "triplet"),
        ("sentence-transformers/all-nli", "pair-score", "train", "pair_score"),
        ("sentence-transformers/quora-duplicates", "triplet", "train", "triplet"),
        ("sentence-transformers/quora-duplicates", "pair", "train", "pair"),
    ],
    "qa": [
        ("sentence-transformers/stackexchange-duplicates", "title-title-pair", "train", "pair"),
        ("sentence-transformers/stackexchange-duplicates", "post-post-pair", "train", "pair"),
        ("sentence-transformers/simple-wiki", "pair", "train", "pair"),
        ("sentence-transformers/eli5", "pair", "train", "pair"),
    ],
}

FORBIDDEN_BEIR_DATASETS = frozenset({"scifact", "nfcorpus", "fiqa"})


def normalize_text(text: str) -> str:
    return " ".join(str(text or "").replace("\r\n", "\n").split()).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_beir_leakage_hashes(beir_dirs: list[Path]) -> tuple[set[str], dict[str, int]]:
    blocked_hashes: set[str] = set()
    counts: dict[str, int] = {}
    for bdir in beir_dirs:
        if not bdir.exists():
            raise FileNotFoundError(f"BEIR eval directory not found: {bdir}")
        ds_name = bdir.name.lower()
        ds_count = 0
        for fname in ("queries.jsonl", "corpus.jsonl"):
            fpath = bdir / fname
            if not fpath.exists():
                continue
            with fpath.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    title = str(row.get("title") or "").strip()
                    text = str(row.get("text") or row.get("query") or "").strip()
                    if text:
                        blocked_hashes.add(sha256_text(text))
                        ds_count += 1
                    if title and text:
                        blocked_hashes.add(sha256_text(f"{title}\n{text}"))
                        ds_count += 1
        counts[ds_name] = ds_count
    return blocked_hashes, counts


def clean_row(
    query: str,
    positive: str,
    negatives: list[str],
    *,
    source: str,
    dataset: str,
    pair_type: str,
    language: str = "en",
) -> dict[str, Any] | None:
    q = normalize_text(query)
    p = normalize_text(positive)
    if len(q) < 4 or len(p) < 4 or q == p:
        return None
    negs = [normalize_text(n) for n in negatives if len(normalize_text(n)) >= 4]
    negs = [n for n in dict.fromkeys(negs) if n != q and n != p][:7]
    return {
        "source": source,
        "dataset": dataset,
        "split": "train",
        "pair_type": pair_type,
        "language": language,
        "query": q,
        "positive": p,
        "negatives": negs,
        "sha256": sha256_text(q + "\n" + p),
    }


def extract_hf_row(row: dict[str, Any], kind: str, source: str, dataset: str) -> dict[str, Any] | None:
    if kind == "pair_score":
        score = row.get("score")
        if score is not None and float(score) < 0.75:
            return None
        q = row.get("sentence1") or row.get("anchor") or row.get("query") or ""
        p = row.get("sentence2") or row.get("positive") or row.get("passage") or ""
        return clean_row(q, p, [], source=source, dataset=dataset, pair_type=f"{source}_pair")

    q = (
        row.get("query")
        or row.get("anchor")
        or row.get("question")
        or row.get("question1")
        or row.get("title")
        or row.get("title1")
        or row.get("post1")
        or row.get("wiki")
        or row.get("sentence1")
        or row.get("premise")
        or ""
    )
    p = (
        row.get("positive")
        or row.get("answer")
        or row.get("passage")
        or row.get("document")
        or row.get("text")
        or row.get("title2")
        or row.get("post2")
        or row.get("simple")
        or row.get("question2")
        or row.get("sentence2")
        or row.get("entailment")
        or ""
    )
    negs: list[str] = []
    if "negative" in row and row["negative"]:
        if isinstance(row["negative"], list):
            negs.extend(str(x) for x in row["negative"])
        else:
            negs.append(str(row["negative"]))
    if "negatives" in row and isinstance(row["negatives"], list):
        negs.extend(str(x) for x in row["negatives"])
    if "contradiction" in row and row["contradiction"]:
        negs.append(str(row["contradiction"]))
    pair_type = f"{source}_triplet" if negs else f"{source}_pair"
    return clean_row(str(q), str(p), negs, source=source, dataset=dataset, pair_type=pair_type)


def iter_local_jsonl(paths: list[Path], default_source: str, seed: int) -> Iterator[dict[str, Any]]:
    buf: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            print(f"[warn] local JSONL not found, skipping: {path}", file=sys.stderr)
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                src = str(obj.get("source") or default_source).strip().lower()
                ds = str(obj.get("dataset") or obj.get("repo") or path.stem)
                lang = str(obj.get("language") or ("en" if src != "code" else "code"))
                pt = str(obj.get("pair_type") or f"{src}_pair")
                row = clean_row(
                    str(obj.get("query") or ""),
                    str(obj.get("positive") or ""),
                    [str(x) for x in (obj.get("negatives") or [])],
                    source=src,
                    dataset=ds,
                    pair_type=pt,
                    language=lang,
                )
                if row is not None:
                    buf.append(row)
    rng = random.Random(seed)
    rng.shuffle(buf)
    yield from buf


def collect_hf_pillar(
    pillar: str,
    quota: int,
    *,
    blocked_hashes: set[str],
    seen_pair_hashes: set[str],
    seed: int,
    stats: dict[str, Any],
) -> list[dict[str, Any]]:
    if quota <= 0:
        return []
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "the `datasets` package is required for HF streaming unless --offline-only is used"
        ) from exc

    collected: list[dict[str, Any]] = []
    candidates = HF_PILLAR_CANDIDATES.get(pillar, [])
    if not candidates:
        return collected

    per_candidate_cap = max(1, (quota + len(candidates) - 1) // len(candidates))
    # Run multiple passes with remaining deficit so early failures don't starve the pillar.
    streams: list[tuple[str, str | None, str, str]] = list(candidates)
    for idx, (repo, cfg, split, kind) in enumerate(streams):
        if len(collected) >= quota:
            break
        remaining = quota - len(collected)
        # Allow later surviving streams to fill the full remaining quota.
        target_for_stream = remaining if idx == len(streams) - 1 else min(remaining, max(per_candidate_cap, remaining // max(1, len(streams) - idx)))
        label = f"{repo}:{cfg or 'default'}"
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            ds = ds.shuffle(seed=seed + idx, buffer_size=4096)
        except Exception as exc:
            print(f"[warn] skipping HF stream {label}: {exc}", file=sys.stderr)
            stats["skipped_hf_streams"].append({"stream": label, "error": str(exc)})
            continue

        added = 0
        scanned = 0
        max_scan = max(target_for_stream * 8, 5000)
        for raw in ds:
            scanned += 1
            if scanned > max_scan or added >= target_for_stream or len(collected) >= quota:
                break
            item = extract_hf_row(raw, kind, source=pillar, dataset=label)
            if item is None:
                continue
            if not accept_row(item, blocked_hashes, seen_pair_hashes, stats):
                continue
            collected.append(item)
            added += 1
            stats["by_dataset"][label] += 1
        print(f"[pillar {pillar}] {label}: +{added} rows (total {len(collected)}/{quota})", file=sys.stderr)
    return collected


def accept_row(
    item: dict[str, Any],
    blocked_hashes: set[str],
    seen_pair_hashes: set[str],
    stats: dict[str, Any],
) -> bool:
    ds_low = item["dataset"].lower()
    if any(bad in ds_low for bad in FORBIDDEN_BEIR_DATASETS):
        stats["dropped_forbidden_dataset"] += 1
        return False
    qh = sha256_text(item["query"])
    ph = sha256_text(item["positive"])
    if qh in blocked_hashes or ph in blocked_hashes:
        stats["dropped_beir_collision"] += 1
        return False
    safe_negs = [n for n in item["negatives"] if sha256_text(n) not in blocked_hashes]
    if len(safe_negs) < len(item["negatives"]):
        stats["dropped_beir_collision"] += len(item["negatives"]) - len(safe_negs)
    item["negatives"] = safe_negs

    pair_key = item["sha256"]
    if pair_key in seen_pair_hashes:
        stats["dropped_duplicates"] += 1
        return False
    seen_pair_hashes.add(pair_key)
    return True


def compute_quotas(target_rows: int, weights: dict[str, float]) -> dict[str, int]:
    total_w = sum(max(0.0, v) for v in weights.values())
    if total_w <= 0:
        raise ValueError("pillar weights must sum to > 0")
    quotas: dict[str, int] = {}
    assigned = 0
    keys = list(weights.keys())
    for k in keys[:-1]:
        q = int(round(target_rows * (max(0.0, weights[k]) / total_w)))
        quotas[k] = q
        assigned += q
    quotas[keys[-1]] = max(0, target_rows - assigned)
    return quotas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output universal pairs JSONL path.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path (default: <out>.manifest.json).")
    parser.add_argument("--target-rows", type=int, default=150000, help="Total training pairs to emit.")
    parser.add_argument("--code-pairs", type=Path, action="append", default=[], help="JSONL emitted by `eos-code-corpus --mode embed-pairs`.")
    parser.add_argument(
        "--local-jsonl",
        action="append",
        default=[],
        help="Optional offline JSONL inputs formatted as `<source>:<path>` (e.g. `passage:/tmp/p.jsonl`).",
    )
    parser.add_argument("--offline-only", action="store_true", help="Do not stream from Hugging Face; use only --local-jsonl / --code-pairs.")
    parser.add_argument(
        "--beir-eval-dirs",
        type=Path,
        nargs="*",
        default=[],
        help="Held-out BEIR eval directories (scifact, nfcorpus, fiqa) for SHA-256 text-hash leakage rejection.",
    )
    parser.add_argument("--passage-weight", type=float, default=DEFAULT_WEIGHTS["passage"])
    parser.add_argument("--nli-weight", type=float, default=DEFAULT_WEIGHTS["nli"])
    parser.add_argument("--qa-weight", type=float, default=DEFAULT_WEIGHTS["qa"])
    parser.add_argument("--code-weight", type=float, default=DEFAULT_WEIGHTS["code"])
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weights = {
        "passage": args.passage_weight,
        "nli": args.nli_weight,
        "qa": args.qa_weight,
        "code": args.code_weight,
    }
    quotas = compute_quotas(args.target_rows, weights)
    blocked_hashes, beir_counts = load_beir_leakage_hashes(args.beir_eval_dirs)

    stats: dict[str, Any] = {
        "dropped_forbidden_dataset": 0,
        "dropped_beir_collision": 0,
        "dropped_duplicates": 0,
        "by_source": Counter(),
        "by_dataset": Counter(),
        "skipped_hf_streams": [],
    }
    seen_pair_hashes: set[str] = set()
    rows_by_pillar: dict[str, list[dict[str, Any]]] = {k: [] for k in DEFAULT_WEIGHTS}

    # 1. Load optional local pillar files first (useful for offline tests or custom curated sets).
    local_by_source: dict[str, list[Path]] = {k: [] for k in DEFAULT_WEIGHTS}
    for spec in args.local_jsonl:
        if ":" not in spec:
            raise SystemExit(f"--local-jsonl must use `<source>:<path>`, got {spec!r}")
        src, raw_path = spec.split(":", 1)
        src = src.strip().lower()
        if src not in local_by_source:
            raise SystemExit(f"unknown source {src!r} in --local-jsonl (expected {list(local_by_source)})")
        local_by_source[src].append(Path(raw_path))
    if args.code_pairs:
        local_by_source["code"].extend(args.code_pairs)

    for pillar, paths in local_by_source.items():
        if not paths:
            continue
        cap = quotas[pillar] if args.code_pairs or args.offline_only else quotas[pillar]
        for item in iter_local_jsonl(paths, pillar, seed=args.seed):
            if len(rows_by_pillar[pillar]) >= cap:
                break
            if not accept_row(item, blocked_hashes, seen_pair_hashes, stats):
                continue
            rows_by_pillar[pillar].append(item)
            stats["by_dataset"][item["dataset"]] += 1

    # 2. Fill remaining quotas for HF pillars (and backfill any code deficit proportionally across text pillars).
    code_shortfall = max(0, quotas["code"] - len(rows_by_pillar["code"]))
    if code_shortfall > 0 and not args.offline_only:
        non_code_total = weights["passage"] + weights["nli"] + weights["qa"]
        if non_code_total > 0:
            quotas["passage"] += int(round(code_shortfall * (weights["passage"] / non_code_total)))
            quotas["nli"] += int(round(code_shortfall * (weights["nli"] / non_code_total)))
            quotas["qa"] = max(quotas["qa"], args.target_rows - len(rows_by_pillar["code"]) - quotas["passage"] - quotas["nli"])

    if not args.offline_only:
        for idx, pillar in enumerate(("passage", "nli", "qa")):
            need = max(0, quotas[pillar] - len(rows_by_pillar[pillar]))
            if need > 0:
                extra = collect_hf_pillar(
                    pillar,
                    need,
                    blocked_hashes=blocked_hashes,
                    seen_pair_hashes=seen_pair_hashes,
                    seed=args.seed + idx * 101,
                    stats=stats,
                )
                rows_by_pillar[pillar].extend(extra)

    all_rows: list[dict[str, Any]] = []
    for pillar, bucket in rows_by_pillar.items():
        stats["by_source"][pillar] = len(bucket)
        all_rows.extend(bucket)

    if not all_rows:
        raise SystemExit("no universal pairs collected")

    rng = random.Random(args.seed)
    rng.shuffle(all_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest_path = args.manifest or Path(f"{args.out}.manifest.json")
    manifest = {
        "schema": SCHEMA,
        "output_jsonl": str(args.out),
        "output_sha256": sha256_file(args.out),
        "target_rows": int(args.target_rows),
        "total_rows": len(all_rows),
        "quotas": quotas,
        "counts_by_source": dict(stats["by_source"]),
        "counts_by_dataset": dict(stats["by_dataset"]),
        "leakage_guard": {
            "beir_eval_dirs_checked": beir_counts,
            "dropped_forbidden_dataset": int(stats["dropped_forbidden_dataset"]),
            "dropped_beir_collision": int(stats["dropped_beir_collision"]),
            "dropped_duplicates": int(stats["dropped_duplicates"]),
        },
        "skipped_hf_streams": stats["skipped_hf_streams"],
        "seed": int(args.seed),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(all_rows):,} universal rows -> {args.out} (manifest: {manifest_path})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

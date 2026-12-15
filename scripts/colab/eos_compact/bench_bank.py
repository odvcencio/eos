"""Evaluate the same public QA protocol on Colab with group-quantized factors."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch

from bank import coefficients, install, read_bank
from check_gates import rows
from evaluate_lm import paired_delta, requests_for, summary
from gates import encode, predict
from qa_common import load_base, source_id
from tasks import render


def manual(use, gates, codes, context):
    if use == "base":
        return {}
    if use == "auto":
        return predict(gates, codes, context)[1] if gates else {}
    selected = use.split(",")
    if not set(selected) <= set(gates) or not 1 <= len(selected) <= 2:
        raise ValueError(f"invalid explicit selection {use}")
    return {name: 1.0 / len(selected) for name in selected}


@torch.inference_mode()
def infer(args):
    torch.set_float32_matmul_precision("highest")
    model, tok = load_base(args.base, quantize=args.rounding == "training")
    if args.rounding != "training":
        from deployment import apply_rounding

        apply_rounding(model, args.rounding == "x86")
    model.eval()
    bank = {}
    digests = {}
    for folder in args.bank:
        names = sorted(p.parent.name for p in folder.glob("*/needle_spec.json"))
        if not names or set(names) & set(bank):
            raise ValueError("empty bank or duplicate")
        bank.update(read_bank(folder, args.base, names, bits=args.bits))
        for name in names:
            for file in ("needle_spec.json", "adapter_model.safetensors"):
                digests[name + "/" + file] = hashlib.sha256((folder / name / file).read_bytes()).hexdigest()
    signal = install(model, bank) if bank else [None]
    gates = {name: spec["token_gate"] for name, (spec, _) in bank.items()}
    ranks = {name: spec["rank"] for name, (spec, _) in bank.items()}
    for file in args.cases:
        examples = rows(file)
        codes = list(encode(tok, examples))
        questions = [e.ids for e in tok.encode_batch_fast([render(x) for x in examples])]
        wanted = requests_for(examples, None, args.ablate)
        packed = defaultdict(list)
        for mode, i, request in wanted:
            chosen = manual(request["use"], gates, codes[i], request["context"])
            # Group identical requests across routing modes. No state is shared
            # across different prompts or sets of factors.
            packed[i, tuple(sorted(chosen.items())), request["max_tokens"]].append(mode)
        jobs = sorted(packed, key=lambda key: len(questions[key[0]]))
        out = defaultdict(dict)
        t0 = time.monotonic()
        for k in range(0, len(jobs), args.batch):
            group = jobs[k : k + args.batch]
            prompts = [questions[i] for i, _, _ in group]
            lengths = [len(p) for p in prompts]
            n = max(lengths)
            limit = max(z[2] for z in group)
            if n + limit > 512:
                raise ValueError("question too long")
            x = torch.tensor(
                [p + [0] * (n + limit - len(p)) for p in prompts], device="cuda", dtype=torch.int32
            )
            pos = torch.tensor(lengths, device="cuda")
            batch = torch.arange(len(group), device="cuda")
            end = pos + torch.tensor([z[2] for z in group], device="cuda")
            active = torch.ones_like(pos, dtype=torch.bool)
            signal[0] = (
                coefficients([dict(z[1]) for z in group], ranks) if any(z[1] for z in group) else None
            )
            for t in range(limit):
                h = model(x[:, : n + t], hidden_only=True)
                token = model.lm_head(h[batch, pos - 1]).argmax(-1).int()
                active &= (token > 2) & (pos < end)
                if not active.any():
                    break
                # Inactive positions can equal the total capacity.
                writing = batch[active]
                x[writing, pos[active]] = token[active]
                pos += active.long()
            decoded = x.cpu().tolist()
            for j, (key, stop) in enumerate(zip(group, pos.tolist())):
                i, pairs, _ = key
                answer = tok.decode(decoded[j][lengths[j] : stop]).strip()
                if any(bank[tag][0].get("completion") == "answer_suffix_v1" for tag, _ in pairs):
                    answer = (
                        answer.split("=>")[1].strip()
                        if (stop - lengths[j] < key[2] and answer.count("=>") == 1)
                        else ""
                    )
                for mode in packed[key]:
                    out[mode][i] = {"answer": answer, "active": [{"id": n, "weight": w} for n, w in pairs]}
        assert len(out["auto"]) == len(examples)
        report = {
            "cases_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "base": source_id(args.base),
            "rounding": args.rounding,
            "adapter_files": digests,
            "format": "simulated Q4 base, " + str(args.bits) + "-bit adapters",
            "scores": {mode: summary(examples, outputs) for mode, outputs in out.items()},
        }
        if "base" in out:
            report["paired_vs_base"] = paired_delta(examples, out["base"], out["auto"])
        path = args.out / (file.stem + ".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps({**report, "outputs": out}, ensure_ascii=False, allow_nan=False))
        print(
            str(path),
            round(time.monotonic() - t0, 2),
            {k: (v["exact"], v["selection_correct"]) for k, v in report["scores"]["auto"].items()},
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("instruction"))
    ap.add_argument("--bank", nargs="*", type=Path, default=[])
    ap.add_argument("--cases", nargs="+", type=Path, default=[Path("examples/test.jsonl")])
    ap.add_argument("--bits", type=int, choices=(0, 4, 8), default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--rounding", choices=("training", "weights", "x86"), default="training")
    infer(ap.parse_args())

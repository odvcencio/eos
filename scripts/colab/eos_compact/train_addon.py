"""Train or update one needle offline. The source bank and base remain frozen."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import unicodedata

import torch

from bank import coefficients, install, new_state, read_bank, warm_start
from check_gates import rows
from qa_common import answer_loss, load_base, read_cases, source_id, tensors, tokenize_supervised
from robust_gates import fit_gates, report
from tasks import QA, SEED
from train_needles import dev_metrics, save_adapter


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(samples, tok, ranks, limit):
    items = list(tokenize_supervised(samples, tok, limit))
    if len(items) != len(samples):
        raise ValueError("example too long for --length")
    x, y = tensors([(a, b) for _, a, b in items], limit)
    shares = [{tag: 1.0 / len(item["tags"]) for tag in item["tags"]} for item in samples]
    return x.cuda(), y.cuda(), coefficients(shares, ranks)


def document_key(item):
    # A classification prompt can repeat across documents. The passage
    # itself must not reappear in development under a new instruction.
    text = item.get("context") or item["question"]
    return unicodedata.normalize("NFKC", " ".join(text.split())).casefold()


def train(args):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    if not re.fullmatch("[a-z][a-z0-9_-]{0,62}", args.id) or args.id in ("base", "auto"):
        raise ValueError("invalid id")
    if not 0 < args.rank <= 128 or not args.alpha > 0 or not 0 < args.length <= 512:
        raise ValueError("invalid adapter settings")
    dest = args.out / "adapters" / args.id
    if dest.exists() or ((args.bank / args.id).exists() and not args.refresh):
        raise FileExistsError("use a new adapter ID or destination")
    if args.refresh and (
        args.neighbor or args.probe_positive or args.requires_context or args.out.exists()
    ):
        raise ValueError("refresh uses the existing probe and requires a new destination")
    train = rows(args.train)
    valid = rows(args.dev)
    if not train or not valid or set(map(document_key, train)) & set(map(document_key, valid)):
        raise ValueError("need nonempty disjoint documents or standalone questions")
    for case in train + valid:
        tags = case["tags"]
        if (
            not case["question"]
            or not case["answer"]
            or args.id not in tags
            or len(tags) > 2
            or len(set(tags)) != len(tags)
            or not all(re.fullmatch("[a-z][a-z0-9_-]{0,62}", n) for n in tags)
        ):
            raise ValueError("need new id and at most one existing partner in every training label")
    partners = sorted({name for ex in train + valid for name in ex["tags"]} - {args.id})
    bank = read_bank(args.bank, args.base, partners)
    ranks = {n: spec["rank"] for n, (spec, _) in bank.items()}
    ranks[args.id] = args.rank
    model, tok = load_base(args.base, quantize=True)
    signal = install(model, bank, args.rank, args.alpha)
    params = [p for p in model.parameters() if p.requires_grad]
    print("new trainable parameters", sum(p.numel() for p in params), "frozen partners", partners)
    before = {p.name + ":" + p.parent.name: digest(p) for p in args.bank.glob("*/*") if p.is_file()}
    history = {
        "base": source_id(args.base),
        "bank": before,
        "train": digest(args.train),
        "dev": digest(args.dev),
        "id": args.id,
        "scores": [],
    }
    if args.refresh:
        prior, weights = read_bank(args.bank, args.base, [args.id], bits=0)[args.id]
        if (
            prior["rank"] != args.rank
            or prior["alpha"] != args.alpha
            or prior.get("completion") != args.completion
        ):
            raise ValueError("update must preserve rank, scale and answer protocol")
        warm_start(model, weights)
        gates = {args.id: prior["token_gate"]}
        calibration = valid + read_cases("dev")
        history["updated_from"] = digest(args.bank / args.id / "adapter_model.safetensors")
    else:
        negatives = rng.sample(read_cases("specialists"), 16000)
        for line in (QA / "instructions.jsonl").open():
            if rng.random() < 0.04:
                negatives.append(json.loads(line))
        calibration = valid + read_cases("dev")
        if args.probe_positive:
            # A new task may cover kinds previously assigned to the bare LM.
            claimed = set(args.probe_positive)
            negatives = [x for x in negatives if x["kind"] not in claimed]
            calibration = [{**x, "tags": [args.id]} if x["kind"] in claimed else x for x in calibration]
        for neighbor in args.neighbor:
            # Give the probe closely related requests it must leave to its neighbor.
            # Include mixed positives, without training the LoRA on the other dataset.
            for split, dst in [("train", negatives), ("dev", calibration)]:
                for ex in read_cases(neighbor + "_" + split):
                    dst.append(
                        {
                            "question": ex["question"],
                            "tags": ex["tags"],
                            "context": "present" if ex["context"] else "",
                        }
                    )
        gates = fit_gates([args.id], train + negatives, calibration, tok, cap=256)
    if args.requires_context:
        if any(not ex.get("context", "").strip() for ex in train + valid):
            raise ValueError("document needle requires a passage in every supervised example")
        gates[args.id]["requires_context"] = True
    report(gates, calibration, tok, args.out)
    data = prepare(train, tok, ranks, args.length)
    dev = prepare(valid, tok, ranks, args.length)
    optimizer = torch.optim.AdamW(params, fused=True, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    single = [i for i, x in enumerate(train) if len(x["tags"]) == 1]
    if not single:
        raise ValueError("include single-task cases")
    if args.vary_scale and partners:
        raise ValueError("vary-scale requires a single new needle")
    step, best = 0, -1.0
    total = sum(
        math.ceil((len(single) if i < args.warm else len(train)) / args.batch) for i in range(args.epochs)
    )
    print(Counter(tuple(ex["tags"]) for ex in train))
    for epoch in range(args.epochs):
        indices = single.copy() if epoch < args.warm else list(range(len(train)))
        rng.shuffle(indices)
        losses = []
        for ix in torch.tensor(indices, device="cuda").split(args.batch):
            step += 1
            t = step / total
            optimizer.param_groups[0]["lr"] = (
                args.lr * min(1.0, t / 0.06) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(t * math.pi)))
            )
            x, y, signal[0] = (v[ix] for v in data)
            if args.vary_scale:
                # The same frozen skill will later participate at half strength.
                half = torch.rand((len(ix), 1, 1), device="cuda") < 0.35
                signal[0] = signal[0] * torch.where(half, 0.5, 1.0)
            optimizer.zero_grad(set_to_none=True)
            loss = answer_loss(model, x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            losses.append(loss.detach())
        avg = torch.stack(losses).mean().item()
        if not math.isfinite(avg):
            raise FloatingPointError(epoch)
        metrics = dev_metrics(model, signal, dev, valid)
        objective = sum(metrics.values()) / len(metrics)
        record = {"epoch": epoch + 1, "train": avg, "dev": metrics}
        if objective > best:
            save_adapter(
                dest,
                args.id,
                history["base"],
                new_state(model),
                args.rank,
                args.alpha,
                gates[args.id],
                args.completion,
            )
            best = objective
            record["saved"] = True
        print(record)
        history["scores"].append(record)
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
    if before != {p.name + ":" + p.parent.name: digest(p) for p in args.bank.glob("*/*") if p.is_file()}:
        raise RuntimeError("bank files changed while adding a plug-in")
    if history["base"] != source_id(args.base):
        raise RuntimeError("base files changed")
    if args.refresh:
        for path in sorted(args.bank.glob("*/needle_spec.json")):
            if path.parent.name != args.id:
                shutil.copytree(path.parent, dest.parent / path.parent.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=Path("robust/adapters"))
    ap.add_argument("--base", type=Path, default=Path("instruction"))
    ap.add_argument("--out", type=Path, default=Path("expanded"))
    ap.add_argument(
        "--refresh", action="store_true", help="continue a matching needle and preserve its gate"
    )
    ap.add_argument("--requires-context", action="store_true")
    ap.add_argument(
        "--probe-positive", nargs="+", help="reassign these existing example kinds to the new gate"
    )
    ap.add_argument(
        "--neighbor", action="append", default=[], choices=["news", "review", "plain_news", "plain_review"]
    )
    ap.add_argument("--vary-scale", action="store_true")
    ap.add_argument("--completion", choices=["answer_suffix_v1"])
    ap.add_argument("--length", type=int, default=96)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warm", type=int, default=6)
    ap.add_argument("--batch", type=int, default=80)
    train(ap.parse_args())

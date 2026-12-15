"""Fit an EOS Qwen4 readout LoRA and a supervised numeric cross-attention head."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from prepare_qwen4_trajectories import verified_trajectories


def pointer_logits(hidden, query, keys, counts, w):
    """hidden:[B,H] query:[B,Q] keys:[B,G,F] counts:[B,G] w:[F,H+Q] -> [B,G+1]."""
    x = torch.cat([F.normalize(hidden.float(), dim=-1), query.float()], dim=-1)
    scores = torch.bmm(keys.float(), (x @ w.float().T).unsqueeze(-1)).squeeze(-1)
    scores = scores + torch.log(counts.float().clamp(min=1.0))
    scores = scores.masked_fill(counts <= 0, float("-inf"))
    null = torch.zeros(scores.shape[0], 1, dtype=scores.dtype, device=scores.device)
    return torch.cat([scores, null], dim=-1)


def tensors(rows, device):
    x = torch.tensor([r["hidden"] for r in rows], device=device, dtype=torch.float32)
    z = torch.tensor([r["logits"] for r in rows], device=device, dtype=torch.float32)
    y = torch.tensor([r["target"] for r in rows], device=device, dtype=torch.long)
    if (x.shape != (len(rows), 2048) or z.shape != (len(rows), 10)
            or not torch.isfinite(x).all() or not torch.isfinite(z).all()
            or y.min() < 0 or y.max() >= 10):
        raise ValueError("invalid Qwen4 digit states")
    return x, z, y


def fit_lora(train, valid, device, max_steps=400, lr=0.003, weight_decay=1e-4, rank=4, *, initial=None):
    Htr, Ltr, Ytr = tensors(train, device)
    Hva, Lva, Yva = tensors(valid, device)
    dev = Htr.device
    # Per-dimension RMS scale (clamped vs global RMS), folded into A at export.
    with torch.no_grad():
        scale = torch.sqrt((Htr.double() ** 2).mean(0) + 1e-12).float()
        scale = scale.clamp_(min=float(0.1 * scale.mean()), max=float(10.0 * scale.mean())).clamp_(min=1e-6)
    Hn_tr = Htr / scale
    Hn_va = Hva / scale

    g = torch.Generator(device="cpu").manual_seed(0)
    A = (torch.randn(rank, 2048, generator=g) * 0.02).to(dev).requires_grad_(True)
    B = torch.zeros(10, rank, device=dev, requires_grad=True)
    if initial is not None:
        # Export folds the old training scale into A. Convert those weights to
        # the coordinates of this corpus before creating fresh Adam moments.
        a = torch.tensor(initial["a"], device=dev, dtype=A.dtype)
        b = torch.tensor(initial["b"], device=dev, dtype=B.dtype)
        if (a.shape != A.shape or b.shape != B.shape or not torch.isfinite(a * scale).all()
                or not torch.isfinite(b).all()):
            raise ValueError("invalid initial readout")
        with torch.no_grad():
            A.copy_(a * scale)
            B.copy_(b)
    opt = torch.optim.AdamW([A, B], lr=lr, weight_decay=weight_decay)

    def metrics(Hn, L, Y):
        with torch.no_grad():
            out = L + (Hn @ A.T) @ B.T
            loss = F.cross_entropy(out, Y).item()
            acc = (out.argmax(-1) == Y).float().mean().item()
        return {"loss": loss, "accuracy": acc, "n": int(Y.numel())}

    init_tr, init_va = metrics(Hn_tr, Ltr, Ytr), metrics(Hn_va, Lva, Yva)
    # Keep the best trained checkpoint as an independent ablation, even
    # when validation prefers the frozen output rows for the joint model.
    best = {"score": math.inf, "A": A.detach().clone(), "B": B.detach().clone(), "step": 0,
            "train": init_tr, "val": init_va}

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(Ltr + (Hn_tr @ A.T) @ B.T, Ytr)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss during training")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([A, B], 1.0)
        opt.step()
        with torch.no_grad():
            A.clamp_(-10.0, 10.0)
            B.clamp_(-10.0, 10.0)
        if step % 5 == 0 or step == max_steps:
            mtr, mva = metrics(Hn_tr, Ltr, Ytr), metrics(Hn_va, Lva, Yva)
            score = mva["loss"]
            if score < best["score"]:
                best = {"score": score, "A": A.detach().clone(), "B": B.detach().clone(),
                        "step": step, "train": mtr, "val": mva}

    # Fold scale: hidden @ A_export.T == (hidden/scale) @ A.T  =>  A_export = A / scale
    A_exp = (best["A"] / scale).cpu()
    B_exp = best["B"].cpu()
    assert A_exp.shape == (4, 2048) and B_exp.shape == (10, 4)
    assert torch.isfinite(A_exp).all() and torch.isfinite(B_exp).all()
    metrics = dict(initial_train=init_tr, initial_validation=init_va,
                   train=best["train"], validation=best["val"], step=best["step"])
    return dict(a=A_exp.tolist(), b=B_exp.tolist()), metrics


def pointer_tensors(rows, keys, queries, device):
    n, groups = len(rows), max(len(r["groups"]) for r in rows)
    ids, qids = {s: i for i, s in enumerate(keys)}, {s: i for i, s in enumerate(queries)}
    h = torch.tensor([r["hidden"] for r in rows], dtype=torch.float32)
    q = torch.zeros(n, len(queries))
    k = torch.zeros(n, groups, len(keys))
    counts = torch.zeros(n, groups)
    y = torch.full((n,), groups, dtype=torch.long)
    for i, row in enumerate(rows):
        for name in row["query"]:
            if name in qids:
                q[i, qids[name]] += 1
        pos = row["positive"]
        if not -1 <= pos < len(row["groups"]):
            raise ValueError("invalid source alignment")
        if pos >= 0:
            y[i] = pos
        for j, group in enumerate(row["groups"]):
            if group["count"] < 1:
                raise ValueError("empty source group")
            counts[i, j] = group["count"]
            k[i, j, [ids[s] for s in group["keys"] if s in ids]] = 1
    return tuple(t.to(device) for t in (h, q, k, counts, y))


@torch.no_grad()
def diagnostics(batch, w):
    """Ablate the query components across every validation field."""
    hidden, query, keys, counts, y = batch

    def metrics(h, q):
        scores = pointer_logits(h, q, keys, counts, w)
        log_probs = F.log_softmax(scores, dim=-1).gather(1, y.unsqueeze(1))
        return dict(correct=(scores.argmax(1) == y).sum().item(), n=len(y),
                    min_true_mass=log_probs.exp().min().item(), loss=-log_probs.mean().item())

    result = dict(unablated=metrics(hidden, query), hidden_zero=metrics(torch.zeros_like(hidden), query))
    if query.size(1):
        result["query_zero"] = metrics(hidden, torch.zeros_like(query))
    return result


def augment_history(sequences, max_shift):
    """Simulate unmatched numbers at the end of the prompt in key space.

    Keep the teacher hidden state and the generated-number history intact.
    Only number starts have pointer supervision. Each sequence resets the
    history, and the decoder retains at most eight recent numbers.
    """
    if not 0 <= max_shift <= 7:
        raise ValueError("invalid history shift")
    out = []
    for seq in sequences:
        for generated, row in enumerate(r for r in seq if r.get("groups")):
            out.append(row)
            for shift in range(1, max_shift + 1):
                groups = []
                for group in row["groups"]:
                    keys = []
                    for key in group["keys"]:
                        if key.startswith("m"):
                            rank, offset = key[1:].split("/")
                            if int(rank) >= generated:
                                rank = int(rank) + shift
                                if rank >= 8:
                                    continue
                                key = f"m{rank}/{offset}"
                        keys.append(key)
                    groups.append(dict(group, keys=keys))
                out.append(dict(row, groups=groups))
    return out


def fit_pointer(train, valid, device, epochs=400, include_query=False, shifts=1):
    train = [r for r in train if r.get("groups")]
    valid = [r for r in valid if r.get("groups")]
    keys = sorted({s for r in train for g in r["groups"] for s in g["keys"]})
    queries = sorted({s for r in train for s in r["query"]}) if include_query else []
    tr = pointer_tensors(train, keys, queries, device)
    va = pointer_tensors(valid, keys, queries, device)
    w = torch.nn.Parameter(torch.zeros(len(keys), 2048 + len(queries), device=device))
    opt = torch.optim.AdamW([w], lr=0.025, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-4)

    @torch.no_grad()
    def metrics(batch):
        scores = pointer_logits(*batch[:-1], w)
        loss = F.cross_entropy(scores, batch[-1], reduction="none")
        correct = scores.argmax(1) == batch[-1]
        return dict(loss=loss.mean().item(), correct=correct.sum().item(), n=len(correct),
                    loss_per_shift=loss.view(-1, shifts).mean(0).tolist(),
                    correct_per_shift=correct.view(-1, shifts).sum(0).tolist())

    best_loss = math.inf
    report = dict(initial_train=metrics(tr), initial_validation=metrics(va))
    for step in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(pointer_logits(*tr[:-1], w), tr[-1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 10 == 0:
            held = metrics(va)
            worst = max(held["loss_per_shift"])
            if worst < best_loss:
                best_loss, best_w = worst, w.detach().clone()
                report.update(step=step, train=metrics(tr), validation=held)
    if not math.isfinite(best_loss):
        raise ValueError("non-finite pointer loss")
    report["diagnostics"] = diagnostics(va, best_w)
    return dict(keys=keys, query=queries, w=best_w.cpu().tolist()), report


def validate_group(group, example):
    """Recheck each digit and the source/null boundary before computing a loss."""
    values = json.loads(example["answer"]).values()
    previous, cursor = -1, 0
    for value, source in zip(values, example["sources"], strict=True):
        for offset, digit in enumerate(str(value)):
            if cursor >= len(group):
                raise ValueError("truncated teacher trace")
            r = group[cursor]
            groups = r.get("groups", [])
            pos = r["positive"]
            if (r["seed"] != example["seed"] or r["target"] != int(digit)
                    or not 490000 <= r["prompt_tokens"] <= 524288
                    or r["position"] <= previous or (r["position"] == previous + 1) != bool(offset)
                    or bool(groups) != (offset == 0) or bool(r.get("query")) != (offset == 0)):
                raise ValueError("unverified teacher digit or field boundary")
            if offset == 0 and source:
                if not 0 <= pos < len(groups) or groups[pos]["count"] != 1:
                    raise ValueError("ambiguous or missing source label")
            elif pos != -1:
                raise ValueError("unexpected teacher source")
            previous = r["position"]
            cursor += 1
    if cursor != len(group):
        raise ValueError("extra teacher digits")


def load_trace(path, verified):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len({r["revision"] for r in rows}) != 1 or not rows[0]["revision"]:
        raise ValueError("missing or mixed revisions")
    start, ordered = 0, []
    for _, example in verified_trajectories(verified):
        digits = [int(ch) for ch in example["answer"] if ch.isdigit()]
        group = rows[start:start + len(digits)]
        validate_group(group, example)
        ordered.append(group)
        start += len(digits)
    if start != len(rows) or len(ordered) != 40:
        raise ValueError("unexpected trace length")
    return ordered


def train_native(trace, verified, output, device, max_shift=0):
    torch.manual_seed(0)
    torch.set_num_threads(3)
    sequences = load_trace(trace, verified)
    train = [r for seq in sequences[:32] for r in seq]
    valid = [r for seq in sequences[32:] for r in seq]
    base = dict(version=1, revision=train[0]["revision"], hidden=2048)
    lora, lm = fit_lora(train, valid, device)
    print("lm_head", lm, flush=True)
    train_keys = augment_history(sequences[:32], max_shift)
    valid_keys = augment_history(sequences[32:], max_shift)
    pointer, attn = fit_pointer(train_keys, valid_keys, device, shifts=max_shift+1)
    print("hidden attention", attn, flush=True)
    with_query, token_attn = fit_pointer(train_keys, valid_keys, device, include_query=True,
                                        shifts=max_shift+1)
    print("hidden + token attention", token_attn, flush=True)
    use_lora = lm["validation"]["loss"] < lm["initial_validation"]["loss"]
    readout = lora if use_lora else dict(a=[[0.] * 2048 for _ in range(4)], b=[[0.] * 4 for _ in range(10)])
    report = dict(device=torch.cuda.get_device_name() if device == "cuda" else device,
                  sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                  train=32, validation=8, digits=len(train)+len(valid), lora=lm, pointer=attn,
                  with_query=token_attn, max_shift=max_shift, joint_uses_lora=use_lora)
    output.mkdir()
    for name, obj in [("lora", base | lora), ("adapter", base | readout | pointer),
                      ("with_query", base | readout | with_query),
                      ("metrics", report)]:
        (output / (name + ".json")).write_text(json.dumps(obj, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-shift", type=int, choices=range(8), default=0,
                        help="augment prompt number ranks during pointer training")
    args = parser.parse_args()
    train_native(args.trace, args.train, args.output, args.device, args.max_shift)

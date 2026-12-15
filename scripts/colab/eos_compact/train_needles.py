"""Train independently loadable LoRAs, then train pairs to cooperate on mixed prompts."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F

from qa_common import answer_loss, load_base, read_cases, source_id, tensors, tokenize_supervised
from tasks import QA, SEED, SPECIALISTS

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj")


class MixtureLinear(nn.Module):
    """Contiguous rank blocks are disjoint. The base projection is frozen."""

    def __init__(self, base, rank, alpha, selection):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.selection = selection
        self.A = nn.Parameter(
            torch.empty(rank * len(SPECIALISTS), base.in_features, device=base.weight.device)
        )
        self.B = nn.Parameter(
            torch.zeros(base.out_features, rank * len(SPECIALISTS), device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        base = self.base(x)
        if self.selection[0] is None:
            return base
        compressed = F.linear(x, self.A)
        active = compressed * self.selection[0].to(compressed.dtype)
        return base + F.linear(active, self.B) * self.scale

    def extract(self, index):
        part = slice(index * self.rank, (index + 1) * self.rank)
        return self.A[part].detach().contiguous(), self.B[:, part].detach().contiguous()


def inject(model, rank, alpha):
    model.requires_grad_(False)
    selection = [None]
    for name, layer in list(model.named_modules()):
        parent, _, attr = name.rpartition(".")
        if attr in TARGETS and isinstance(layer, nn.Linear):
            setattr(model.get_submodule(parent), attr, MixtureLinear(layer, rank, alpha, selection))
    return selection


def targets(rows, rank):
    blend = torch.tensor(
        [[float(key in item["tags"]) / len(item["tags"]) for key in SPECIALISTS] for item in rows],
        device="cuda",
    )
    return blend.repeat_interleave(rank, dim=-1)[:, None, :].bfloat16()


def dataset(name, rank, tok):
    rows = [r for r in read_cases(name) if r["tags"]]
    packed = list(tokenize_supervised(rows, tok, 80))
    if len(packed) != len(rows):
        raise ValueError(f"overlength {name} examples: {len(rows) - len(packed)}")
    data = tensors([(q, a) for _, q, a in packed], 80)
    return rows, (data[0].cuda(), data[1].cuda(), targets(rows, rank))


def balance(rows, rng, n, blends):
    selected = []
    for key in SPECIALISTS:
        choices = [i for i, ex in enumerate(rows) if ex["tags"] == [key]]
        selected.extend(rng.sample(choices, n) if len(choices) >= n else rng.choices(choices, k=n))
    if blends:
        mixed = [i for i, ex in enumerate(rows) if len(ex["tags"]) == 2]
        selected.extend(rng.sample(mixed, min(len(mixed), blends)))
    rng.shuffle(selected)
    return torch.tensor(selected, device="cuda")


@torch.inference_mode()
def dev_metrics(model, gate, dev, rows):
    # All target tokens AND the stop token must be the greedy choice. This is
    # stricter than accepting alternate spellings at final free generation.
    model.eval()
    ok = []
    for x, y, routing in zip(*(v.split(128) for v in dev)):
        gate[0] = routing
        with torch.autocast("cuda", torch.bfloat16):
            h = model(x, hidden_only=True)
            mask = y != -100
            guess = model.lm_head(h[mask]).argmax(-1)
        matched = torch.ones_like(mask)
        matched[mask] = guess == y[mask]
        ok.extend(matched.all(dim=1).tolist())
    gate[0] = None
    model.train()
    gold = [ex["tags"][0] if len(ex["tags"]) == 1 else "mix" for ex in rows]
    counts = Counter(gold)
    right = Counter(k for k, match in zip(gold, ok) if match)
    return {k: round(right[k] / counts[k], 5) for k in counts}


def export(model, args):
    gate_specs = json.loads((QA / "gates.json").read_text())
    identity = source_id(Path(args.base))
    for index, task in enumerate(SPECIALISTS):
        dest = Path(args.out) / task
        state = {}
        for name, layer in model.named_modules():
            if not isinstance(layer, MixtureLinear):
                continue
            a, b = layer.extract(index)
            prefix = "base_model.model." + name
            state[prefix + ".lora_A.weight"] = a.cpu()
            state[prefix + ".lora_B.weight"] = b.cpu()
        save_adapter(dest, task, identity, state, args.rank, args.alpha, gate_specs[task])


def save_adapter(dest, task, identity, state, rank, alpha, gate, completion=None):
    dest.mkdir(exist_ok=True, parents=True)
    if not state or not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError(f"adapter export failed: {task}")
    save_file(state, dest / "adapter_model.safetensors", metadata={"format": "pt"})
    config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": list(TARGETS),
        "task_type": "CAUSAL_LM",
        "bias": "none",
        "inference_mode": True,
    }
    spec = {
        "id": task,
        "name": task.title(),
        "base_model": identity,
        "rank": rank,
        "alpha": alpha,
        "targets": list(TARGETS),
        "token_gate": gate,
    }
    if completion:
        spec["completion"] = completion
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=2))
    (dest / "needle_spec.json").write_text(json.dumps(spec, allow_nan=False))


def train(args):
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    model, tok = load_base(args.base, quantize=True)
    gate = inject(model, args.rank, args.alpha)
    params = [p for p in model.parameters() if p.requires_grad]
    print("parameters per needle", sum(p.numel() for p in params) // len(SPECIALISTS))
    train_rows, training = dataset("specialists", args.rank, tok)
    dev_rows, dev = dataset("dev", args.rank, tok)
    print("initial strict exact", dev_metrics(model, gate, dev, dev_rows))
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    plan = [
        balance(train_rows, rng, args.singles, 0 if i < args.warm else args.mixed)
        for i in range(args.epochs)
    ]
    total = sum(math.ceil(x.numel() / args.batch) for x in plan)
    step, best = 0, -1.0
    history = []
    for epoch, order in enumerate(plan, 1):
        losses = []
        t0 = time.monotonic()
        for idx in order.split(args.batch):
            step += 1
            t = step / total
            rate = args.lr * min(1.0, t / 0.04) * (0.1 + 0.9 * 0.5 * (1 + math.cos(t * math.pi)))
            opt.param_groups[0]["lr"] = rate
            x, y, routing = (v[idx] for v in training)
            gate[0] = routing
            opt.zero_grad(set_to_none=True)
            loss = answer_loss(model, x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.detach())
        train_loss = torch.stack(losses).mean().item()
        if not math.isfinite(train_loss):
            raise FloatingPointError(epoch)
        dev_em = dev_metrics(model, gate, dev, dev_rows)
        metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "dev_exact": dev_em,
            "seconds": round(time.monotonic() - t0, 2),
        }
        score = 0.65 * sum(dev_em[k] for k in SPECIALISTS) / len(SPECIALISTS) + 0.35 * dev_em["mix"]
        if score > best:
            export(model, args)
            metrics["saved"] = True
            best = score
        history.append(metrics)
        (Path(args.out) / "history.json").write_text(json.dumps(history, indent=2))
        print(metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="instruction")
    ap.add_argument("--out", default="adapters")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=160)
    ap.add_argument("--singles", type=int, default=8800)
    ap.add_argument("--mixed", type=int, default=12300)
    train(ap.parse_args())

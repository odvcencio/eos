"""Compare a shallower decoder with a shared middle block at the same weight count."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from lm import Config, LlamaModel
from prepare import OUT
from qa_common import load_base, source_id

SOURCES = {
    "simple": 3,
    "wiki": 4,
    "edu": 8,
    "cosmo": 8,
    "stories": 3,
    "goo": 3,
    "nq": 1,
    "talk": 1,
    "squad": 1,
}
SEED = 3821
LENGTH = 256
GROUPS = ((0,), (1,), (2, 5), (3, 6), (4, 7), (8,), (9,))


@torch.no_grad()
def student(teacher, shared):
    if teacher.config != Config():
        raise ValueError("the parent must have ten distinct layers")
    config = (
        Config(num_layers=7, loop_start=2, loop_end=5, loop_passes=2) if shared else Config(num_layers=7)
    )
    model = LlamaModel(config).to(teacher.lm_head.weight.device)
    model.model.embed_tokens.load_state_dict(teacher.model.embed_tokens.state_dict())
    model.model.norm.load_state_dict(teacher.model.norm.state_dict())
    for dst, source in zip(model.model.layers, GROUPS, strict=True):
        copies = [teacher.model.layers[i].state_dict() for i in source]
        dst.load_state_dict({name: torch.stack([s[name] for s in copies]).mean(0) for name in copies[0]})
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model


def training_schedule(config, step, steps):
    """Use each physical block once during the first half of shared training."""
    if config.loop_passes != 2:
        raise ValueError("staged depth requires --shared")
    if not 1 <= step <= steps:
        raise ValueError("training step out of range")
    if step <= steps // 2:
        return tuple(range(config.num_layers))
    return config.schedule()


def batch(data, rng):
    # No replacement between sources. Both arms draw the same random windows.
    blocks = []
    for name, count in SOURCES.items():
        corpus = data[name]
        starts = rng.integers(0, len(corpus) - LENGTH, size=count)
        blocks.append(corpus[starts[:, None] + np.arange(LENGTH + 1)])
    return torch.from_numpy(np.concatenate(blocks).astype(np.int32)).cuda()


def objective(model, teacher, packed, indices):
    x = packed[:, :-1].contiguous()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            teacher_h = teacher(x, hidden_only=True)
            reference = teacher.lm_head(teacher_h[:, indices]).float()
        hidden = model(x, hidden_only=True)
        logits = model.lm_head(hidden)
        hard = F.cross_entropy(logits.flatten(0, 1), packed[:, 1:].long().flatten())
        temp = 1.5
        kd = (
            F.kl_div(
                F.log_softmax(logits[:, indices].float() / temp, -1),
                F.softmax(reference / temp, -1),
                reduction="none",
            )
            .sum(-1)
            .mean()
        )
    latent = 1.0 - F.cosine_similarity(hidden.float(), teacher_h.float(), dim=-1).mean()
    return 0.45 * hard + 0.55 * temp * temp * kd + 0.25 * latent, hard.detach()


@torch.inference_mode()
def evaluate(net):
    scores = {}
    for name in SOURCES:
        data = np.fromfile(OUT / f"{name}.val", dtype="<u2", count=16 * (LENGTH + 1))
        n = len(data) // (LENGTH + 1)
        x = torch.tensor(data[: n * (LENGTH + 1)].astype(np.int32), device="cuda").view(n, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = net(x[:, :-1].contiguous())
            scores[name] = round(
                F.cross_entropy(prediction.flatten(0, 1), x[:, 1:].long().flatten()).item(), 6
            )
    mean = sum(scores[k] * n for k, n in SOURCES.items()) / sum(SOURCES.values())
    if not math.isfinite(mean):
        raise FloatingPointError("nonfinite validation loss")
    return {"mean": round(mean, 6), "domains": scores}


def train(args):
    if args.steps < 1:
        raise ValueError("expected positive number of steps")
    if args.stage_depth and not args.shared:
        raise ValueError("--stage-depth requires --shared")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    teacher, _ = load_base(args.base)
    teacher.eval().requires_grad_(False)
    net = student(teacher, args.shared).train()
    full_schedule = net.schedule
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    data = {name: np.memmap(OUT / f"{name}.bin", mode="r", dtype="<u2") for name in SOURCES}
    report = {
        "base": source_id(args.base),
        "params": sum(p.numel() for p in net.parameters()),
        "schedule": full_schedule,
        "one_pass_steps": args.steps // 2 if args.stage_depth else 0,
        "steps": args.steps,
        "seed": SEED,
        "lr": args.lr,
        "teacher": evaluate(teacher),
        "start": evaluate(net),
        "history": [],
    }
    print("start", report["params"], net.schedule, report["start"]["mean"], report["teacher"]["mean"])
    best = math.inf
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    # Torch guards the schedule tuple. Only two distinct schedules occur.
    loss_fn = objective if args.eager else torch.compile(objective, dynamic=False)
    sampling = torch.arange(0, LENGTH, 4, device="cuda")[None, :] + torch.arange(4, device="cuda")[:, None]
    start = time.monotonic()
    losses = []
    for i in range(1, args.steps + 1):
        packed = batch(data, rng)
        frac = i / args.steps
        rate = args.lr * min(1.0, frac / 0.04) * (0.07 + 0.93 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        if args.stage_depth:
            net.schedule = training_schedule(net.config, i, args.steps)
        loss, hard = loss_fn(net, teacher, packed, sampling[i % 4])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(hard)
        if i in (1, 50) or i % 256 == 0 or i == args.steps:
            t = i * LENGTH * sum(SOURCES.values())
            train_loss = torch.stack(losses).mean().item()
            losses = []
            if not math.isfinite(train_loss):
                raise FloatingPointError("nonfinite training loss")
            record = {
                "step": i,
                "training_layers": len(net.schedule),
                "tokens": t,
                "train_ce": round(train_loss, 6),
                "tokens_s": int(t / (time.monotonic() - start)),
                "peak_mib": torch.cuda.max_memory_allocated() >> 20,
            }
            if i % 1024 == 0 or i == args.steps:
                net.schedule = full_schedule
                dev = evaluate(net)
                record["dev"] = dev
                if dev["mean"] < best:
                    best = dev["mean"]
                    net.export(out, args.base / "tokenizer.json")
                    record["saved"] = True
            print(record)
            report["history"].append(record)
            (out / "depth.json").write_text(json.dumps(report, indent=2))
    del teacher, net, opt
    compressed, _ = load_base(out, quantize=True)
    report["q4"] = evaluate(compressed)
    (out / "depth.json").write_text(json.dumps(report, indent=2))
    print("final", best, report["q4"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("pretrained"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shared", action="store_true")
    ap.add_argument("--stage-depth", action="store_true", help="use a single pass for the first half of shared training")
    ap.add_argument("--steps", type=int, default=6144)
    ap.add_argument("--lr", type=float, default=0.00048)
    ap.add_argument("--eager", action="store_true")
    train(ap.parse_args())

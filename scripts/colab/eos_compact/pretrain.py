"""Causal pretraining on one Colab GPU. Runs in the same directory as prepare.py."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from lm import LlamaModel
from prepare import OUT

SEED = 7302
CTX = 512
BATCH = 64
# Sum to 64. Sample shuffled blocks without replacement within each domain.
MIX = {
    "simple": 6,
    "wiki": 8,
    "edu": 17,
    "cosmo": 16,
    "stories": 6,
    "goo": 6,
    "nq": 1,
    "talk": 3,
    "squad": 1,
}
COOL = {
    "simple": 4,
    "wiki": 5,
    "edu": 10,
    "cosmo": 11,
    "stories": 4,
    "goo": 14,
    "nq": 3,
    "talk": 8,
    "squad": 5,
}


# Fresh shards plus a small rehearsal sample. Each row still has 64 blocks.
EXTEND = {
    "edu1": 14,
    "edu2": 14,
    "cosmo1": 8,
    "cosmo2": 8,
    "wiki1": 5,
    "wiki2": 5,
    "stories1": 3,
    "goo1": 3,
    "simple": 2,
    "squad": 1,
    "talk": 1,
}
EXTEND_COOL = {
    "edu1": 12,
    "edu2": 12,
    "cosmo1": 6,
    "cosmo2": 6,
    "wiki1": 6,
    "wiki2": 6,
    "stories1": 3,
    "goo1": 6,
    "simple": 3,
    "squad": 3,
    "talk": 1,
}


class Blocks:
    """Store fixed length chunks and draw deterministic adjacent token pairs."""

    def __init__(self, path, seed):
        data = np.memmap(path, mode="r", dtype="<u2")
        self.words = torch.from_numpy(data.astype(np.int32)).to("cuda")
        self.count = (len(data) - 1) // CTX
        self.rng = torch.Generator(device="cuda").manual_seed(seed)
        self.pos = self.count
        self.order = None
        self.offsets = torch.arange(CTX + 1, device="cuda")

    def get(self, n):
        if n > self.count:
            raise ValueError("insufficient training blocks")
        if self.pos + n > self.count:
            self.order = torch.randperm(self.count, device="cuda", generator=self.rng)
            self.pos = 0
        block = self.order[self.pos : self.pos + n]
        self.pos += n
        return self.words[(block * CTX)[:, None] + self.offsets[None, :]]

    def state(self):
        return {"order": self.order, "pos": self.pos, "rng": self.rng.get_state()}

    def resume(self, state):
        self.order = state["order"].cuda()
        self.pos = state["pos"]
        self.rng.set_state(state["rng"].cpu())


def lr_at(step, total, peak):
    warm = max(1, min(800, total // 20))
    if step < warm:
        return peak * (step + 1) / warm
    # Constant for the first quarter, cosine to 6 percent.
    frac = max(0, (step + 1 - total * 0.25) / (total * 0.75))
    return peak * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * frac)))


def causal_loss(model, batch):
    with torch.autocast("cuda", torch.bfloat16):
        logits = model(batch[:, :-1].contiguous())
        return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].long().flatten())


@torch.inference_mode()
def validate(model, domains=MIX):
    model.eval()
    metrics = {}
    for name in domains:
        data = np.fromfile(OUT / f"{name}.val", dtype="<u2", count=64 * (CTX + 1))
        blocks = len(data) // (CTX + 1)
        x = torch.from_numpy(data[: blocks * (CTX + 1)].astype(np.int32)).cuda()
        metrics[name] = round(causal_loss(model, x.view(blocks, -1)).item(), 5)
    model.train()
    return metrics


def train(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a Colab GPU with bf16 support.")
    main, cool = (EXTEND, EXTEND_COOL) if args.extend else (MIX, COOL)
    assert main.keys() == cool.keys() and sum(main.values()) == sum(cool.values()) == BATCH
    dest = Path(args.out or ("extended" if args.extend else "pretrained"))
    run = dest.parent if dest.name == "pretrained" and not args.extend else dest / "training"
    run.mkdir(exist_ok=True, parents=True)
    resume = run / "resume.pt"
    if resume.exists() and not args.resume:
        raise FileExistsError(f"{resume} exists, use --resume or a new --out")
    torch.manual_seed(SEED)
    # The original public manifest was staged without a final line break.
    # Preserve exact tokenizer and shard metadata bytes for resume.
    training_id = hashlib.sha256(
        (OUT / "tokenizer.json").read_bytes()
        + (OUT / "sizes.json").read_bytes()
        + Path("lm_data.json").read_bytes().rstrip(b"\r\n")
    ).hexdigest()
    parent_id = training_id
    if args.extend:
        more = (OUT / "additional.json").read_bytes()
        if (
            json.loads(more)["tokenizer"]
            != hashlib.sha256((OUT / "tokenizer.json").read_bytes()).hexdigest()
        ):
            raise ValueError("new text used a different tokenizer")
        training_id = hashlib.sha256(
            parent_id.encode() + more + Path("additional.json").read_bytes()
        ).hexdigest()
    data = {name: Blocks(OUT / f"{name}.bin", SEED + i) for i, name in enumerate(main)}
    model = LlamaModel().cuda().train()
    print("parameters", sum(p.numel() for p in model.parameters()), "data", training_id)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.1},
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    start = prior_tokens = 0
    if args.extend and not args.resume:
        parent = torch.load(args.parent, map_location="cpu", weights_only=True)
        if parent["step"] != parent["steps"] or parent["data"] != parent_id:
            raise ValueError("need a completed first-stage checkpoint for this corpus and tokenizer")
        model.load_state_dict(parent["model"])
        opt.load_state_dict(parent["opt"])
        prior_tokens = parent["step"] * BATCH * CTX
        del parent
    if args.resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["data"] != training_id or saved["steps"] != args.steps or saved["lr"] != args.lr:
            raise ValueError("checkpoint data or schedule mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        for name, state in saved["sampler"].items():
            data[name].resume(state)
        start = saved["step"]
        prior_tokens = saved.get("prior_tokens", 0)
        del saved
    if start == args.steps:
        # The process may have stopped between the last atomic save and export.
        model.export(dest, OUT / "tokenizer.json")
        print("restored completed checkpoint", start)
        return
    # Fixed batch and context permit one compiled graph. --eager also works.
    loss_fn = causal_loss if args.eager else torch.compile(causal_loss, dynamic=False)
    trace = run / "pretrain.jsonl"
    domains = tuple(dict.fromkeys([*MIX, *main]))
    if start == 0:
        trace.write_text(json.dumps({"step": 0, "validation": validate(model, domains)}) + "\n")
    t0 = time.monotonic()
    last = start
    running = torch.zeros((), device="cuda")
    for step in range(start, args.steps):
        mix = main if step < args.steps * 0.82 else cool
        batch = torch.cat([data[name].get(n) for name, n in mix.items()])
        lr = lr_at(step, args.steps, args.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.detach()
        done = step + 1
        save = done % 2500 == 0 or done == args.steps
        if done in (1, 10, 50, 100) or done % 250 == 0 or save:
            avg = running.item() / (done - last)
            if not math.isfinite(avg) or not math.isfinite(norm.item()):
                raise FloatingPointError(f"failed step {done}")
            record = {
                "step": done,
                "tokens": prior_tokens + done * BATCH * CTX,
                "train_loss": round(avg, 5),
                "lr": round(lr, 8),
                "grad_norm": round(norm.item(), 4),
                "tokens_s": round((done - last) * BATCH * CTX / (time.monotonic() - t0)),
                "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20),
            }
            if save:
                record["validation"] = validate(model, domains)
                target = run / "checkpoint.partial"
                torch.save(
                    {
                        "step": done,
                        "steps": args.steps,
                        "lr": args.lr,
                        "prior_tokens": prior_tokens,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "data": training_id,
                        "sampler": {k: v.state() for k, v in data.items()},
                    },
                    target,
                )
                target.replace(resume)
                model.export(dest, OUT / "tokenizer.json")
            print(json.dumps(record))
            with trace.open("a") as log:
                print(json.dumps(record), file=log)
            running.zero_()
            last, t0 = done, time.monotonic()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--lr", type=float, default=0.0016)
    parser.add_argument("--out")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--parent", type=Path, default=Path("resume.pt"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eager", action="store_true")
    train(parser.parse_args())

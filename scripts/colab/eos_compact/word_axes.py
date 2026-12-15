"""Can a few kilobytes of learned directions improve the frozen Focus checkpoint?"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT
from word_bench import beir_suite, chunks, packed
from word_domains import domains
from word_fresh import test
from word_gain import write_json
from word_gate import replay
from word_prepare import OUT
from word_rotate import Center
from word_transfer import evaluate
from word_wide import evaluate_wide

WIDTH, HELD, BATCH, SEED = 512, 2048, 512, 1337


def codes(rows):
    """Simulate a row-normalized, signed Q4 basis."""
    unit = F.normalize(rows, dim=1)
    scale = (unit.abs().amax(1, keepdim=True) / 7).clamp_min(1e-10)
    return (unit / scale).round().clamp(-7, 7)


def transform(x, u, gain):
    return F.normalize(x + ((x @ u.T) * gain) @ u)


class Direct(torch.nn.Module):
    def __init__(self, rank=16):
        super().__init__()
        q, _ = torch.linalg.qr(torch.randn(WIDTH, rank))
        self.rows = torch.nn.Parameter(q.T.contiguous())
        self.logits = torch.nn.Parameter(torch.tensor([0.1, -0.1] * (rank // 2)))

    def forward(self, x):
        unit = F.normalize(self.rows)
        actual = F.normalize(codes(unit.detach()))
        u = actual + (unit - unit.detach())
        gain = 0.75 * self.logits.tanh()
        gain = gain.half().float()
        return transform(x, u, gain)

    def save(self):
        return {
            "rows": codes(self.rows).to(torch.int8).cpu().numpy(),
            "gain": (0.75 * self.logits.tanh()).half().cpu().numpy(),
        }


def compress(matrix, rank):
    """XXᵀ after X @ A depends on A @ Aᵀ. Drop the right rotation."""
    eigen, basis = torch.linalg.eigh((matrix.double() @ matrix.double().T).cpu())
    scales = eigen.clamp_min(0).sqrt()
    # A common stretch has no effect on normalized vectors.
    stretch = scales / scales.median().clamp_min(1.0e-9) - 1
    indices = stretch.abs().argsort(descending=True)[:rank]
    quant = codes(basis[:, indices].T)
    directions = F.normalize(quant)
    residual = (basis * stretch) @ basis.T
    # Least squares on the basis of rank-one, quantized projectors.
    gram = (directions @ directions.T).square()
    rhs = ((directions @ residual) * directions).sum(1)
    gain = torch.linalg.solve(gram + torch.eye(rank) * 1.0e-8, rhs)
    return {"rows": quant.to(torch.int8).numpy(), "gain": gain.half().numpy()}


@torch.no_grad()
def groups_for(center):
    def vectors(x):
        result = []
        for part in x.split(256):
            mask = part != 0
            result.append(center.base_vectors(part[mask], mask.sum(1)))
        return torch.cat(result)

    data = replay(BATCH)
    for k, (q, d, g) in data.items():
        data[k] = (vectors(q), vectors(d), g)
        print("encoded", k, len(q), flush=True)
    return data


def loss(model, rows):
    q, p, g = rows
    base = torch.cat([q, p])
    mapped = model(base)
    a, b = mapped.chunk(2)
    dup = g[:, 1, None] == g[None, :, 1]
    dup.fill_diagonal_(False)
    logits = (a @ b.T) * 28
    ce = F.cross_entropy(
        logits.masked_fill(dup, -torch.inf), torch.arange(len(q), device=q.device)
    )
    drift = (mapped - base).square().sum(1).mean() / 2
    return torch.stack((ce, drift))


@torch.no_grad()
def dev(model, groups):
    items = []
    for rows in groups.values():
        for s in range(0, HELD, BATCH):
            items.append(loss(model, [r[s : s + BATCH] for r in rows]))
    return torch.stack(items).mean(0).tolist()


def fit(groups, rank, penalty, epochs=2):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    if rank:
        model = Direct(rank).cuda()
        optimizer = torch.optim.AdamW(
            [
                {"params": [model.rows], "lr": 0.001},
                {"params": [model.logits], "lr": 0.01},
            ],
            weight_decay=0.0,
        )
    else:
        matrix = torch.eye(WIDTH, device="cuda", requires_grad=True)

        def model(x):
            return F.normalize(x @ matrix)

        optimizer = torch.optim.AdamW([matrix], lr=0.0003, weight_decay=0)
    tag = "direct" if rank else "dense"
    history = []
    best = float("inf")
    best_weights = None
    steps = sum((len(v[0]) - HELD) // BATCH for v in groups.values())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps * epochs
    )
    for epoch in range(epochs):
        schedule = []
        for key, rows in groups.items():
            idx = HELD + torch.randperm(len(rows[0]) - HELD, device="cuda")
            schedule.extend((key, part) for part in idx.split(BATCH))
        rng.shuffle(schedule)
        for step, (key, idx) in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            ce, drift = loss(model, [t[idx] for t in groups[key]])
            (ce + penalty * drift).backward()
            optimizer.step()
            scheduler.step()
            if step % (steps // 4) == 0:
                value, change = dev(model, groups)
                history.append(
                    {"step": epoch * steps + step, "loss": value, "drift": change}
                )
                print(tag, history[-1], flush=True)
                if value < best:
                    best = value
                    with torch.no_grad():
                        best_weights = (
                            model.save()
                            if rank
                            else {"matrix": matrix.detach().cpu().numpy().copy()}
                        )
    if best_weights is None:
        raise ValueError("invalid validation scores")
    return best_weights, dict(rank=rank, penalty=penalty, history=history, best=best)


def operator(recipe, device="cuda"):
    data = {
        k: torch.as_tensor(v, device=device, dtype=torch.float32)
        for k, v in recipe.items()
    }
    if not data:
        return lambda x: x
    if "matrix" in data:
        return lambda x: F.normalize(x @ data["matrix"])
    if "mean" in data:
        return lambda x: F.normalize(
            x - (x.abs().amax(1, keepdim=True) > 0) * data["mean"]
        )
    u = F.normalize(data["rows"])
    return lambda x: transform(x, u, data["gain"])


def configurations():
    with np.load(OUT / "axes.npz") as f:
        configs = {"original": {}}
        for k, v in f.items():
            name, field = k.split("/")
            configs.setdefault(name, {})[field] = v
    return configs


def train():
    data = groups_for(Center())
    previous = dev(lambda x: x, data)
    report = dict(
        seed=SEED,
        holdout=len(data) * HELD,
        train=sum(len(v[0]) - HELD for v in data.values()),
        baseline=previous,
    )
    print("baseline", previous, flush=True)
    dense, report["dense"] = fit(data, 0, 1.0)
    direct, report["direct"] = fit(data, 16, 1.0)
    cfg = {"dense": dense, "direct": direct}
    # Fit the unsupervised controls to the same 368,640 training pairs.
    second = torch.zeros((WIDTH, WIDTH), device="cuda")
    avg = torch.zeros(WIDTH, device="cuda")
    count = 0
    for q, d, _ in data.values():
        for x in (q[HELD:], d[HELD:]):
            second.add_(x.T @ x)
            avg.add_(x.sum(0))
            count += len(x)
    _, basis = torch.linalg.eigh(second.double().cpu())
    cfg["center"] = {"mean": (avg / count).half().cpu().numpy()}
    for k in (1, 3, 8):
        cfg[f"pca{k}"] = {
            "rows": codes(basis[:, -k:].T).to(torch.int8).numpy(),
            "gain": np.full(k, -0.5, dtype=np.float16),
        }
    for rank in (4, 16, 28):
        cfg[f"compact{rank}"] = compress(torch.as_tensor(dense["matrix"]), rank)
    np.savez(
        OUT / "axes.npz",
        **{name + "/" + k: v for name, row in cfg.items() for k, v in row.items()},
    )
    report["validation"] = {}
    for k, spec in configurations().items():
        metrics = dev(operator(spec), data)
        report["validation"][k] = metrics
        print(k, metrics, flush=True)
    candidates = ["original", "direct", "compact16", "compact4", "compact28"]
    report["selected"] = min(candidates, key=lambda k: report["validation"][k][0])
    write_json("axes.json", report)


class Axes(Center):
    def __init__(self):
        super().__init__()
        self.ops = {}
        self.configs = {}
        for name, spec in configurations().items():
            self.ops[name] = operator(spec)
            size = sum(
                (v.size // 2 if k == "rows" else v.nbytes) for k, v in spec.items()
            )
            self.configs[name] = {"base": "focus", "extra_bytes": size}

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), WIDTH, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            x = self.base_vectors(ids, n)
            for key, op in self.ops.items():
                out[key][i:j] = op(x)
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--domains", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.train:
        train()
    elif args.domains:
        domains(Axes(), "axes")
    else:
        enc = Axes()
        evaluate(enc, "axes")
        evaluate_wide(enc, "axes")
        test(enc, "axes", "nano")
        beir_suite(enc, ARCHIVES | HELD_OUT, "axes")

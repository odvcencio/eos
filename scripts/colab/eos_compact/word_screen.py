"""Development-only comparisons with duplicate-aware ranking and semantic checks."""

import time

import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn.functional as F

from word_gain import validation, write_json
from word_prepare import OUT
from word_span import Span


def encode(model, rows, size=384):
    result = {k: [] for k in model.configs}
    for part in rows.split(size):
        mask = part != 0
        vectors = model.vectors(part[mask], mask.sum(1))
        for k, v in vectors.items():
            result[k].append(v)
    return {k: torch.cat(v) for k, v in result.items()}


def tensors(name, fields, limit=None):
    with np.load(OUT / (name + ".npz")) as f:
        return [
            torch.as_tensor(
                f[k][:limit].astype(np.int64 if k == "groups" else np.int32),
                device="cuda",
            )
            for k in fields
        ]


def auc(sim, labels):
    y = labels.cpu().numpy() == 1
    rank = rankdata(sim.cpu().numpy())
    count = y.sum()
    return float((rank[y].sum() - count * (count + 1) / 2) / (count * (len(y) - count)))


def retrieval(a, b, g):
    label = torch.arange(len(a), device=a.device)
    scores = a @ b.T
    same = g[:, 1, None] == g[None, :, 1]
    same.fill_diagonal_(False)
    scores.masked_fill_(same, -torch.inf)
    loss = F.cross_entropy(scores * 28, label)
    pos = scores.diag()
    rank = 1 + (scores > pos[:, None]).sum(dim=1)
    rr = (rank <= 10).float() / rank
    return [float(loss), float(rr.mean())]


@torch.inference_mode()
def screen(model, name, replay=True):
    t0 = time.monotonic()
    output = {k: dict(sources={}) for k in model.configs}
    if replay:
        files = sorted(OUT.glob("replay-*.npz"))
        if len(files) != 9:
            raise ValueError("expected all nine replay sources")
        for p in files:
            q, d, g = tensors(p.stem, ("q", "p", "groups"), 2048)
            a, b = encode(model, q), encode(model, d)
            for k, r in output.items():
                r["sources"][p.stem] = retrieval(a[k], b[k], g)
            del a, b
            print("ranked", p.stem, round(time.monotonic() - t0, 1), flush=True)

    for key, source in (("marco", "dev"), ("nli", "nli_dev")):
        q, p, n, g = tensors(source, ("q", "p", "n", "groups"))
        a, b, c = [encode(model, v) for v in (q, p, n)]
        for k, r in output.items():
            r[key] = validation([a[k], b[k], c[k]], g if key == "marco" else None)
        del a, b, c
        print(key, round(time.monotonic() - t0, 1), flush=True)

    a, b, y = tensors("paws_validation", ("a", "b", "labels"))
    a, b = encode(model, a), encode(model, b)
    for k, r in output.items():
        r["paws"] = auc((a[k] * b[k]).sum(1), y)
        if replay:
            r["loss"], r["rr"] = np.mean(list(r["sources"].values()), 0).tolist()
        print(
            k,
            *(
                round(x, 5)
                for x in [
                    r.get("loss", 0),
                    r.get("rr", 0),
                    r["marco"]["mrr10"],
                    r["marco"]["accuracy"],
                    r["nli"]["accuracy"],
                    r["paws"],
                ]
            ),
        )
    write_json(
        name + "-dev.json",
        dict(configs=model.configs, results=output, seconds=time.monotonic() - t0),
    )
    return output


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    model = Span()
    ready = len(list(OUT.glob("replay-*.npz"))) == 9
    screen(model, "span" if ready else "span-early", ready)

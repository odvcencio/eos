"""Compare equal-size ways of using order. Select on development data only."""

import json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from word_gain import SEED, grade, initial, objective, triples, validation, write_json
from word_pool import FEATURES, ORDER, basis, combine, recipes
from word_prepare import OUT


def auc(labels, score):
    labels = np.asarray(labels)
    score = np.asarray(score)
    pos = int(labels.sum())
    if (
        not np.isfinite(score).all()
        or not np.isin(labels, [0, 1]).all()
        or not 0 < pos < len(labels)
    ):
        raise ValueError("invalid pair scores or labels")
    ranks = rankdata(score, method="average")
    return float(
        (ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(labels) - pos))
    )


def load_scales(name):
    return torch.as_tensor(
        np.load(OUT / (name + "-scales.npy")).astype(np.float32), device="cuda"
    )


def paws(split, signs, w, limit=None):
    with np.load(OUT / ("paws_" + split + ".npz")) as f:
        labels = f["labels"][:limit]
        ids = [
            torch.as_tensor(f[k][:limit].astype(np.int32), device="cuda")
            for k in ("a", "b")
        ]
    return labels, [basis(v, signs, w) for v in ids]


def expand(rows, signs, w, limit=None):
    return [basis(rows[k][:limit], signs, w) for k in ("q", "p", "n")]


def tune(signs, w, source):
    """Fit nine pooling terms shared by every token and every input."""
    torch.manual_seed(SEED)
    rows = triples(source)
    take = torch.randperm(len(rows["q"]), device="cuda")[:16384]
    train = {k: v[take] for k, v in rows.items()}
    features = expand(train, signs, w)
    labels, pa = paws("train", signs, w)
    y = torch.as_tensor(labels, device="cuda")
    pos = torch.where(y == 1)[0]
    neg = torch.where(y == 0)[0]
    starts = [0.35, 0.12, 0.16, 0.20, 0.08, 0.05, 0.14, 0.08]
    bounds = torch.tensor(
        [0.95, 0.95, 0.85, 0.85, 0.60, 0.80, 0.75, 0.50], device="cuda"
    )
    outputs = {}
    for strength in (0.0, 0.75, 3.0, 10.0):
        x = torch.tensor(starts, device="cuda", requires_grad=True)
        opt = torch.optim.Adam([x], lr=0.026)
        history = []
        for i in range(225):
            ix = torch.randint(len(take), (512,), device="cuda")
            coeff = torch.cat([x.new_ones(1), x])

            def weighted(t, index):
                return F.normalize((t[index] * coeff[None, :, None]).sum(1))

            vec = [weighted(t, ix) for t in features]
            old = [F.normalize(t[ix, 0]) for t in features]
            loss = objective({k: train[k][ix] for k in ("groups", "margin")}, vec, old)
            p = pos[torch.randint(len(pos), (384,), device="cuda")]
            n = neg[torch.randint(len(neg), (384,), device="cuda")]
            j = torch.cat([p, n])
            sim = (weighted(pa[0], j) * weighted(pa[1], j)).sum(1)
            a, b = sim.chunk(2)
            loss = loss + strength * F.softplus(14 * (b - a)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.copy_(torch.minimum(x.clamp_min(0), bounds))
                if i >= 175:
                    history.append(x.clone())
        value = torch.stack(history).mean(0).tolist()
        outputs["fit" + str(strength)] = {
            k: round(v, 3)
            for k, v in zip(FEATURES[1:], value, strict=True)
            if v >= 0.02
        }
    return outputs


def study(source="control"):
    signs, _ = initial()
    w = load_scales(source)
    tuned = tune(signs, w, source)
    print("fitted", json.dumps(tuned), flush=True)
    dev = triples("dev")
    nli = triples("nli_dev")
    x = expand(dev, signs, w)
    z = expand(nli, signs, w)
    labels, pa = paws("validation", signs, w)
    scores = {}

    def score(name, c):
        mm = validation([combine(t, c) for t in x], dev["groups"])
        nn = validation([combine(t, c) for t in z])
        pred = (combine(pa[0], c) * combine(pa[1], c)).sum(1).cpu().numpy()
        result = {"coeff": c, "marco": mm, "nli": nn, "paws": auc(labels, pred)}
        result["grade"] = grade(result)
        scores[name] = result
        return result

    for name, coeff in [*recipes(), *tuned.items()]:
        score(name, coeff)
    # Keep exact recipe labels, including the feature-removal ablations.
    for name, coeff in tuned.items():
        score(name + "-bag", {k: v for k, v in coeff.items() if k not in ORDER})
        score(name + "-order", {k: v for k, v in coeff.items() if k in ORDER})
    base = scores["plain"]
    anchor = max(
        (
            (name, r)
            for name, r in scores.items()
            if not set(ORDER).intersection(r["coeff"])
        ),
        key=lambda x: x[1]["grade"],
    )
    # Test a continuum between the best order-free recipe and each fitted order recipe.
    for name, coeff in tuned.items():
        for strength in (0.25, 0.5, 0.75, 1.0):
            c = anchor[1]["coeff"].copy()
            c.update(
                {k: round(v * strength, 4) for k, v in coeff.items() if k in ORDER}
            )
            score("blend-" + name + "-" + str(strength), c)
    options = {k: v for k, v in scores.items() if set(ORDER).intersection(v["coeff"])}
    guard = max(base["grade"], anchor[1]["grade"]) - 0.012
    eligible = {k: v for k, v in options.items() if v["grade"] >= guard}
    ranking = sorted(
        eligible or options,
        key=lambda k: scores[k]["grade"] + 0.16 * scores[k]["paws"],
        reverse=True,
    )
    best = ranking[0]
    diagnostic = max(options, key=lambda k: scores[k]["paws"])
    for key in ["plain", anchor[0], best, diagnostic, *tuned]:
        print(
            key,
            round(scores[key]["grade"], 4),
            round(scores[key]["paws"], 4),
            scores[key]["coeff"],
            flush=True,
        )
    write_json(
        "pooling.json",
        dict(
            source=source,
            score=scores,
            anchor=anchor[0],
            best=best,
            diagnostic=diagnostic,
            guard=guard,
            eligible=len(eligible),
        ),
    )


if __name__ == "__main__":
    study()

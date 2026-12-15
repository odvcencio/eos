"""Learn sparse changes in meaning from public NLI training triples alone."""

import json
import math
from collections import Counter
import numpy as np
from word_prepare import OUT, reference

V = 8192


def present(rows, two):
    if two:
        a, b = rows[:, :-1], rows[:, 1:]
        mask = (a != 0) & (b != 0)
        i = np.nonzero(mask)[0]
        code = a[mask].astype(np.int64) * V + b[mask]
    else:
        mask = rows != 0
        i = np.nonzero(mask)[0]
        code = rows[mask].astype(np.int64)
    return np.unique((i << 26) | code)


def difference(keys, other):
    ids = np.setdiff1d(keys, other, assume_unique=True) & ((1 << 26) - 1)
    x, n = np.unique(ids, return_counts=True)
    return Counter(dict(zip(x.tolist(), n.tolist(), strict=True)))


def measure(q, p, n):
    counts = [Counter() for _ in range(4)]
    for two in (False, True):
        a, b, c = [present(rows, two) for rows in (q, p, n)]
        for i, (x, y) in enumerate(((c, a), (b, a), (a, c), (a, b))):
            counts[i].update(difference(x, y))
    return counts


def candidates(shards):
    # A topic appearing primarily in the collection of negative hypotheses
    # is not enough. Reward features that also work in the other direction.
    common = set.intersection(*(set(x[0]) for x in shards))
    ranked = []
    for k in common:
        support = 0
        score = []
        for counters in shards:
            add, add_pos, drop, drop_pos = (c[k] for c in counters)
            left = math.log((add + 12) / (add_pos + 12))
            right = math.log((drop + 6) / (drop_pos + 6))
            support += add + drop
            score.append(
                (0.7 * left + 0.3 * right) if add >= 30 and drop > drop_pos else 0.0
            )
        quality = min(score)
        if quality > 0.35:
            ranked.append(
                dict(
                    code=k,
                    count=support,
                    log_odds=round(quality, 5),
                    rank=quality * math.log1p(support),
                )
            )
    ranked.sort(key=lambda r: (-r["rank"], r["code"]))
    return ranked[:32]


def train():
    with np.load(OUT / "nli.npz") as rows:
        data = [rows[k] for k in ("q", "p", "n")]
    if len(data[0]) < 100000:
        raise ValueError("too few triples")
    # Require the pattern to replicate across disjoint halves.
    folds = np.array_split(np.random.default_rng(1337).permutation(len(data[0])), 2)
    terms = candidates([measure(*(r[idx] for r in data)) for idx in folds])
    if not terms:
        raise ValueError("no stable cues")
    tok = reference().tok
    for row in terms:
        code = row["code"]
        row["words"] = [tok.id_to_token(i) for i in (code // V, code % V) if i]
    print(
        "training terms",
        len(terms),
        [(x["words"], x["log_odds"]) for x in terms],
        flush=True,
    )
    (OUT / "meaning-cues.json").write_text(
        json.dumps(dict(triples=len(data[0]), features=terms), indent=2)
    )


if __name__ == "__main__":
    train()

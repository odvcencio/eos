"""Can 32 term fingerprints pay for dropping a bit per document dimension?

The retrieval experiment always uses frozen Focus. Only index payload changes.
The three-bit and four-bit budgets exclude the same constant file header.
"""

import argparse
import json
import time

import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT, load
from word_bench import packed, chunks
from word_domains import DOMAINS, corpus
from word_fresh import FULL, NANO, load_small
from word_gain import write_json
from word_prepare import OUT
from word_rotate import Center
from word_screen import tensors
from word_span import components, mix, split_words

SLOTS = 32
ALPHAS = (0.0, 0.025, 0.05, 0.10, 0.15, 0.2, 0.3, 0.45, 0.6)


def fingerprints(net, ids, n, scale):
    """One nonzero 16-bit hash per selected word. Keep each once per row."""
    words = split_words(ids, n, net.continuation)
    h = 1 + mix(words.code) % 65535
    key = (words.doc << 16) | h
    unique, inv = key.unique(return_inverse=True)
    # Rank with the encoder's own salience and three-bit frequency prior.
    weight = words.sum(scale.square()).sqrt() * (1 + 0.6 * words.mean(net.idf[ids]))
    priority = weight.new_zeros(len(unique)).scatter_add_(0, inv, weight)
    by_weight = priority.argsort(descending=True, stable=True)
    doc = unique >> 16
    order = by_weight[doc[by_weight].argsort(stable=True)]
    d = doc[order]
    idx = torch.arange(len(d), device=ids.device)
    starts = F.pad(d[1:] != d[:-1], (1, 0), value=True)
    rank = idx - torch.where(starts, idx, 0).cummax(0)[0]
    keep = (rank < SLOTS) & (priority[order] > 0)
    codes = torch.zeros((len(n), SLOTS), device=n.device, dtype=torch.int32)
    values = priority.new_zeros(codes.shape)
    codes[d[keep], rank[keep]] = (unique[order[keep]] & 65535).int()
    values[d[keep], rank[keep]] = priority[order[keep]]
    return codes, F.normalize(values, p=1)


def features(enc, batches):
    vectors = []
    tokens = []
    weights = []
    for ids, n in batches:
        if not len(ids):
            vectors.append(enc.net.w.new_zeros(len(n), 512))
            tokens.append(ids.new_zeros(len(n), SLOTS))
            weights.append(enc.net.w.new_zeros(len(n), SLOTS))
            continue
        _, scale, raw = components(enc, ids, n)
        codes, w = fingerprints(enc.net, ids, n, scale)
        vectors.append(F.normalize(raw))
        tokens.append(codes)
        weights.append(w)
    return tuple(map(torch.cat, (vectors, tokens, weights)))


def rows(enc, data):
    def unpad(batch):
        valid = batch != 0
        return batch[valid], valid.sum(1)

    return features(enc, (unpad(part) for part in data.split(320)))


def quantize(x, bits):
    """Round to nearest even using the CPU index's three RMS clipping rule."""
    cap = (1 << (bits - 1)) - 1
    parts = []
    for part in x.split(8192):
        v = part.double()
        scale = torch.minimum(v.abs().amax(1), 3 * v.square().mean(1).sqrt()) / cap
        code = (v / scale[:, None].clamp_min(1e-12)).round().clamp(-cap, cap)
        parts.append(F.normalize(code.float()))
    return torch.cat(parts)


def rerank(q, d, relevance, alphas, mask=None, depth=100):
    query, tokens, weight = q
    vectors, docs, _ = d
    results = {}
    for bits in (4, 3):
        index = quantize(vectors, bits)
        bucket = {a: [] for a in alphas}
        for start in range(0, len(query), 128):
            sub = slice(start, start + 128)
            scores = query[sub] @ index.T
            if mask is not None:
                selfid = mask[sub]
                i = torch.where(selfid >= 0)[0]
                scores[i, selfid[i]] = -torch.inf
            # Stable row order breaks exact ties in both passes.
            rank = scores.argsort(dim=1, descending=True, stable=True)[
                :, :depth
            ].contiguous()
            dense = scores.gather(1, rank)
            lexical = (docs[rank][:, :, None, :] == tokens[sub][:, None, :, None]).any(
                -1
            )
            hit = (lexical * weight[sub][:, None, :]).sum(2)
            for a in alphas:
                order = (dense + a * hit).argsort(dim=1, descending=True, stable=True)[
                    :, :10
                ]
                top = rank.gather(1, order)
                bucket[a].append(relevance(sub, top))
        results[str(bits)] = {a: torch.cat(v) for a, v in bucket.items()}
    return results


def dev_rank(enc, key):
    if key == "dev":
        q, p, n, g = tensors("dev", ("q", "p", "n", "groups"))
        doc = torch.cat([p, n])
        keys = torch.cat([g[:, 1], g[:, 2]])
    else:
        q, doc, g = tensors(key, ("q", "p", "groups"), 2048)
        keys = g[:, 1]
    ids, inv = keys.unique(return_inverse=True)
    first = torch.full_like(ids, len(doc)).scatter_reduce_(
        0, inv, torch.arange(len(doc), device="cuda"), "amin"
    )
    discount = 1 / torch.arange(1, 11, device=q.device)

    def rr(sub, top):
        return ((ids[top] == g[sub, 1, None]) * discount).sum(1)

    return rerank(rows(enc, q), rows(enc, doc[first]), rr, ALPHAS)


def calibrate(enc):
    tasks = [p.stem for p in sorted(OUT.glob("replay-*.npz"))] + ["dev"]
    if len(tasks) != 10:
        raise ValueError("missing development data")
    dev = {}
    for task in tasks:
        result = dev_rank(enc, task)
        dev[task] = {
            b: {a: float(v.mean()) for a, v in vals.items()}
            for b, vals in result.items()
        }
        print("development", task, flush=True)
    mean = {
        b: {a: sum(d[b][a] for d in dev.values()) / len(tasks) for a in ALPHAS}
        for b in ("3", "4")
    }
    selected = {b: max(ALPHAS, key=v.get) for b, v in mean.items()}
    print("mean", mean, "selected", selected, flush=True)
    write_json("sketch-dev.json", dict(dev=dev, mean=mean, selected=selected))


def ndcg(enc, task, q, d, rel, alphas, mask_self):
    def encode(texts, kind):
        data = packed(enc.tok, texts, task + "-" + kind)
        return features(enc, ((ids, n) for _, _, ids, n in chunks(data)))

    a = encode([q[k] for k in rel], "queries")
    b = encode(list(d.values()), "documents")
    inverse = {k: i for i, k in enumerate(d)}
    selfids = None
    if mask_self:
        if any(grades.get(key, 0) > 0 for key, grades in rel.items()):
            raise ValueError("refusing to mask a relevant document")
        selfids = torch.tensor([inverse.get(k, -1) for k in rel], device="cuda")
    # Sparse relevance lookup. Missing positives still count toward ideal DCG.
    discount = 1 / torch.log2(torch.arange(2, 12, device="cuda").float())
    ideal = []
    keys = []
    grades = []
    for i, row in enumerate(rel.values()):
        ideal.append(
            sorted(row.values(), reverse=True)[:10] + [0.0] * (10 - min(10, len(row)))
        )
        for key, score in row.items():
            if key in inverse:
                keys.append(i * len(d) + inverse[key])
                grades.append(score)
    divisor = torch.tensor(ideal, device="cuda").float() @ discount
    if (divisor <= 0).any():
        raise ValueError("empty relevance")
    keys, order = torch.tensor(keys, device="cuda").sort()
    labels = torch.tensor(grades, device="cuda").float()[order]
    offsets = torch.arange(len(rel), device="cuda") * len(d)

    def relevance(sub, top):
        target = offsets[sub, None] + top
        idx = torch.searchsorted(keys, target).clamp_max(len(keys) - 1)
        return ((labels[idx] * (keys[idx] == target)) @ discount) / divisor[sub]

    result = rerank(a, b, relevance, alphas, selfids)
    return {
        bits: {
            str(alpha): dict(zip(rel, scores.tolist(), strict=True))
            for alpha, scores in arms.items()
        }
        for bits, arms in result.items()
    }


@torch.inference_mode()
def run(panels):
    torch.set_float32_matmul_precision("highest")
    enc = Center()
    for panel in panels:
        if panel == "dev":
            calibrate(enc)
            continue
        selected = json.loads((OUT / "sketch-dev.json").read_text())["selected"]
        alphas = sorted(set([0.0, *selected.values()]))
        start = time.monotonic()
        output = {}
        tasks = {
            "beir": ARCHIVES | HELD_OUT,
            "nano": NANO,
            "domains": DOMAINS,
            "full": FULL,
        }[panel]
        for name in tasks:
            reader = {
                "beir": load,
                "nano": load_small,
                "domains": corpus,
                "full": corpus,
            }[panel]
            q, d, rel = reader(name)
            values = ndcg(
                enc, name, q, d, rel, alphas, panel != "beir" or name in HELD_OUT
            )
            output[name] = {}
            for bit in ("4", "3"):
                for variant, alpha in (("dense", 0.0), ("terms", selected[bit])):
                    scores = values[bit][str(alpha)]
                    output[name][bit + variant] = dict(
                        mean=sum(scores.values()) / len(scores), per_query=scores
                    )
            print(
                name,
                [round(v["mean"], 5) for v in output[name].values()],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            del q, d, rel
        write_json("sketch-" + panel + ".json", dict(selected=selected, scores=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "panels", nargs="+", choices=("dev", "beir", "nano", "domains", "full")
    )
    run(parser.parse_args().panels)

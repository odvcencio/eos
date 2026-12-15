"""Train a sparse, shared polarity feature. No task labels at inference."""

import argparse
from pathlib import Path
import json
import torch
import torch.nn.functional as F

from word_bench import packed, chunks
from word_gate import Contextual
from word_gain import write_json, SEED
from word_prepare import OUT, batches, key, texts
from word_transfer import nevir


def split_data():
    dev = [
        json.loads(x)
        for x in Path("public/nevir_validation.jsonl").read_text().splitlines()
    ]
    train = [
        json.loads(x) for x in Path("public/nevir_train.jsonl").read_text().splitlines()
    ]
    if len(train) != 948 or len(dev) != 225:
        raise ValueError("unexpected negation set")
    fields = ("q1", "q2", "doc1", "doc2")
    blocked = set()
    reserved = set()
    # The shared corpus also contains the official training and validation
    # documents. Only the two candidates assigned to each test query are held out.
    test_docs = {
        did for b in batches("neg_top_ranked") for row in b["corpus-ids"] for did in row
    }
    if len(test_docs) != 2766:
        raise ValueError("wrong number of held-out candidates")
    for ds in ("neg_queries", "neg_corpus"):
        for ident, line in texts(ds):
            if ds == "neg_corpus" and ident not in test_docs:
                continue
            blocked.add(key(line))
            reserved.add(ident.split("_")[0])

    def reserve(rows):
        seen = set()
        out = []
        for r in rows:
            fields_here = {key(r[k]) for k in fields}
            if (
                r["id"] not in reserved
                and not blocked.intersection(fields_here)
                and len(fields_here) == 4
            ):
                out.append(r)
                seen.update(fields_here)
        blocked.update(seen)
        reserved.update(r["id"] for r in rows)
        return out

    valid = reserve(dev)
    used = reserve(train)
    print("independent examples", len(used), len(valid), flush=True)
    if len(used) < 500 or len(valid) < 100:
        raise ValueError("insufficient independent negative pairs")
    return [[r[k] for r in subset for k in fields] for subset in (used, valid)]


def counts(tok, lines):
    matrix = torch.zeros((len(lines), 8192), device="cuda")
    for start, end, ids, lens in chunks(packed(tok, lines)):
        ix = torch.repeat_interleave(
            torch.arange(end - start, device=ids.device), lens, output_size=len(ids)
        )
        matrix[start:end].view(-1).scatter_add_(
            0, ix * 8192 + ids, torch.ones(len(ids), device=ids.device)
        )
    return matrix


def mine(x, size):
    q1, q2, d1, d2 = x.view(-1, 4, x.shape[-1]).unbind(1)
    a = (q1 - q2).clamp(-1, 1)
    b = (d1 - d2).clamp(-1, 1)
    support = (b != 0).sum(0)
    shared = (a * b).sum(0).abs() / ((a.abs() + b.abs()).sum(0) + 5).sqrt()
    # The strongest signed agreement anchors a second pass which also
    # admits different cue words used on opposite sides of the same pair.
    seed = int(shared.argmax())
    align = (a * b[:, seed : seed + 1] + b * a[:, seed : seed + 1]).sum(0)
    cross = align.abs() / ((a.abs() + b.abs()).sum(0) + 5).sqrt()
    score = (shared + cross).masked_fill((support < 3) & (a.abs().sum(0) < 5), 0.0)
    return torch.argsort(score, descending=True, stable=True)[:size]


def project(v, z):
    # Reassign one coordinate. The remaining 511 retain their relative angles.
    base = F.normalize(v[:, :-1])
    new = torch.cat([base * torch.sqrt(1 - z.square())[:, None], z[:, None]], dim=1)
    return new * (v.square().sum(1) > 0)[:, None]


def diff(v):
    q1, q2, d1, d2 = v.view(-1, 4, v.shape[-1]).unbind(1)
    return torch.stack([torch.sum(q1 * (d1 - d2), 1), torch.sum(q2 * (d2 - d1), 1)], 1)


def results(v):
    d = diff(v)
    return dict(
        pairs=len(d),
        single=(d > 1e-6).float().mean().item(),
        both=(d > 1e-6).all(1).float().mean().item(),
        margin=d.min(1).values.mean().item(),
    )


def fit(family):
    torch.manual_seed(SEED)
    train, dev = split_data()
    print("examples", len(train) // 4, len(dev) // 4, flush=True)
    # Clone inference tensors before using them as constants for backprop.
    a, b = [family.encode(t)["half"].clone() for t in (train, dev)]
    x, y = [counts(family.tok, t) for t in (train, dev)]
    report = {"baseline": results(b), "train": len(x) // 4, "history": {}}
    best = -1.0
    picked = None
    for size in (4, 16, 48):
        ix = mine(x, size)
        xt, yt = x[:, ix], y[:, ix]
        for cap in (0.10, 0.17, 0.24):
            weight = torch.zeros(size, device="cuda", requires_grad=True)
            bias = torch.tensor(-0.7, device="cuda", requires_grad=True)
            optim = torch.optim.Adam([weight, bias], lr=0.065)
            for i in range(180):
                z = cap * torch.tanh(xt @ weight + bias)
                gap = diff(project(a, z))
                # Maximize the weaker of the two query margins. Rows sharing a
                # single preferred document cannot receive full credit.
                hinge = F.softplus((0.008 - gap) * 45)
                loss = (
                    hinge.mean()
                    + 0.65 * hinge.max(1).values.mean()
                    + 0.002 * weight.square().sum()
                    + 0.002 * bias.square()
                )
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            with torch.no_grad():
                w = weight.half().float()
                center = bias.half().float()
                val = results(project(b, cap * torch.tanh(yt @ w + center)))
                val.update(
                    cap=cap, ids=ix.tolist(), weight=w.tolist(), bias=center.item()
                )
                name = str(size) + "-" + str(cap)
                report["history"][name] = val
                grade = val["both"] + 0.25 * val["single"] - 0.1 * cap - 0.0003 * size
                if grade > best:
                    best = grade
                    picked = name
                print(name, round(val["both"], 3), round(val["single"], 3), flush=True)
    report["selected"] = picked
    print("selected", picked, "dev baseline", report["baseline"], flush=True)
    write_json("polarity.json", report)


class Polarity:
    def __init__(self):
        self.encoder = Contextual()
        trial = json.loads((OUT / "polarity.json").read_text())
        self.cfg = trial["history"][trial["selected"]]
        self.weight = torch.zeros(8192, device="cuda")
        self.weight[self.cfg["ids"]] = torch.tensor(self.cfg["weight"], device="cuda")
        self.configs = {
            "context": {},
            "neutral": {},
            "polarity": self.cfg,
            "gentle": self.cfg,
        }

    @torch.inference_mode()
    def encode(self, lines, cache=None):
        v = self.encoder.encode(lines, cache)["half"]
        z = []
        for _, _, ids, lengths in chunks(packed(self.encoder.tok, lines, cache)):
            z.append(torch.segment_reduce(self.weight[ids], "sum", lengths=lengths))
        cue = self.cfg["cap"] * torch.tanh(torch.cat(z) + self.cfg["bias"])
        return {
            "context": v,
            "neutral": project(v, cue * 0),
            "polarity": project(v, cue),
            "gentle": project(v, cue * 0.5),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    if args.fit:
        fit(Contextual())
    else:
        from word_transfer import known_texts, paraphrases
        from word_bench import sts
        from word_domains import cannot

        family = Polarity()
        known = known_texts()
        report = nevir(family, known)
        results_paws = paraphrases(family, known)
        report["paws"] = {k: v["auc"] for k, v in results_paws["scores"].items()}
        report["sts"] = sts(family, known)
        report["cannot"] = cannot(family, known)
        write_json("polarity-test.json", report)
        for name, r in report["scores"].items():
            print(
                name,
                r["both"],
                r["single"],
                report["paws"][name],
                report["cannot"]["scores"][name]["auc"],
                report["sts"][name]["stsb"]["spearman"],
            )

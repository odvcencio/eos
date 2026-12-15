"""Distill teacher neighborhoods into Focus's existing salience parameters."""

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from beir import load, ARCHIVES, HELD_OUT
from word_bench import beir_suite, packed, chunks
from word_lead import Lead
from word_span import components
from word_prepare import key, batches
from fetch import fetch

TEACHERS = [
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
]


def corpus():
    blocked = set()
    for name in ARCHIVES | HELD_OUT:
        queries, docs, _ = load(name)
        blocked.update(map(key, queries.values()))
        blocked.update(map(key, docs.values()))
    spec = json.loads(Path("word_data.json").read_text())
    texts = []
    for name, column in [("queries", "query"), ("passages0", "passage")]:
        fetch((name, spec[name]))
        start = len(texts)
        for batch in batches(name):
            for s in batch[column]:
                h = key(s)
                if s.strip() and h not in blocked:
                    texts.append(s)
                    blocked.add(h)
                if len(texts) == start + 12288:
                    break
            if len(texts) == start + 12288:
                break
    return texts


@torch.no_grad()
def teacher(name, rev, texts):
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = (
        AutoModel.from_pretrained(name, revision=rev, use_safetensors=True)
        .eval()
        .half()
        .cuda()
    )
    out = []
    for i in range(0, len(texts), 128):
        x = tok(
            texts[i : i + 128],
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="pt",
        ).to("cuda")
        z = model(**x).last_hidden_state.float()
        mask = x.attention_mask[:, :, None]
        out.append(
            F.normalize(z[:, 0] if name.startswith("BAAI") else (z * mask).sum(1))
        )
    print(name, len(texts))
    return torch.cat(out)


def train():
    texts = corpus()
    teachers = [teacher(*t, texts) for t in TEACHERS]
    student = Lead()
    net = student.net
    init = net.flat().detach().clone()
    opt = torch.optim.AdamW(net.net.parameters(), lr=0.003, weight_decay=0)
    rng = np.random.default_rng(143)
    for epoch in range(4):
        losses = []
        for idx in rng.permutation(len(texts)).reshape(-1, 256):
            data = packed(student.tok, [texts[i] for i in idx])
            z = F.normalize(
                torch.cat(
                    [components(student, ids, n)[2] for _, _, ids, n in chunks(data)]
                )
            )

            def scores(v):
                return (v @ v.T).fill_diagonal_(-1)

            target = sum(scores(v[idx]) for v in teachers) / len(teachers)
            loss = F.kl_div(
                (scores(z) / 0.065).log_softmax(1),
                (target / 0.04).softmax(1),
                reduction="batchmean",
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(epoch, np.mean(losses), float((net.flat().detach() - init).norm()))
        np.save(f"student{epoch}.npy", net.flat().detach().cpu().numpy())


class Trial(Lead):
    def __init__(self):
        super().__init__()
        self.configs = {k: {} for k in ("original", "early", "distilled", "pooled")}
        self.initial = self.net.flat().detach().clone()
        self.params = [
            torch.tensor(np.load(f"student{i}.npy"), device="cuda") for i in (0, 3)
        ]

    def variants(self, ids, n):
        if not len(ids):
            return {k: self.net.signs.new_zeros(len(n), 512) for k in self.configs}
        self.net.assign(self.initial)
        base = super().variants(ids, n)["short"]
        self.net.assign(self.params[0])
        early = F.normalize(components(self, ids, n)[2])
        self.net.assign(self.params[1])
        trained = super().variants(ids, n)
        return dict(
            original=base,
            early=early,
            distilled=trained["original"],
            pooled=trained["short"],
        )


if __name__ == "__main__":
    torch.manual_seed(143)
    train()
    beir_suite(Trial(), ARCHIVES | HELD_OUT, "distill")

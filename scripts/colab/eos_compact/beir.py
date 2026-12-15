"""Full-corpus English BEIR test queries. No index approximation or re-ranking."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import zipfile

import requests
import torch

ARCHIVES = {
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
}


# Reserved for a second evaluation after choosing student sizes. These
# corpora are never consulted by vocabulary fitting or student optimization.
HELD_OUT = {
    "scidocs": "96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
    "arguana": "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
    "trec-covid": "120f42a7864d2214234537733c0d2c6684e42fdfafff2c5eacf98afca6656aa0",
}


def load(name):
    expected = (ARCHIVES | HELD_OUT)[name]
    archive = Path("public") / (name + ".zip")
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
        resp = requests.get(url, timeout=150)
        resp.raise_for_status()
        if hashlib.sha256(resp.content).hexdigest() != expected:
            raise ValueError("bad archive")
        archive.write_bytes(resp.content)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("corrupt archive")
    with zipfile.ZipFile(archive) as z:

        def lines(file):
            return z.read(name + "/" + file).decode().removesuffix("\n").split("\n")

        docs = {}
        for r in map(json.loads, lines("corpus.jsonl")):
            docs[str(r["_id"])] = (r.get("title", "") + " " + r["text"].strip()).strip()
        queries = {str(r["_id"]): r["text"] for r in map(json.loads, lines("queries.jsonl"))}
        rel = defaultdict(dict)
        for line in lines("qrels/test.tsv")[1:]:
            qid, did, relevance = line.split("\t")[:3]
            if int(relevance) > 0:
                rel[qid][did] = float(relevance)
        return queries, docs, dict(rel)


def measure(q, d, docs, rel, *, mask_self=False):
    assert q.shape[0] == len(rel) and d.shape[0] == len(docs)
    if not torch.isfinite(q).all() or not torch.isfinite(d).all():
        raise ValueError("nonfinite embedding")
    inverse = {k: i for i, k in enumerate(docs)}
    # ArguAna has five judged positives missing from its released corpus.
    # They still count in ideal DCG and recall but can never be retrieved.
    missing = sorted({did for row in rel.values() for did in row if did not in inverse})
    if missing and not mask_self:
        raise ValueError("unexpected missing document in a screening dataset")
    columns = {**inverse, **{key: i for i, key in enumerate(missing, len(docs))}}
    truth = torch.zeros(len(rel), len(columns))
    for i, row in enumerate(rel.values()):
        for did, score in row.items():
            truth[i, columns[did]] = score
    truth = truth.to(q.device)
    sims = q @ d.T
    if mask_self:
        # Many ArguAna queries also occur verbatim as corpus documents.
        # Mask only the matching id, leaving all other texts in the index.
        identical = [(i, inverse[key]) for i, key in enumerate(rel) if key in inverse]
        if identical:
            i, j = zip(*identical)
            if (truth[list(i), list(j)] > 0).any():
                raise ValueError("self document is a positive judgment")
            sims[list(i), list(j)] = -torch.inf
        indices = sims.argsort(dim=1, descending=True, stable=True)[:, :10]
    else:
        indices = sims.topk(10).indices
    ranked = truth.gather(1, indices)
    discount = 1 / torch.log2(torch.arange(2, 12, device=q.device).float())
    ndcg = (ranked @ discount) / (truth.topk(10).values @ discount)
    recall = (ranked > 0).sum(1) / (truth > 0).sum(1)
    return {
        "queries": len(rel),
        "documents": len(docs),
        "missing_positives": len(missing),
        "ndcg@10": ndcg.mean().item(),
        "recall@10": recall.mean().item(),
        "per_query": dict(zip(rel, ndcg.tolist())),
    }

"""Build an optional open-book reader for short training notes.
Only the train question text selects notes. All answer checks are after search.
"""

from collections import defaultdict, Counter
import json
import math
import re
import gzip
import random
import hashlib
from pathlib import Path
import numpy as np
from evaluate_lm import normalized
from check_gates import rows


def words(text):
    return [s.lower() for s in re.findall(r"[a-zA-Z0-9]+", text)]


class Notes:
    def __init__(self, qa):
        self.qa = qa
        self.n = len(qa)
        p = defaultdict(list)
        lengths = []
        for n, (q, a) in enumerate(qa):
            tokens = words(q)
            lengths.append(len(tokens))
            for t in set(tokens):
                p[t].append(n)
            for t in set(zip(tokens, tokens[1:])):
                p[t].append(n)
        self.idx = {
            k: (
                math.log((self.n + 1) / (len(post) + 0.5)) * (0.55 if isinstance(k, tuple) else 1.0),
                np.asarray(post, dtype=np.int32),
            )
            for k, post in p.items()
            if len(post) < 0.12 * self.n and (not isinstance(k, tuple) or len(post) > 1)
        }
        arr = np.asarray(lengths, dtype=np.float64)
        self.norm = 0.65 + 0.35 * arr / max(1.0, arr.mean())

    def search(self, q, k=3, skip=-1):
        tokens = words(q)
        query = sorted(set(tokens)) + sorted(set(zip(tokens, tokens[1:])))
        scores = np.zeros(self.n, dtype=np.float64)
        for t in query:
            if t in self.idx:
                w, ids = self.idx[t]
                scores[ids] += w
        scores /= self.norm
        scores = np.rint(scores * 1e6)
        if skip >= 0:
            scores[skip] = 0
        ids = np.flatnonzero(scores > 0)
        if len(ids) > k:
            threshold = np.partition(scores[ids], -k)[-k]
            ids = ids[scores[ids] >= threshold]
        return [
            (int(i), float(scores[i]) * 1.0e-6) for i in ids[np.argsort(-scores[ids], kind="stable")][:k]
        ]


def evaluate(notes, cases):
    counts = defaultdict(Counter)
    norms = {tuple(words(q)) for q, _ in notes.qa}
    for item in cases:
        name = item["kind"]
        query = item["question"]
        assert tuple(words(query)) not in norms
        found = notes.search(query, 3)

        def norm(t):
            return normalized(t, name)

        gold = set(map(norm, [item["answer"], *item["aliases"]])) - {""}
        answers = [norm(notes.qa[i][1]) for i, _ in found]
        counter = counts[name]
        counter["total"] += 1
        for k in (1, 2, 3):
            counter["oracle_" + str(k)] += int(bool(gold.intersection(answers[:k])))
        weights = Counter()
        for ans, (_, score) in zip(answers, found):
            if ans:
                weights[ans] += score**3
        counter["vote"] += int(bool(weights) and weights.most_common(1)[0][0] in gold)
    return dict(counts)


def collect(file):
    qa = []
    with file.open(newline="\n") as f:
        for raw in f:
            item = json.loads(raw)
            if item["kind"] in ("open_nq", "trivia"):
                qa.append((item["question"], item["answer"]))
    return qa


def context(pairs):
    return "\n".join(f"Q: {q} A: {a}" for q, a in pairs) or "No notes."


def training(notes, dev_contexts):
    from tasks import row, SEED

    rng = random.Random(SEED + 311)
    positives, negatives = [], []
    seen = set(dev_contexts)
    for i, (q, a) in enumerate(notes.qa):
        if i % 20000 == 0:
            print("indexed", i, len(positives), len(negatives))
        group = [notes.qa[k] for k, _ in notes.search(q, 3, skip=i) if words(notes.qa[k][0]) != words(q)]
        if not group:
            continue
        text = context(group)
        if text in seen:
            continue
        seen.add(text)
        label = normalized(a, "open_nq")
        matches = [b for _, b in group if label and normalized(b, "open_nq") == label]
        if matches:
            # Occasionally re-order notes so copying the first is insufficient.
            if rng.random() < 0.20:
                rng.shuffle(group)
            positives.append(row("matched", q, matches[0], context(group), tags=["facts"]))
        else:
            negatives.append(row("distractor", q, a, text, tags=["facts"]))
    # Use the true answer when retrieval misses. No invented abstention label.
    cases = positives + rng.sample(negatives, min(len(negatives), len(positives)))
    rng.shuffle(cases)
    return cases


def build():
    from qa_common import tokenize_supervised
    from tasks import save_examples, render, usable
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("small_general/tokenizer.json")
    qa = collect(Path("examples/general.jsonl"))
    splits = {k: rows(Path("examples/" + k + ".jsonl")) for k in ("closed_dev", "closed")}
    forbidden = {tuple(words(x["question"])) for group in splits.values() for x in group}
    pool = [(q, a) for q, a in qa if tuple(words(q)) not in forbidden]
    notes = Notes(pool)
    raw = b"".join(
        (json.dumps([q, a], ensure_ascii=False, separators=(",", ":")) + "\n").encode() for q, a in pool
    )
    out = Path("notes.jsonl.gz")
    out.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    report = {
        "pairs": len(pool),
        "dropped": len(qa) - len(pool),
        "compressed_bytes": out.stat().st_size,
        "notes_sha256": hashlib.sha256(raw).hexdigest(),
    }
    blocked = set()
    for name, examples in splits.items():
        report[name] = evaluate(notes, examples)
        queries = []
        for x in examples:
            ids = [i for i, _ in notes.search(x["question"])]
            text = context([pool[i] for i in ids])
            blocked.add(text)
            entry = {**x, "context": text, "tags": ["facts"], "note_ids": ids}
            if not usable(entry) or len(tok.encode(render(entry)).ids) > 480:
                raise ValueError("oversized or invalid record")
            queries.append(entry)
        save_examples("notes_" + name, queries)
        print(name, report[name])
    cases = training(notes, blocked)
    selected = [x for x, _, _ in tokenize_supervised(cases, tok, 176) if x["context"] not in blocked]
    dev = rows(Path("examples/notes_closed_dev.jsonl"))
    dev = [x for x, _, _ in tokenize_supervised(dev, tok, 176)]
    save_examples("notes_train", selected)
    save_examples("notes_dev", dev)
    report.update({"training": dict(Counter(x["kind"] for x in selected)), "dev": len(dev)})
    print(report)
    Path("notes-test.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    build()

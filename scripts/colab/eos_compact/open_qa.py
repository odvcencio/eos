"""Additional public short-answer supervision and two closed-book test slices."""

from collections import Counter
import hashlib
import json
import random

import ahocorasick
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from evidence import blocked_questions, stem
from prepare import OUT
from tasks import QA, SEED, row, save_examples, stream, usable

SOURCES = ("open_nq", "trivia")


def convert(name, entry):
    q = " ".join(entry["question"].split()).strip(" ?")
    if name == "open_nq":
        answers = entry["answer"]
    else:
        ans = entry["answer"]
        answers = [ans["value"], *ans["aliases"]]
    refs = list(dict.fromkeys(" ".join(answer.split()) for answer in answers if answer and answer.strip()))
    if not refs or not q or not stem(q):
        return None
    if q[-1] not in ".!":
        q += "?"
    item = row(name, q[0].upper() + q[1:], refs[0], aliases=refs[1:])
    return item if usable(item) else None


def items(source, dev):
    name = source + "_dev" if dev else source
    seen = set()
    for entry in stream(name):
        item = convert(source, entry)
        if item is None:
            continue
        key = stem(item["question"])
        if key not in seen:
            seen.add(key)
            yield key, item


def in_training_tokens(pool):
    """Scan the actual initial and extension shards for verbatim prompt tokens.

    This catches question reuse in prose in addition to the normalized check
    against structured training rows. It cannot rule out paraphrases or exposure
    by third-party controls. Each 16-bit token is below the surrogate range.
    """
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    if tok.get_vocab_size() >= 0xD800:
        raise ValueError("unexpected vocabulary")
    patterns = {}
    for k, item in pool.items():
        s = item["question"].rstrip("?.! ")
        for q in {s, s.lower(), s[0].lower() + s[1:]}:
            for prefix in ("", " "):
                code = "".join(map(chr, tok.encode(prefix + q).ids))
                if code:
                    patterns.setdefault(code, set()).add(k)
    matcher = ahocorasick.Automaton()
    for code, keys in patterns.items():
        matcher.add_word(code, tuple(sorted(keys)))
    matcher.make_automaton()
    overlap = max(map(len, patterns))
    names = list(json.loads((OUT / "sizes.json").read_text()))
    names += list(json.loads((OUT / "additional.json").read_text())["sizes"])
    conflicts = set()
    for name in names:
        carry = ""
        with (OUT / (name + ".bin")).open("rb") as f:
            while block := f.read(8 << 20):
                text = carry + block.decode("utf-16-le")
                for _, keys in matcher.iter(text):
                    conflicts.update(keys)
                carry = text[-overlap:]
        print(name, len(conflicts))
    return conflicts


def build():
    reserved = blocked_questions()
    dev = {}
    for name in SOURCES:
        for k, item in items(name, True):
            if len(k) > 16 and k not in reserved:
                dev.setdefault(k, item)
    reserved.update(dev)
    observed = set()
    for split in ["instructions", "specialists", "concise", "evidence"]:
        for line in (QA / (split + ".jsonl")).open():
            q = stem(json.loads(line)["question"])
            if q in dev:
                observed.add(q)
    for name, col in [("nq", "query"), ("goo", "question"), ("goo1", "question")]:
        for batch in pq.ParquetFile(f"public/{name}.parquet").iter_batches(8192, columns=[col]):
            for q in batch.column(0).to_pylist():
                k = stem(q or "")
                if k in dev:
                    observed.add(k)
    for name in SOURCES:
        for key, _ in items(name, False):
            if key in dev:
                observed.add(key)
    before = len(observed)
    observed.update(in_training_tokens(dev))
    rng = random.Random(SEED + 432)
    heldout = []
    validation = []
    for name in SOURCES:
        pool = [x for k, x in dev.items() if x["kind"] == name and k not in observed]
        sample = rng.sample(pool, 640)
        heldout.extend(sample[:512])
        validation.extend(sample[512:])
    save_examples("closed", heldout)
    save_examples("closed_dev", validation)
    counts = Counter()
    chosen = set()
    with (QA / "general.jsonl").open("w") as out:

        def emit(item):
            counts[item["kind"]] += 1
            print(json.dumps(item, ensure_ascii=False), file=out)

        for line in (QA / "evidence.jsonl").open():
            item = json.loads(line)
            k = stem(item["question"])
            if k in dev:
                continue
            if item["kind"] in {"definition", "short_qa"} and rng.random() < 0.65:
                continue
            emit(item)
            if not item["context"]:
                chosen.add(k)
        for name in SOURCES:
            for k, item in items(name, False):
                if k in chosen or k in reserved:
                    continue
                if len(item["answer"]) > 96 or len(item["question"]) > 380 or not stem(item["answer"]):
                    continue
                emit({**item, "aliases": []})
                chosen.add(k)
    files = {
        name: hashlib.sha256((QA / (name + ".jsonl")).read_bytes()).hexdigest()
        for name in ("general", "closed", "closed_dev")
    }
    report = {
        "counts": counts,
        "candidate_questions": len(dev),
        "blocked_by_questions": before,
        "blocked_by_tokens_only": len(observed) - before,
        "sha256": files,
    }
    (QA / "general.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    build()

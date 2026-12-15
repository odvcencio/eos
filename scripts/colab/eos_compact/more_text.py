"""Pack the new language shards using the first run's fixed tokenizer."""

import hashlib
import json

import ahocorasick
from tokenizers import Tokenizer

from prepare import OUT, ASSISTANT, USER, pack
from tasks import QA, stream

EXTRA = {
    "wiki1": 170,
    "edu1": 490,
    "cosmo1": 295,
    "stories1": 95,
    "goo1": 135,
    "edu2": 490,
    "wiki2": 170,
    "cosmo2": 295,
}


def normalize(text):
    return " ".join(text.casefold().split())


def exclusion():
    # Hold out entire benchmark questions and long context fragments. Use
    # overlapping 16-word windows with stride 8 to catch quoted paragraphs.
    matcher = ahocorasick.Automaton()

    def add(raw, question=False):
        text = normalize(raw)
        if question and len(text) >= 20:
            matcher.add_word(text, 1)
        words = text.split()
        for i in range(0, len(words) - 15, 8):
            matcher.add_word(" ".join(words[i : i + 16]), 1)

    for example in stream("lambada"):
        add(example["text"])
    for source in ["arc_c_final", "arc_e_final", "openbook", "sciq_dev", "book_dev"]:
        for example in stream(source):
            add(example.get("question") or example["question_stem"], True)
    for split in ("dev", "test", "fresh"):
        for line in (QA / f"{split}.jsonl").open():
            example = json.loads(line)
            add(example["question"], True)
            add(example["context"])
    matcher.make_automaton()
    print("blocked strings", len(matcher))
    return matcher


def main():
    path = OUT / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    matcher = exclusion()
    seen = set()
    blocked = 0

    def exclude(text):
        nonlocal blocked
        norm = normalize(text.replace(USER, " ").replace(ASSISTANT, " "))
        if next(matcher.iter(norm), None) is not None:
            blocked += 1
            return True
        return False

    sizes = {}
    for name, limit in EXTRA.items():
        sizes[name] = pack(
            name, tok, seen, source=name.rstrip("0123456789"), limit_m=limit, exclude=exclude
        )
    meta = {"sizes": sizes, "excluded": blocked, "tokenizer": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(meta)
    (OUT / "additional.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

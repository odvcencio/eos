"""Fit the decoder's own tokenizer and pack public documents for causal training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

OUT = Path("tokens")
VOCAB = 12288
EOT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
# Match the CPU decoder's pretokenizer, including the boundary before numbers.
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|"
    r"[\r\n]+|[^\S\r\n]+(?= [^\s\p{N}])|[^\S\r\n]+"
)
# Upper bounds in millions of tokens. Shards can contain fewer tokens.
LIMITS = {
    "simple": 110,
    "wiki": 190,
    "edu": 450,
    "cosmo": 390,
    "stories": 88,
    "goo": 150,
    "nq": 23,
    "talk": 60,
    "squad": 27,
}


def prompt(question):
    return USER + question.strip() + ASSISTANT


def documents(name, source=None):
    source = source or name
    columns = {
        "nq": ["query", "answer"],
        "goo": ["question", "answer"],
        "squad": ["question", "context", "answers"],
        "talk": ["messages"],
    }
    parquet = pq.ParquetFile(f"public/{source}.parquet")
    for batch in parquet.iter_batches(batch_size=1024, columns=columns.get(name, ["text"])):
        for row in batch.to_pylist():
            if name == "squad":
                text = prompt(row["context"] + "\n" + row["question"]) + row["answers"]["text"][0]
            elif name in ("nq", "goo"):
                text = prompt(row.get("query") or row["question"]) + row["answer"].strip()
            elif name == "talk":
                parts = [x for x in row["messages"] if x["role"] in ("user", "assistant")]
                if len(parts) < 2 or parts[0]["role"] != "user" or parts[1]["role"] != "assistant":
                    continue
                text = prompt(parts[0]["content"]) + parts[1]["content"].strip()
            else:
                text = (row["text"] or "").strip()
            if len(text) < 40 or EOT in text:
                continue
            text = text[:24000]
            digest = hashlib.blake2b(" ".join(text.split()).encode(), digest_size=16).digest()
            # Identical normalized documents always have the same partition.
            yield text, digest, int.from_bytes(digest[:4], "little") % 512 == 0


def vocab_corpus():
    for name in LIMITS:
        chars = 0
        for text, _, dev in documents(name):
            if dev:
                continue
            yield text
            chars += len(text)
            if chars >= 6_000_000:
                break


def fit():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        vocab_corpus(),
        trainer=trainers.BpeTrainer(
            vocab_size=VOCAB,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
            special_tokens=[EOT, USER, ASSISTANT],
        ),
    )
    check_tokenizer(tokenizer)
    tokenizer.save(str(OUT / "tokenizer.json"))
    print("tokenizer ready")
    return tokenizer


def check_tokenizer(tokenizer):
    if tokenizer.get_vocab_size() != VOCAB or not isinstance(tokenizer.model, models.BPE):
        raise ValueError("expected the compact BPE vocabulary")
    for idx, token in enumerate((EOT, USER, ASSISTANT)):
        if tokenizer.token_to_id(token) != idx or tokenizer.id_to_token(idx) != token:
            raise ValueError(f"wrong special token at {idx}")
    for s in ["Is 1984 a leap year?", "  café Δ 🌲\n50%", "中文 테스트", prompt("What's 2 + 7?")]:
        if tokenizer.decode(tokenizer.encode(s).ids, skip_special_tokens=False) != s:
            raise ValueError("tokenizer failed byte-level round trip")


def reuse(path):
    data = path.read_bytes()
    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    check_tokenizer(tokenizer)
    # Re-serializing can change the digest of a compatible checkpoint.
    target = OUT / "tokenizer.json"
    if target.exists() and target.read_bytes() != data:
        raise FileExistsError("use a clean token directory for a different vocabulary")
    if not target.exists():
        target.write_bytes(data)
    return tokenizer


def pack(name, tok, seen, *, source=None, limit_m=None, exclude=None):
    limit = (limit_m or LIMITS[name]) * 1_000_000
    counts = [0, 0]
    pending = [[], []]
    end = tok.token_to_id(EOT)
    with (OUT / f"{name}.bin").open("wb") as train, (OUT / f"{name}.val").open("wb") as val:

        def flush(split):
            if not pending[split]:
                return
            examples = tok.encode_batch_fast(pending[split], add_special_tokens=False)
            tokens = np.asarray([n for ex in examples for n in ex.ids + [end]], dtype="<u2")
            tokens.tofile((train, val)[split])
            counts[split] += tokens.size
            pending[split].clear()

        for text, digest, split in documents(source or name, name):
            if digest in seen or (exclude is not None and exclude(text)):
                continue
            seen.add(digest)
            pending[split].append(text)
            if len(pending[split]) == 512:
                flush(split)
                if counts[0] >= limit:
                    break
        for split in (0, 1):
            flush(split)
    assert counts[0] > 0 and counts[1] > 512, (name, counts)
    print(name, counts)
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, help="reuse the exact tokenizer from an earlier checkpoint")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    tokenizer = reuse(args.tokenizer) if args.tokenizer else fit()
    seen = set()
    sizes = {n: pack(n, tokenizer, seen) for n in LIMITS}
    (OUT / "sizes.json").write_text(json.dumps(sizes, indent=2))

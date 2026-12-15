"""Additional tests of language modeling and general knowledge, with no needles."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from prepare import prompt
from publicref import refs, snapshot
from qa_common import load_base, source_id
from tasks import stream

LIMIT = 512


class Language:
    def __init__(self, name):
        self.local = name not in ("smol", "qwenlm")
        if self.local:
            self.model, self.tok = load_base(name, quantize=True)
            self.identity = source_id(Path(name))
        else:
            folder = snapshot(name)
            self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            self.model = AutoModelForCausalLM.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.bfloat16,
            ).cuda()
            self.identity = refs()[name]["revision"]
        self.model.eval()

    def encode(self, text):
        enc = self.tok.encode(text, add_special_tokens=False)
        return enc.ids if self.local else enc

    def question(self, text):
        if self.local:
            return self.encode(prompt(text))
        formatted = self.tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.encode(formatted)

    @torch.inference_mode()
    def logits(self, sequences, positions):
        # Right-padding cannot affect earlier states in causal attention. Project
        # only the positions being scored, especially for the large vocabularies.
        n = max(map(len, sequences))
        assert 0 < n <= LIMIT
        tokens = torch.tensor([x + [0] * (n - len(x)) for x in sequences], device="cuda")
        coords = torch.tensor(positions, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            if self.local:
                h = self.model(tokens, hidden_only=True)
            else:
                h = self.model.model(input_ids=tokens, use_cache=False).last_hidden_state
            return self.model.lm_head(h[coords[:, 0], coords[:, 1]]).float()


def batches(samples, size):
    order = sorted(range(len(samples)), key=lambda i: len(samples[i][0]))
    for i in range(0, len(order), size):
        yield order[i : i + size]


def completion(model, batch):
    rows = []
    clipped = 0
    for example in stream("lambada"):
        text = example["text"]
        prefix, space, word = text.rpartition(" ")
        if not space or not prefix or not word:
            raise ValueError("bad LAMBADA example")
        # Tokenize the space-prefixed answer separately, never guessing how
        # many subword units are part of the context.
        ctx, gold = model.encode(prefix), model.encode(space + word)
        assert gold and len(gold) < LIMIT and ctx
        clipped += int(len(ctx) + len(gold) > LIMIT)
        rows.append((ctx[-(LIMIT - len(gold)) :], gold))
    result = [None] * len(rows)
    for idx in batches(rows, batch):
        seq, positions, targets = [], [], []
        for j, i in enumerate(idx):
            ctx, gold = rows[i]
            seq.append(ctx + gold[:-1])
            positions.extend((j, len(ctx) - 1 + k) for k in range(len(gold)))
            targets.extend(gold)
        logits = model.logits(seq, positions)
        labels = torch.tensor(targets, device="cuda")
        loss = F.cross_entropy(logits, labels, reduction="none")
        hits = logits.argmax(-1).eq(labels)
        scores = torch.stack([loss, hits.float()], 1).cpu()
        offset = 0
        for i in idx:
            end = offset + len(rows[i][1])
            part = scores[offset:end]
            result[i] = [int(part[:, 1].all().item()), part[:, 0].sum().item()]
            offset = end
        assert offset == len(scores)
    return {
        "n": len(rows),
        "clipped": clipped,
        "exact": sum(x[0] for x in result) / len(rows),
        "word_perplexity": math.exp(sum(x[1] for x in result) / len(rows)),
        "records": result,
    }


def multiple_choice(model, name, batch):
    # Constrain the first output token to one of the option letters. Aggregate
    # both possible leading-space spellings when they are single tokens.
    labels = []
    for c in "ABCDE":
        options = [model.encode(s) for s in (c, " " + c)]
        valid = sorted({v[0] for v in options if len(v) == 1})
        if not valid:
            raise ValueError(f"no single-token label for {c}")
        labels.append(valid)
    assert len(set(sum(labels, []))) == sum(map(len, labels))
    rows = []
    for obj in stream(name):
        choices = obj["choices"]
        n = len(choices["label"])
        if not 2 <= n <= len(labels) or n != len(choices["text"]) or len(set(choices["label"])) != n:
            raise ValueError("invalid options")
        wanted = choices["label"].index(obj["answerKey"])
        question = obj.get("question") or obj["question_stem"]
        for i, part in enumerate(choices["text"]):
            question += f"\n{chr(65 + i)}) {part}"
        x = model.question(question + "\nAnswer with the letter.")
        if len(x) > LIMIT:
            raise ValueError("prompt too long")
        rows.append((x, wanted, n))
    results = [None] * len(rows)
    for idx in batches(rows, batch):
        seq = [rows[i][0] for i in idx]
        logits = model.logits(seq, [(j, len(x) - 1) for j, x in enumerate(seq)])
        scores = torch.stack([logits[:, ids].logsumexp(1) for ids in labels], 1).cpu()
        for j, i in enumerate(idx):
            _, gold, n = rows[i]
            results[i] = [gold, int(scores[j, :n].argmax()), n]
    distribution = Counter(x[0] for x in results)
    return {
        "n": len(rows),
        "exact": sum(a == b for a, b, _ in results) / len(rows),
        "majority": max(distribution.values()) / len(rows),
        "random_choice": sum(1 / n for _, _, n in results) / len(rows),
        "predictions": dict(Counter(x[1] for x in results)),
        "records": results,
    }


def evaluate(name, batch):
    model = Language(name)
    out = {
        "model": name,
        "identity": model.identity,
        "base_precision": "q4_sim" if model.local else "bf16",
        "holdouts_sha256": hashlib.sha256(Path("holdouts.json").read_bytes()).hexdigest(),
        "scores": {},
    }
    for task in ("lambada", "arc_e_final", "arc_c_final", "openbook"):
        stats = completion(model, batch) if task == "lambada" else multiple_choice(model, task, batch)
        print(name, task, {k: v for k, v in stats.items() if k != "records"})
        out["scores"][task] = stats
        Path("language-" + Path(name).name + ".json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["pretrained", "instruction", "smol", "qwenlm"])
    ap.add_argument("--batch", type=int, default=48)
    args = ap.parse_args()
    for name in args.models:
        evaluate(name, args.batch)
        gc.collect()
        torch.cuda.empty_cache()

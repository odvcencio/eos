"""A second instruction mix aimed at short answers and grounded reading."""

from collections import Counter, deque
import hashlib
import json
import random
import re

from tasks import QA, SEED, row, stream, usable

REJECT = re.compile(
    r"https?://|www\.|<[|/a-z]|(?:tool_call|function_call)|\{|\}|\[|\]|\x60{3}|"
    r"\b(?:click here|as an ai|disambiguation|may refer to|this article)\b",
    re.I,
)


def key(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def concise(s):
    s = " ".join(s.split())
    if REJECT.search(s):
        return ""
    match = re.search(r"(?<!\b[A-Z])(?<!\bMr)(?<!\bDr)(?<!\bSt)[.!?](?=\s|$)", s)
    if match:
        s = s[: match.end()]
    tokens = key(s).split()
    if not 4 <= len(tokens) <= 32 or len(s) > 205 or len(set(tokens)) < 0.56 * len(tokens):
        return ""
    return s


def articles(name, limit, rng):
    others = deque(maxlen=128)
    seen = set()
    count = 0
    for item in stream(name):
        title = (item["title"] or "").strip()
        if not 2 <= len(title) <= 48 or len(title.split()) > 6 or key(title) in seen:
            continue
        if re.search(r"[\[\]{}()|#:]", title):
            continue
        raw = (item["text"] or "").strip().split("\n", 1)[0][:950]
        first = concise(re.sub(r" \([^()]{1,150}\)", "", raw))
        if not first or not first.startswith(title + " ") or len(first) < len(title) + 12:
            continue
        relation = re.match(r" (is|are|was|were) (.+)", first[len(title) :])
        if not relation or not first.endswith("."):
            continue
        copula, rest = relation.groups()
        if re.search(r"\b(or|and)$", rest) or not "a" <= rest[0].lower() <= "z":
            continue
        seen.add(key(title))
        count += 1
        prefix = (
            "Who"
            if re.search(
                r"\b(actor|actress|composer|singer|writer|poet|scientist|footballer|politician|painter|king)\b",
                rest,
            )
            else "What"
        )
        question = f"{prefix} {copula} {title}?"
        if rng.random() < 0.18:
            question = rng.choice(
                ["Define {}.", "Tell me about {}.", "Describe {} in one sentence."]
            ).format(title)
        yield row("definition", question, first)
        if len(others) >= 4 and rng.random() < 0.35:
            pairs = rng.sample(list(others), rng.randint(1, 3))
            if not any(key(title) in key(x) for x in pairs):
                missing = rng.random() < 0.18
                if not missing:
                    pairs.insert(rng.randint(0, len(pairs)), first)
                yield row("grounded", question, "unknown" if missing else rest.rstrip("."), " ".join(pairs))
        others.append(first)
        if count >= limit:
            return


def sources(rng):
    for line in (QA / "instructions.jsonl").open():
        item = json.loads(line)
        if item["kind"] in ("chat", "qa"):
            continue
        yield item
    yield from articles("simple", 95000, rng)
    yield from articles("wiki", 45000, rng)
    count = 0
    for example in stream("goo"):
        q = " ".join((example["question"] or "").split())
        a = concise(example["answer"] or "")
        if not 10 <= len(q) <= 155 or not q.endswith("?") or REJECT.search(q) or not a:
            continue
        if not re.match(r"^(where|when|why|who|which|what|how (?:many|much|does|do|is))\b", q, re.I):
            continue
        if not a.endswith(".") or not a[0].isupper() or key(q) == key(a):
            continue
        yield row("short_qa", q[0].upper() + q[1:], a)
        count += 1
        if count >= 90000:
            break


def main():
    reserved = {
        key(json.loads(line)["question"])
        for split in ["dev", "test"]
        for line in (QA / f"{split}.jsonl").open()
    }
    seen = set()
    stats = Counter()
    h = hashlib.sha256()
    with (QA / "concise.jsonl").open("wb") as dst:
        for ex in sources(random.Random(SEED + 19)):
            q = key(ex["question"])
            identity = (q, hashlib.blake2b(ex["context"].encode(), digest_size=12).digest())
            if not usable(ex) or not q or q in reserved or identity in seen:
                continue
            seen.add(identity)
            data = (json.dumps(ex, ensure_ascii=False) + "\n").encode()
            dst.write(data)
            h.update(data)
            stats[ex["kind"]] += 1
    report = {"sha256": h.hexdigest(), "counts": dict(stats)}
    print(report)
    (QA / "concise.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Score free generation, using exact choices and ordered mixed answers."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import string
import unicodedata

from check_gates import query, rows

TASKS = ("geography", "elements", "ordering")


def normalized(text, kind=""):
    out = unicodedata.normalize("NFKC", text).lower()
    if kind in ("open_nq", "trivia"):
        # Strip English articles and punctuation while preserving numeric
        # signs and decimal points. Aliases come from the dataset itself.
        tokens = re.findall(r"[+-]?\d+(?:\.\d+)?|[^\W\d_]+", out.replace("−", "-"))
        return " ".join(t for t in tokens if t not in {"a", "an", "the"})
    if kind == "squad":
        out = "".join(ch for ch in out if ch not in string.punctuation)
        out = re.sub(r"\b(a|the|an)\b", " ", out)
    else:
        out = out.strip().strip(" .!,;:\"'*\x60")
    return " ".join(out.split())


def is_mixed(kind):
    return kind in (
        "mix",
        "classification_pair",
        "calendar_geography",
        "calendar_elements",
        "calendar_ordering",
    )


def exact(prediction, answer, kind):
    if kind in ("open_nq", "trivia") and not normalized(answer, kind):
        return False
    if is_mixed(kind):
        p, a = prediction.split("|"), answer.split("|")
        return len(p) == len(a) == 2 and all(normalized(x) == normalized(y) for x, y in zip(p, a))
    return normalized(prediction, kind) == normalized(answer, kind)


def token_f1(prediction, answer, kind):
    actual, wanted = [normalized(s, kind).split() for s in (prediction, answer)]
    if not actual or not wanted:
        return float(actual == wanted and kind not in ("open_nq", "trivia"))
    overlap = sum((Counter(actual) & Counter(wanted)).values())
    return 2 * overlap / (len(actual) + len(wanted))


def reference_present(prediction, answer, kind):
    """Lenient diagnostic only. A wrong explanation can contain a reference."""

    def words(s):
        return re.findall(
            r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)|[^\W\d_]+", unicodedata.normalize("NFKC", s).casefold()
        )

    mixed = is_mixed(kind)
    parts = answer.split("|") if mixed else [answer]
    if mixed and len(parts) != 2:
        return False
    tokens = words(prediction)
    pos = 0
    for part in parts:
        phrase = words(part)
        if not phrase:
            return False
        for i in range(pos, len(tokens) - len(phrase) + 1):
            if tokens[i : i + len(phrase)] == phrase:
                pos = i + len(phrase)
                break
        else:
            return False
    return True


def score(item, prediction):
    refs = [item["answer"]] + item["aliases"]
    kind = item["kind"]
    hit = any(exact(prediction, ref, kind) for ref in refs)
    f1 = max(token_f1(prediction, ref, kind) for ref in refs)
    mentioned = any(reference_present(prediction, ref, kind) for ref in refs)
    return {"exact": int(hit), "f1": f1, "reference_present": int(mentioned)}


def domain(ex):
    if ex["kind"] == "informal" or ex["kind"].startswith(("calendar_", "relation_")):
        return ex["kind"]
    if len(ex["tags"]) == 1:
        return ex["tags"][0]
    return ex["kind"]


def classification_labels(answer):
    topics = {"world", "sports", "business", "technology"}
    sentiment = {"negative", "positive"}
    return [
        topics if x.strip() in topics else sentiment if x.strip() in sentiment else set()
        for x in answer.split("|")
    ]


def summary(examples, results):
    groups = defaultdict(list)
    for i, result in results.items():
        item = examples[i]
        entry = score(item, result["answer"])
        if item["kind"] in {"news", "review", "classification_pair"}:
            labels = classification_labels(item["answer"])
            parts = [normalized(x) for x in result["answer"].split("|")]
            entry["valid_label"] = int(
                len(labels) == len(parts) and all(part in choices for part, choices in zip(parts, labels))
            )
        if "active" in result:
            entry["selection_correct"] = int(sorted(p["id"] for p in result["active"]) == item["tags"])
        groups[domain(item)].append(entry)
    return {
        key: {
            "n": len(records),
            **{metric: round(statistics.mean(x[metric] for x in records), 5) for metric in records[0]},
        }
        for key, records in sorted(groups.items())
    }


def paired_delta(examples, ref, treatment):
    rng = random.Random(159)
    groups = defaultdict(list)
    if not ref or not set(ref) <= set(treatment):
        raise ValueError("missing responses for paired evaluation")
    for i in sorted(ref):
        item = examples[i]
        groups[domain(item)].append(
            score(item, treatment[i]["answer"])["exact"] - score(item, ref[i]["answer"])["exact"]
        )
    out = {}
    for name, changes in sorted(groups.items()):
        n = len(changes)
        boot = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(3000))
        out[name] = {
            "n": n,
            "delta": round(statistics.mean(changes), 5),
            "ci95": [round(boot[75], 5), round(boot[2924], 5)],
        }
    return out


def usage(items):
    ms = [x["elapsed_ms"] for x in items]
    total = sum(ms)
    # Includes prefill, adapter installation and termination. Excludes bundle load.
    return {
        "questions": len(ms),
        "elapsed_ms": round(total, 3),
        "median_ms": round(statistics.median(ms), 3),
        "p95_ms": round(sorted(ms)[math.ceil(0.95 * len(ms)) - 1], 3),
        "generated_tokens": sum(x["generated_tokens"] for x in items),
        "tokens_per_second_including_prefill": round(
            1000 * sum(x["generated_tokens"] for x in items) / total, 2
        ),
        "max_kv_bytes": max(x["kv_bytes"] for x in items),
    }


def budget(x):
    if x["kind"] in {"news", "review", "classification_pair"}:
        return 12
    if "calendar" in x["tags"]:
        return 64
    return 24 if x["kind"] in ("squad", "novel") or is_mixed(x["kind"]) else 16


def modes(example, ablate):
    yield "auto", "auto"
    if not ablate or not example["tags"]:
        return
    yield "base", "base"
    tags = example["tags"]
    yield "oracle", ",".join(tags)
    if len(tags) == 1:
        yield "wrong", TASKS[(TASKS.index(tags[0]) + 1) % len(TASKS)] if tags[0] in TASKS else TASKS[0]
    else:
        yield "one", tags[0]


def requests_for(examples, group, ablate):
    wanted = []
    for i, x in enumerate(examples):
        if group and domain(x) not in group:
            continue
        for mode, use in modes(x, ablate):
            wanted.append(
                (
                    mode,
                    i,
                    {
                        "question": x["question"],
                        "context": x["context"],
                        "use": use,
                        "max_tokens": budget(x),
                    },
                )
            )
    if not wanted:
        raise ValueError("no matching cases")
    return wanted


def save_results(args, examples, wanted, outputs):
    if len(wanted) != len(outputs):
        raise ValueError("missing query result")
    selected = defaultdict(dict)
    for (mode, i, _), r in zip(wanted, outputs):
        selected[mode][i] = r
    report = {
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "base_sha256": hashlib.sha256((args.bundle / "base.mll").read_bytes()).hexdigest(),
        "needle_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.bundle.glob("*.needle"))
        },
        "scores": {k: summary(examples, v) for k, v in selected.items()},
        "timing": usage(list(selected["auto"].values())),
    }
    if "base" in selected:
        report["paired_vs_base"] = paired_delta(examples, selected["base"], selected["auto"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({**report, "outputs": selected}, ensure_ascii=False, indent=2, allow_nan=False)
    )
    print(json.dumps(report["scores"], indent=2))
    print(report["timing"])


def evaluate(args):
    examples = rows(args.cases)
    wanted = requests_for(examples, args.group, args.ablate)
    outputs = query(args.cli, args.bundle, [x[2] for x in wanted])
    save_results(args, examples, wanted, outputs)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--cases", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--group", nargs="+")
    ap.add_argument("--ablate", action="store_true")
    evaluate(ap.parse_args())

"""Check independent token probes on paired instructions with and without context."""

from collections import Counter
import json
from pathlib import Path

from tokenizers import Tokenizer

from gates import encode, predict
from qa_common import read_cases, source_id


def measure(bank, base, folder, extra=None):
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    expected = source_id(base)
    gates = {}
    for root in bank:
        for path in sorted(root.glob("*/needle_spec.json")):
            spec = json.loads(path.read_text())
            if spec["base_model"] != expected or spec["id"] in gates:
                raise ValueError("wrong base or duplicate needle")
            gates[spec["id"]] = spec["token_gate"]
    if len(gates) != 6:
        raise ValueError("expected the full bank")
    groups = dict(extra or {})
    negatives = json.loads(Path("plain_questions.json").read_text())["negative"]
    groups["near_topic"] = [{"question": q, "tags": []} for q in negatives]
    seen = set()
    for split in ["plain", "classify", "closed", "paraphrase", "calendar_test"]:
        take = []
        for item in read_cases(split):
            q = item["question"]
            if q not in seen:
                seen.add(q)
                take.append(item)
        groups[split] = take
    stats = {}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "gate-probes.jsonl").open("w") as out:
        for group, examples in groups.items():
            counts = Counter()
            for ex, ids in zip(examples, encode(tok, examples), strict=True):
                scores0 = None
                for present in (False, True):
                    scores, active = predict(gates, ids, present)
                    if scores0 is not None and scores != scores0:
                        raise ValueError("passage presence altered raw scores")
                    scores0 = scores
                    targets = (
                        ex["tags"]
                        if present or (not group.startswith("new_") and group not in ("plain", "classify"))
                        else []
                    )
                    tag = "passage" if present else "empty"
                    counts[tag + "_correct"] += int(sorted(active) == sorted(targets))
                    counts[tag + "_document_triggers"] += int(bool(set(active) & {"news", "review"}))
                    print(
                        json.dumps(
                            {
                                "question": ex["question"],
                                "scores": scores,
                                "active": active,
                                "has_context": present,
                            }
                        ),
                        file=out,
                    )
            stats[group] = {"n": len(examples), **counts}
    (folder / "scores.json").write_text(json.dumps(stats, indent=2))
    print(folder, stats)


if __name__ == "__main__":
    for label, prefix in [("original", "small"), ("updated", "plain")]:
        roots = [
            Path("updated/adapters"),
            Path(prefix + "_news/adapters"),
            Path(prefix + "_review/adapters"),
        ]
        measure(roots, Path("small_general"), Path("document_gates") / label)

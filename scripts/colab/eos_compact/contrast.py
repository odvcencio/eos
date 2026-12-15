"""Held-out reading pairs with the same question and different evidence."""

import hashlib
import json
from pathlib import Path
import random

from evaluate_lm import score

FIRST = "Aden Bronwyn Cato Dinah Emrys Farah Greer Henrick Isley Jesse Katya Lorcan".split()
LAST = "Vane Quill Ashdown Merrow Fenner Lockhart Bracken Holloway Tarn Voss Marlowe Iversen".split()
OBJECTS = "brass compass|carved flute|leather ledger|silver thimble|oak staff|painted kite|iron key|glass vial|woollen scarf|stone mortar|copper whistle|paper lantern".split(
    "|"
)
PLACES = "Brackmere Torth Selwick Dunmore Creel Vayne Hartfell Palden".split()
NUMBERS = "three seven five six ten eleven fifteen two nine eight".split()
SCENARIOS = [
    (OBJECTS, "The museum loaned the {v} to {k}.", "What did {k} borrow from the museum?"),
    (PLACES, "{k} boarded the train at {v}.", "At what station did {k} get on the train?"),
    (NUMBERS, "According to the register, {k} planted {v} trees.", "How many trees did {k} plant?"),
]


def pairs(seed=714926):
    from tasks import row

    rng = random.Random(seed)
    people = [x + " " + y for x in FIRST for y in LAST]
    targets = rng.sample(people, 120)
    for i, subject in enumerate(targets):
        choices, statement, ask = SCENARIOS[i % len(SCENARIOS)]
        rest = rng.sample([x for x in people if x != subject], 4)
        names = [subject, *rest[:3]]
        values = rng.sample(choices, 4)
        question = ask.format(k=subject)

        def example(kind, answer):
            records = [statement.format(k=k, v=v) for k, v in zip(names, values)]
            rng.shuffle(records)
            return row(kind, question, answer, " ".join(records))

        yield example("original", values[0])
        if i % 2:
            # Keep the old answer as a distractor. Remove the subject only.
            names[0] = rest[3]
            yield example("withheld", "unknown")
        else:
            j = rng.randrange(1, len(values))
            values[0], values[j] = values[j], values[0]
            yield example("swapped", values[0])


def paired_stats(items, outputs):
    if len(items) != 240 or len(outputs) != len(items):
        raise ValueError("expected 120 complete pairs")
    scores = []
    for i in range(0, len(items), 2):
        a, b = items[i : i + 2]
        assert a["question"] == b["question"] and a["answer"] != b["answer"]
        both = all(score(items[j], outputs[str(j)]["answer"])["exact"] for j in (i, i + 1))
        scores.append((b["kind"], both))
    return {kind: sum(ok for k, ok in scores if k == kind) for kind in ("swapped", "withheld")}


if __name__ == "__main__":
    import sys

    file = Path("examples/contrast.jsonl")
    if len(sys.argv) == 1:
        from tasks import save_examples

        save_examples("contrast", list(pairs()))
    else:
        from check_gates import rows

        items = rows(file)
        for path in sys.argv[1:]:
            report = json.loads(Path(path).read_text())
            assert hashlib.sha256(file.read_bytes()).hexdigest() == report["cases_sha256"]
            print(path, paired_stats(items, report["outputs"]["auto"]))

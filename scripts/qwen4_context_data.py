"""Make paired, first-hop-only teacher prompts from the frozen training archive."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from qwen4_intent_data import CHANNELS, FIT_PAIRS
from qwen4_scope_data import (EXTRA_TRAIN_CONTRAST_TEMPLATES, TRAIN_CONTRAST_TEMPLATES,
                              VALIDATION_CONTRAST_TEMPLATES, contrast_families)
from qwen4_semantic_data import frozen
from train_qwen4_intent import checked_pairs, words


def template_pools(templates):
    pools = {"desired": [], "excluded": []}
    for template in templates:
        if template.count("{D}") != 1 or template.count("{E}") != 1:
            raise ValueError("contrast template needs one desired and one excluded slot")
        key = "desired" if template.index("{D}") < template.index("{E}") else "excluded"
        pools[key].append(template)
    if not all(pools.values()):
        raise ValueError("missing contrast order")
    return pools


def build_teacher(manifest, training, validation, seed=20240521):
    meta, frozen_data = frozen(manifest)
    if meta.get("task") != "intent-v1" or meta["split"] != "train":
        raise ValueError("only the intent training archive may be traced")
    original = frozen_data["examples"]
    fit = checked_pairs(training, original)
    extra = [{"question": "Follow the chain for " + d} for pair in fit for d in pair]
    dev = checked_pairs(validation, original + extra)
    train_templates = (TRAIN_CONTRAST_TEMPLATES + EXTRA_TRAIN_CONTRAST_TEMPLATES
                       + [t for family in contrast_families() for t in family])
    frozen_pairs = [original[i:i+2] for i in range(0, len(original), 2)]
    rng = random.Random(seed)
    examples = []
    projects = set()
    for family, pairs, phrases, templates in (
        ("fit", frozen_pairs[:FIT_PAIRS], fit, train_templates),
        ("validation", frozen_pairs[FIT_PAIRS:], dev, VALIDATION_CONTRAST_TEMPLATES),
    ):
        pools = template_pools(templates)
        for choices in pools.values():
            rng.shuffle(choices)
        # Each project gets five direct questions and five contrasts in
        # each direction. Within a pair only the desired descriptor changes.
        count = 10 * len(pairs)
        if len(phrases) < count:
            raise ValueError("insufficient disjoint paired descriptors")
        descriptors = iter(rng.sample(phrases, count))
        counters = dict.fromkeys(pools, 0)
        for i, pair in enumerate(pairs):
            project = pair[0]["project"]
            if (project in projects or pair[1]["project"] != project
                    or {ex["channel"] for ex in pair} != set(CHANNELS)
                    or pair[0]["answer"] == pair[1]["answer"]):
                raise ValueError("invalid project pair")
            projects.add(project)
            for j in range(10):
                labels = next(descriptors)
                if j < 5:
                    kind, template = "single", "Follow the chain for {D}"
                else:
                    kind = "desired" if (i+j) % 2 == 0 else "excluded"
                    pool = pools[kind]
                    template = pool[counters[kind] % len(pool)]
                    counters[kind] += 1
                for ex in rng.sample(pair, 2):
                    choice = CHANNELS.index(ex["channel"])
                    request = template.format(D=labels[choice], E=labels[1-choice])
                    if not words(request) or any(ch in request for ch in ".!?\r\n"):
                        raise ValueError("descriptors must be single clauses")
                    question = ex["question"].rsplit(". ", 1)[0] + ". " + request + "."
                    examples.append(dict(ex, question=question, seed=f"context-v1-{len(examples)}",
                                         family=family, kind=kind, pair_id=f"{family}-{i}-{j}"))
    return dict(frozen_data, examples=examples, first_field_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "training", "validation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = build_teacher(args.manifest, args.training, args.validation)
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    with args.output.open("xb") as out:
        out.write(raw)
    print(len(data["examples"]), hashlib.sha256(raw).hexdigest())

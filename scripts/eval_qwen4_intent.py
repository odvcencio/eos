"""Compare two EOS semantic eval directories on byte-matched paired requests."""
import argparse
from collections import Counter
import json
import math
import random
from pathlib import Path
import statistics

from eval_qwen4_semantic import rescore, score
from qwen4_intent_data import CHANNELS
from qwen4_semantic_data import FIELDS, frozen


def check_examples(examples):
    if not examples or len(examples) % 2 or len({ex["seed"] for ex in examples}) != len(examples):
        raise ValueError("nonempty, unique paired examples required")
    projects = set()
    for a, b in zip(examples[::2], examples[1::2], strict=True):
        if (a["project"] != b["project"] or a["project"] in projects
                or {a["channel"], b["channel"]} != set(CHANNELS)
                or a["answer"] == b["answer"] or a["question"] == b["question"]):
            raise ValueError("invalid counterfactual pair")
        projects.add(a["project"])


def evaluate_run(folder, meta, data):
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
    recorded = json.loads((folder / "summary.json").read_text())
    summary, outcomes = rescore(data, rows)
    if recorded["archive_sha256"] != meta["archive_sha256"] or any(recorded[k] != v for k, v in summary.items()):
        raise ValueError(f"{folder} summary failed independent rescore")
    if summary["errors"]:
        raise ValueError(f"transport failure in {folder}")
    prefill = 0
    for i, row in enumerate(rows):
        cached, tokens = row["cached"], row["usage"]["prompt_tokens"]
        if cached < (480000 if i else 0) or cached > tokens or (i == 0 and cached):
            raise ValueError(f"invalid prefix reuse at request {i}")
        if not math.isfinite(row["elapsed_s"]) or row["elapsed_s"] <= 0:
            raise ValueError("invalid duration")
        prefill += tokens - cached
    if recorded["prefill"] != prefill:
        raise ValueError("resident counter mismatch")
    cases = data["examples"]
    matched = [score(row.get("content"), case) for row, case in zip(rows, cases, strict=True)]
    first = [r[0] for r in matched]
    same = sum(rows[i]["content"] == rows[i+1]["content"] for i in range(0, len(rows), 2))
    pairs = Counter(int(a)+int(b) for a, b in zip(outcomes[::2], outcomes[1::2], strict=True))
    # Ten question pairs repeated across a hundred projects are still ten
    # phrasings. Keep them identifiable, independent of the project count.
    qualifiers = {}
    for case, ok in zip(cases, outcomes, strict=True):
        key = case["question"].rsplit(". ", 1)[-1]
        qualifiers.setdefault(key, []).append(ok)
    summary.pop("ci95")  # Outcomes within a counterfactual pair are correlated.
    summary.update(prefill=prefill, pairs=len(cases)//2, both=pairs[2], one=pairs[1], neither=pairs[0],
                   identical_pair_replies=same, correct_route=sum(first),
                   exact_given_correct_route=sum(outcomes)/sum(first) if any(first) else None,
                   distinct_qualifiers=len(qualifiers),
                   qualifier_scores={k: [sum(v), len(v)] for k, v in sorted(qualifiers.items())},
                   by_channel={c: sum(ok and ex["channel"] == c for ok, ex in zip(outcomes, cases, strict=True))
                               for c in CHANNELS},
                   warm_single_s=rows[1]["elapsed_s"],
                   prompt_range=[min(r["usage"]["prompt_tokens"] for r in rows),
                                 max(r["usage"]["prompt_tokens"] for r in rows)])
    summary["warm_prefill_tokens"] = sum(r["usage"]["prompt_tokens"] - r["cached"] for r in rows[1:])
    if len(rows)>2:
        summary["dual_client_median_s"] = statistics.median(r["elapsed_s"] for r in rows[2:])
    return summary, outcomes, rows


def _percentile(sorted_values, q) -> float:
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def _bootstrap_ci(cluster_deltas, *, per_cluster, n_boot=10000, seed=41):
    """Percentile CI for delta proportion; count-scale CI is proportion * total N."""
    n = len(cluster_deltas)
    total_denominator = n * per_cluster
    point = sum(cluster_deltas) / total_denominator
    if n == 1:
        return point, point
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sampled = sum(cluster_deltas[rng.randrange(n)] for _ in range(n))
        boots.append(sampled / total_denominator)
    boots.sort()
    return _percentile(boots, 0.025), _percentile(boots, 0.975)



def cluster_intervals(before, after):
    """Resample whole opposed project pairs so correlated rows stay together."""
    if not before or len(before) % 2 or len(before) != len(after):
        raise ValueError("incomplete paired outcomes")
    rows, pairs = [], []
    for i in range(0, len(before), 2):
        a, b = before[i:i+2], after[i:i+2]
        rows.append(sum(b) - sum(a))
        pairs.append(int(all(b)) - int(all(a)))
    return dict(exact_delta=_bootstrap_ci(rows, per_cluster=2),
                both_delta=_bootstrap_ci(pairs, per_cluster=1))


def compare(manifest, baseline, tuned, *, allow_cache_change=False):
    meta, data = frozen(manifest)
    if meta.get("task") != "intent-v1" or meta["split"] == "train":
        raise ValueError("expected a frozen paired development or holdout manifest")
    check_examples(data["examples"])
    old, a, before = evaluate_run(baseline, meta, data)
    new, b, after = evaluate_run(tuned, meta, data)
    matched = list(zip(before, after, strict=True))
    for u, v in matched:
        if (u["request_sha256"] != v["request_sha256"] or u["prompt_sha256"] != v["prompt_sha256"]
                or u["usage"]["prompt_tokens"] != v["usage"]["prompt_tokens"]):
            raise ValueError("different request, prompt or token count")
        if not allow_cache_change and u["cached"] != v["cached"]:
            raise ValueError("different cache boundary")
    return dict(archive_sha256=meta["archive_sha256"], split=meta["split"], fields=list(FIELDS),
                baseline=old, tuned=new, cache_boundary_changed=any(u["cached"] != v["cached"] for u,v in matched),
                project_bootstrap_ci95=cluster_intervals(a, b),
                gained=sum(y and not x for x, y in zip(a, b, strict=True)),
                lost=sum(x and not y for x, y in zip(a, b, strict=True)),
                identical_outputs=sum(u["content"] == v["content"] for u, v in matched),
                warm_median_ratio=new["warm_median"]/old["warm_median"],
                paired_median_ratio=statistics.median(v["elapsed_s"]/u["elapsed_s"] for u, v in matched[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "baseline", "tuned"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--allow-cache-change", action="store_true",
                        help="compare cache policies while verifying each run and its own counters")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))

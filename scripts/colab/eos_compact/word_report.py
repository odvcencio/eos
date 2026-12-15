"""Recompute paired comparisons from the per-query public benchmark reports."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

REFS = ("potion8", "staticmrl", "minilm", "bge", "qwen")
ALIASES = {"fixed": "order", "learned": "full", "half": "context"}
BASES = ("focus", "full", "tuned", "sense", "refined")


def read(p):
    return json.loads(p.read_bytes())


def report(root, name):
    paths = list((root / "colab").glob("word-*/" + name + ".json"))
    if len(paths) != 1:
        raise ValueError(f"need exactly one report for {name}, found {paths}")
    return read(paths[0])


def binary_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if (
        a.ndim != 1
        or len(a) < 2
        or a.shape != b.shape
        or not np.isin([a, b], [0, 1]).all()
    ):
        raise ValueError("expected paired binary outcomes")
    d = a.astype(float) - b.astype(float)
    delta = float(d.mean())
    radius = 1.959964 * d.std(ddof=1) / math.sqrt(len(d))
    return dict(
        delta=delta,
        ci95=[delta - radius, delta + radius],
        gained=int((d > 0).sum()),
        lost=int((d < 0).sum()),
    )


def balanced(scores, reference="original", replicates=10_000, seed=1042):
    """Resample paired query indices within each task using common draws."""
    names = list(scores)
    tasks = sorted(scores[reference])
    if (
        not tasks
        or any(set(row) != set(tasks) for row in scores.values())
        or replicates < 1
    ):
        raise ValueError("mismatched tasks")
    totals = np.zeros((replicates, len(names)))
    raw = {}
    wins = {}
    for task, rng in zip(
        tasks, np.random.SeedSequence(seed).spawn(len(tasks)), strict=True
    ):
        gen = np.random.default_rng(rng)
        ids = sorted(scores[reference][task])
        n = len(ids)
        if n == 0 or any(set(row[task]) != set(ids) for row in scores.values()):
            raise ValueError("mismatched queries on " + task)
        x = np.asarray(
            [[scores[name][task][i] for name in names] for i in ids], dtype=float
        )
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1.000001:
            raise ValueError("invalid scores on " + task)
        raw[task] = dict(zip(names, x.mean(0).tolist(), strict=True))
        wins[task] = n
        # Count repeated draws before multiplying by the model scores.
        # The bootstrap index matrix stays below one million entries.
        chunk = max(1, 1_000_000 // n)
        for start in range(0, replicates, chunk):
            size = min(chunk, replicates - start)
            idx = gen.integers(0, n, size=(size, n))
            idx += np.arange(size)[:, None] * n
            weights = np.bincount(idx.ravel(), minlength=size * n).reshape(size, n)
            totals[start : start + size] += (weights @ x) / n
    totals /= len(tasks)
    means = {k: float(np.mean([row[k] for row in raw.values()])) for k in names}
    comparisons = {}
    for a in names:
        for b in names:
            if a == b or not (b == reference or (a in BASES and b in (*REFS, *BASES))):
                continue
            di = totals[:, names.index(a)] - totals[:, names.index(b)]
            comparisons[a + "-" + b] = dict(
                delta=means[a] - means[b],
                ci95=np.quantile(di, [0.025, 0.975]).tolist(),
                wins=sum(row[a] > row[b] for row in raw.values()),
            )
    return dict(
        macro=means,
        by_task=raw,
        counts=wins,
        n=sum(wins.values()),
        comparisons=comparisons,
        replicates=replicates,
        seed=seed,
    )


def inspect_rows(tasks):
    per = {}
    for k, record in tasks.items():
        per[k] = record["per_query"]
        if record["queries"] != len(per[k]) or not math.isclose(
            float(np.mean(list(per[k].values()))), record["ndcg@10"], abs_tol=1e-6
        ):
            raise ValueError("inconsistent query count or mean on " + k)
    return per


def panel(root, name):
    prefix = "omni" if name in ("nano", "full") else "focus"
    key = "scores" if name == "beir" else "search"
    data = report(root, prefix + "-" + name)
    records = {ALIASES.get(k, k): v for k, v in data[key].items()}
    mask = {k: set(r["exclude_from_clean"]) for k, r in data.get("overlap", {}).items()}
    if name == "beir":
        mask = {t: set() for t in records["focus"]}
        for k, r in read(root / "colab/secondary/held_out/overlap.json").items():
            mask[k] = set(r["exclude_from_clean"])
    refs = REFS[:3] if name in ("domains", "full") else REFS
    for ref in refs:
        if name == "beir":
            first = read(root / ("verified/ref-" + ref + ".json"))["scores"]
            other = read(root / ("colab/secondary/held_out/ref-" + ref + ".json"))[
                "scores"
            ]
            records[ref] = {**first, **other}
        else:
            comparison = report(root, ref + "-" + name)
            if comparison["overlap"] != data["overlap"]:
                raise ValueError("mismatched reference exclusions")
            records[ref] = comparison[key][ref]
    additional = report(root, "release-" + name)
    if name != "beir" and additional["overlap"] != data["overlap"]:
        raise ValueError("mismatched candidate exclusions")
    for k, v in additional[key].items():
        if k == "original":
            for t, r in v.items():
                if abs(r["ndcg@10"] - records["focus"][t]["ndcg@10"]) > 1e-5:
                    raise ValueError("control drift on " + t)
        else:
            records[k] = v
    if name != "full":
        trials = report(root, "trial-" + name)
        for k, v in trials[key].items():
            if k != "original":
                records["trial_" + k] = v
    groups = {k: inspect_rows(v) for k, v in records.items()}
    clean = {}
    for model, tasks in groups.items():
        clean[model] = {}
        for task, values in tasks.items():
            if not mask[task].issubset(values):
                raise ValueError("unrecognized exclusions")
            clean[model][task] = {
                k: v for k, v in values.items() if k not in mask[task]
            }
            r = records[model][task]
            if "clean_n" in r and (
                len(clean[model][task]) != r["clean_n"]
                or abs(r["clean"] - np.mean(list(clean[model][task].values()))) > 1e-6
            ):
                raise ValueError("incorrect overlap exclusions")
    return groups, clean


def search(root, name, replicates):
    groups, clean = panel(root, name)
    result = {}
    for tag, values in (("all", groups), ("filtered", clean)):
        if name in ("transfer", "full"):
            result[tag] = {
                task: balanced(
                    {k: {task: v[task]} for k, v in values.items()},
                    replicates=replicates,
                )
                for task in values["original"]
            }
        else:
            result[tag] = balanced(values, replicates=replicates)
    return result


def entries(root, group):
    prefix = "omni" if group == "wide" else "focus"
    refs = REFS[:3] if group == "domains" else REFS
    for tag in (prefix, "release", "trial", *refs):
        r = report(root, tag + "-" + group)
        models = r["models"] if group in ("wide", "domains") else r["configs"]
        for key in models:
            if tag in ("release", "trial") and key == "original":
                continue
            name = "trial_" + key if tag == "trial" else ALIASES.get(key, key)
            yield name, key, r


def semantic(root):
    from word_transfer import paired_auc

    sets = {}
    data = report(root, "focus-transfer")
    paws = data["paws"]
    baseline = paws["scores"]["original"]["cosine"]
    neg = data["negation"]["scores"]["original"]["correct"]
    for name, key, r in entries(root, "transfer"):
        if paws["labels"] != r["paws"]["labels"] or r["negation"]["pairs"] != len(neg):
            raise ValueError("unpaired language tests")
        contrast = r["contrast"][key]
        auc = r["paws"]["scores"][key]
        hits = r["negation"]["scores"][key]
        diff = paired_auc(paws["labels"], auc["cosine"], baseline)
        if abs(diff["delta"] - auc["auc"] + paws["scores"]["original"]["auc"]) > 1e-6:
            raise ValueError("incorrect AUC")
        sets[name] = dict(
            similarity=r["similarity"][key],
            paws=dict(auc=auc["auc"], clean=auc["clean"], paired=diff),
            nevir=dict(
                both=hits["both"],
                single=hits["single"],
                ties=hits["ties"],
                clean=hits["clean"],
                paired=binary_delta(hits["correct"], neg),
            ),
            probes={
                k: {a: b for a, b in v.items() if a != "margins"}
                for k, v in contrast.items()
            },
        )
    for name, key, r in entries(root, "domains"):
        sets[name]["cannot"] = r["cannot"]["scores"][key]
    for name, key, r in entries(root, "wide"):
        for kind, omit in (("semantic", "cosine"), ("classify", "votes")):
            sets[name][kind] = {
                ds: {a: v for a, v in task["scores"][key].items() if a != omit}
                for ds, task in r[kind].items()
            }
        for group, metric in (
            ("semantic", "spearman"),
            ("classify", "balanced"),
            ("classify", "accuracy"),
        ):
            scores = [v[metric] for v in sets[name][group].values()]
            if not np.isfinite(scores).all():
                raise ValueError("invalid task metric")
            sets[name][metric + "_mean"] = float(np.mean(scores))
    wide = report(root, "omni-wide")
    return dict(
        results=sets,
        n_paws=paws["n"],
        n_nevir=len(neg),
        n_cannot=report(root, "focus-domains")["cannot"]["n"],
        tasks={
            k: {
                field: v
                for field, v in task.items()
                if field not in ("scores", "gold", "clean_mask")
            }
            for group in ("semantic", "classify")
            for k, task in wide[group].items()
        },
    )


def deployment(root, replicates):
    raw = read(root / "code-release.json")
    data = {}
    for name, variants in raw.items():
        rows = {}
        for filename, record in variants.items():
            if "per_query" not in record:
                continue
            k = (
                filename.removeprefix("omni-563k-").removesuffix(".omni")
                if filename.endswith(".omni")
                else "original"
            )
            if (
                record["sha256"]["qrels/test.tsv"]
                != variants["deployed-omni-q8"]["qrels_sha256"]
            ):
                raise ValueError("code benchmark changed")
            rows[k] = {name: record["per_query"]}
            if len(rows[k][name]) != record["n_queries"]:
                raise ValueError("missing code queries")
        data[name] = balanced(rows, replicates=replicates)
        data[name]["q8_recorded"] = variants["deployed-omni-q8"]["mean_ndcg_at_10"]
    return data


def compact_checks(root, search_reports, replicates):
    """Compare search-time compression and extra projection controls to Focus."""
    summary = {}
    for variant in ("size", "axes"):
        summary[variant] = {}
        for name in ("beir", "nano", "domains"):
            data = report(root, variant + "-" + name)
            records = data["scores" if name == "beir" else "search"]
            scores = {model: inspect_rows(v) for model, v in records.items()}
            result = balanced(scores, replicates=replicates)
            ref = search_reports[name]["all"]
            if ref["counts"] != result["counts"] or any(
                abs(row["original"] - ref["by_task"][task]["focus"]) > 1e-5
                for task, row in result["by_task"].items()
            ):
                raise ValueError("changed Focus control on " + name)
            summary[variant][name] = result
    summary["fit"] = report(root, "axes")
    return summary


def packed_index(root, replicates):
    index = read(root / "index-release.json")
    full = read(root / "code-release.json")
    if (
        index["native"] != index["arm"]
        or index["speed"]["bytes"] != 76 + 256 * index["speed"]["documents"]
    ):
        raise ValueError("inconsistent packed index")
    comparisons = {}
    for task, results in index.pop("tasks").items():
        comparisons[task] = {}
        for name, r in results.items():
            ref = full[task][name]
            if (
                ref["model_sha256"] != r["model"]
                or ref["sha256"] != r["data"]
                or r["index_bytes"] != 76 + 256 * ref["n_docs"]
            ):
                raise ValueError("mismatched index input")
            by_query = ref["per_query"]
            if by_query.keys() != r["float"]["per_query"].keys() or any(
                abs(v - r["float"]["per_query"][key]) > 1.0e-10
                for key, v in by_query.items()
            ):
                raise ValueError("unpacked control mismatch")
            paired = balanced(
                {"original": {task: by_query}, "packed": {task: r["q4"]["per_query"]}},
                replicates=replicates,
            )
            if abs(paired["macro"]["packed"] - r["q4"]["ndcg"]) > 1e-10:
                raise ValueError("mismatched packed scores")
            comparisons[task][name] = dict(
                full=paired["macro"]["original"],
                packed=paired["macro"]["packed"],
                **paired["comparisons"]["packed-original"],
            )
    return dict(**index, comparisons=comparisons)


def summarize(root, replicates=10_000):
    panels = {}
    for name in ("beir", "nano", "domains", "transfer", "full"):
        panels[name] = search(root, name, replicates)
        print("verified", name, flush=True)
    return dict(
        search=panels,
        additional=compact_checks(root, panels, replicates),
        index=packed_index(root, replicates),
        language=semantic(root),
        code=deployment(root, replicates),
        selection=report(root, "trial-selection"),
        calibration=report(root, "release"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--replicates", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = summarize(args.root, args.replicates)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

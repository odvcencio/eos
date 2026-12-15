"""Fit the native paired Qwen4 context head.

opener = hidden, prompt = prompt_hidden or the specified probe column.  Each view is L2-normalized per row.
Centering/scaling and the ridge fit use training rows only; validation rows
are used only for candidate selection.  There is deliberately no test input.

For later fusion, add ``multiplier * context_logit`` to the existing branch
logit before the outer ``gain * tanh``.  A selected multiplier is folded into
prompt, opener, and bias; multiplier zero is represented by the zero candidate.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from probe_qwen4_scope import IntentProjection
from qwen4_context_data import build_teacher
from qwen4_semantic_data import FIELDS
from train_qwen4_intent import HIDDEN, label
from train_qwen4_semantic import validate_row

VIEW_SCALES = (  # (prompt, opener)
    (1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
    (2.0, 1.0), (1.0, 2.0), (4.0, 1.0), (1.0, 4.0),
)
COMMON_WEIGHTS = (0.25, 1.0, 4.0, 16.0)
LAMBDA_RELS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def _unit(x, dtype, name):
    a = np.array(x, dtype=dtype, copy=True)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains a non-finite value")
    n = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n <= 1e-12):
        raise ValueError(f"{name} contains a zero or invalid row")
    return a / n


def _labels(y, n, name):
    y = np.array(y, copy=True)
    if y.shape != (n,) or not np.all((y == 1) | (y == -1)):
        raise ValueError(f"{name} must contain exactly n values of +/-1")
    y = y.astype(np.float64)
    # Adjacent labels must oppose, but y[even] may be either +1 or -1.
    if np.any(y[0::2] != -y[1::2]):
        raise ValueError(f"{name} must have opposed labels in adjacent pairs")
    return y


def _common_scale(x, cw):
    """Scale only the component shared by each adjacent pair."""
    if cw == 1.0:
        return x
    p = x.reshape(-1, 2, x.shape[1])
    return (p + (np.sqrt(cw) - 1.0) * p.mean(axis=1, keepdims=True)).reshape(x.shape)


def _metrics(scores, y):
    scores = np.asarray(scores, dtype=np.float64)
    margins = y * scores  # score > 0 predicts +1; works for either pair orientation
    pairs = margins.reshape(-1, 2)
    both = int(np.all(pairs > 0, axis=1).sum())
    correct = int((margins > 0).sum())
    scale = float(np.sqrt(np.mean(scores * scores)))
    nm = margins / scale if scale > 0 else margins
    metrics = {
        "both_pairs": both,
        "pairs": int(len(pairs)),
        "row_correct": correct,
        "rows": int(len(margins)),
        "pair_accuracy": both / len(pairs),
        "row_accuracy": correct / len(margins),
    }
    # Robust lexicographic selection: pair-both, rows, lower-tail margins.
    key = (
        metrics["pair_accuracy"],
        metrics["row_accuracy"],
        float(np.quantile(nm, 0.10)),
        float(nm.min()),
        float(nm.mean()),
    )
    return metrics, key


def context_logit(context, prompt_hidden, opener_hidden):
    """Mirror Go: float32 inputs/weights, float64 accumulation and bias."""
    wp = np.asarray(context["prompt"], dtype=np.float32).astype("d")
    wo = np.asarray(context["opener"], dtype=np.float32).astype("d")
    if wp.ndim != 1 or wp.shape != wo.shape:
        raise ValueError("context prompt/opener must be equal-length vectors")
    up = _unit(np.asarray(prompt_hidden, dtype="f"), np.float64, "prompt_hidden")
    uo = _unit(np.asarray(opener_hidden, dtype="f"), np.float64, "opener_hidden")
    if up.shape != uo.shape or up.shape[1] != wp.shape[0]:
        raise ValueError("hidden-state shape does not match context vectors")
    return up @ wp + uo @ wo + float(context["bias"])


def fit_context_head(
    hidden_train, prompt_hidden_train, y_train,
    hidden_val, prompt_hidden_val, y_val,
    *,
    view_scales=VIEW_SCALES,
    common_weights=COMMON_WEIGHTS,
    lambda_rels=LAMBDA_RELS,
    top_k=8,
):
    """Return shortlisted candidate dicts, followed by the zero candidate.

    Production rows have width 2048; accepting any common width keeps this
    function unit-testable without changing the folding equations.
    """
    scales = []
    for sp, so in view_scales:
        sp, so = float(sp), float(so)
        if not (np.isfinite(sp) and np.isfinite(so)) or sp < 0 or so < 0 or sp + so <= 0:
            raise ValueError("invalid view scale")
        scales.append((sp, so))

    cws = []
    for cw in common_weights:
        cw = float(cw)
        if not np.isfinite(cw) or not 0.0 <= cw <= 16.0:
            raise ValueError("common weight must lie in [0, 16]")
        cws.append(cw)

    rhos = []
    for rho in lambda_rels:
        rho = float(rho)
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("lambda_rel must be positive")
        rhos.append(rho)

    top_k = int(top_k)
    if top_k < 1 or not scales or not cws or not rhos:
        raise ValueError("empty or invalid candidate grid")

    # Scalar arithmetic mirrors EOS after float32 hidden-state capture.
    ptr = _unit(prompt_hidden_train, np.float64, "prompt_hidden_train")
    otr = _unit(hidden_train, np.float64, "hidden_train")
    pva = _unit(prompt_hidden_val, np.float64, "prompt_hidden_val")
    ova = _unit(hidden_val, np.float64, "hidden_val")
    n, dim = ptr.shape
    nv = pva.shape[0]
    if otr.shape != ptr.shape or pva.shape != ova.shape or pva.shape[1] != dim:
        raise ValueError("train/validation view shapes are inconsistent")
    if n % 2 or nv % 2:
        raise ValueError("paired data must contain an even number of rows")

    ytr = _labels(y_train, n, "y_train")
    yva = _labels(y_val, nv, "y_val")

    # Train-only centering and scalar RMS scaling for each normalized view.
    mu_p, mu_o = ptr.mean(0), otr.mean(0)
    cen_p, cen_o = ptr - mu_p, otr - mu_o
    rms_p = float(np.sqrt(np.mean(np.sum(cen_p * cen_p, axis=1))))
    rms_o = float(np.sqrt(np.mean(np.sum(cen_o * cen_o, axis=1))))
    if not (np.isfinite(rms_p) and np.isfinite(rms_o)) or rms_p <= 1e-12 or rms_o <= 1e-12:
        raise ValueError("degenerate training view")

    bp, bo = cen_p / rms_p, cen_o / rms_o
    bpv, bov = (pva - mu_p) / rms_p, (ova - mu_o) / rms_o

    records = []
    for cw in cws:
        tp, to = _common_scale(bp, cw), _common_scale(bo, cw)

        # Reused for every view scale and lambda at this common weight.
        gp, go = tp @ tp.T, to @ to.T
        kvp, kvo = bpv @ tp.T, bov @ to.T

        for sp, so in scales:
            gram = (sp * sp * gp if sp else 0.0) + (so * so * go if so else 0.0)
            gram = (gram + gram.T) * 0.5
            kval = (sp * sp * kvp if sp else 0.0) + (so * so * kvo if so else 0.0)

            # One symmetric eigendecomposition serves the whole lambda sweep:
            # alpha(lambda) = V diag(1/(eig+lambda)) V^T y.
            eig, vec = np.linalg.eigh(gram)
            eig = np.maximum(eig, 0.0)
            vty = vec.T @ ytr
            mean_diag = float(eig.sum() / n) or 1.0

            for rho in rhos:
                lam = rho * mean_diag
                alpha = vec @ (vty / (eig + lam))
                val_scores = kval @ alpha
                _, key = _metrics(val_scores, yva)
                records.append({
                    "meta": {
                        "prompt_scale": sp,
                        "opener_scale": so,
                        "common_weight": cw,
                        "lambda_rel": rho,
                        "lambda": float(lam),
                    },
                    "alpha": alpha,
                    # Final deterministic tie-break: prefer more regularization.
                    "key": key + (float(np.log10(rho)),),
                })

    records.sort(key=lambda r: r["key"], reverse=True)

    # Keep the best candidate per (views, common weight) for fusion diversity.
    seen, shortlist = set(), []
    for rec in records:
        combo = (
            rec["meta"]["prompt_scale"],
            rec["meta"]["opener_scale"],
            rec["meta"]["common_weight"],
        )
        if combo not in seen:
            seen.add(combo)
            shortlist.append(rec)
            if len(shortlist) == top_k:
                break

    out = []
    for rec in shortlist:
        sp = rec["meta"]["prompt_scale"]
        so = rec["meta"]["opener_scale"]
        cw = rec["meta"]["common_weight"]
        alpha = rec["alpha"]

        # Fold view scale, RMS scale, and train centering into raw vectors:
        # score = sum_v ((u_v-mu_v)/rms_v) . (s_v^2 T_v^T alpha)
        #       = sum_v u_v.w_v - sum_v mu_v.w_v.
        wp64 = (sp * sp * (_common_scale(bp, cw).T @ alpha)) / rms_p if sp else np.zeros(dim)
        wo64 = (so * so * (_common_scale(bo, cw).T @ alpha)) / rms_o if so else np.zeros(dim)
        b64 = -float(mu_p @ wp64 + mu_o @ wo64)

        wp32 = wp64.astype(np.float32)
        wo32 = wo64.astype(np.float32)
        bias = -float(mu_p @ wp32 + mu_o @ wo32)

        exp_tr = ptr @ wp64 + otr @ wo64 + b64
        exp_va = pva @ wp64 + ova @ wo64 + b64
        got_tr = ptr @ wp32 + otr @ wo32 + bias
        got_va = pva @ wp32 + ova @ wo32 + bias

        err = float(max(
            np.max(np.abs(got_tr - exp_tr)),
            np.max(np.abs(got_va - exp_va)),
        ))
        ref = float(max(1.0, np.max(np.abs(exp_tr)), np.max(np.abs(exp_va))))
        if err > 2e-3 + 1e-4 * ref:
            raise ArithmeticError(f"float32 logit reconstruction failed: err={err:g}")

        m_tr, _ = _metrics(got_tr, ytr)
        m_va, key_va = _metrics(got_va, yva)
        out.append({
            "context": {
                "prompt": [float(v) for v in wp32],
                "opener": [float(v) for v in wo32],
                "bias": bias,
            },
            "scores": {
                "train": got_tr.tolist(),
                "validation": got_va.tolist(),
            },
            "metrics": {"train": m_tr, "validation": m_va},
            "meta": rec["meta"],
            "f32_max_abs_err": err,
            "_key": key_va,
        })

    out.sort(key=lambda c: c["_key"], reverse=True)
    for cand in out:
        del cand["_key"]

    zero_tr, _ = _metrics(np.zeros(n), ytr)
    zero_va, _ = _metrics(np.zeros(nv), yva)
    out.append({
        "context": {"prompt": [0.0] * dim, "opener": [0.0] * dim, "bias": 0.0},
        "scores": {"train": [0.0] * n, "validation": [0.0] * nv},
        "metrics": {"train": zero_tr, "validation": zero_va},
        "meta": {
            "prompt_scale": 0.0, "opener_scale": 0.0,
            "common_weight": 0.0, "lambda_rel": 0.0, "lambda": 0.0,
            "zero_fallback": True,
        },
        "f32_max_abs_err": 0.0,
    })
    return out


MAX_PROBE_BYTES = 512
MAX_PROBES = 3


def _validate_probe(text):
    if type(text) is not str or not text:
        raise ValueError("invalid probe")
    if len(text.encode("ascii")) > MAX_PROBE_BYTES:
        raise ValueError("probe exceeds 512 bytes")
    if text != text.strip() or any(not (0x20 <= ord(c) <= 0x7e) for c in text):
        raise ValueError("probe is not visible ASCII without leading/trailing whitespace")
    if any(c in text for c in "<>|"):
        raise ValueError("probe contains special-token markup")


def _bound_probe_row(row, probe, expected):
    """Bind one row to the fixed probe list; select strictly by string."""
    probes, vecs = row.get("probes"), row.get("probe_hidden")
    if (not isinstance(probes, list) or not 1 <= len(probes) <= MAX_PROBES
            or any(type(p) is not str for p in probes)
            or len(set(probes)) != len(probes)):
        raise ValueError("invalid probe list")
    for p in probes:
        _validate_probe(p)
    if expected is not None and probes != expected:
        raise ValueError("inconsistent probe list")
    if probe not in probes:
        raise ValueError("requested probe not bound in trace row")
    if not isinstance(vecs, list) or len(vecs) != len(probes):
        raise ValueError("invalid probe_hidden")
    arr = np.empty((len(probes), HIDDEN), dtype="f")
    for j, v in enumerate(vecs):
        if (not isinstance(v, list) or len(v) != HIDDEN
                or not all(type(x) in (int, float) and math.isfinite(x) for x in v)):
            raise ValueError("invalid probe state")
        arr[j] = v
        if not np.isfinite(arr[j]).all() or not np.any(arr[j] != 0):
            raise ValueError("nonfinite or zero probe state")
    return probes, probes.index(probe), arr  # index by matching string; no mixing


def _export_probe(context, probe):
    """Export probe iff a nonzero-scale context was selected."""
    if context is None or probe is None:
        return context
    out = dict(context)
    out["probe"] = probe
    return out


def load_trace(examples, trace, revision, probe=None):
    if probe is not None:
        _validate_probe(probe)
    expected_probes = None
    """Align against regenerated answers. Only the two state vectors enter X."""
    if not examples or not revision:
        raise ValueError("empty first-field training data or revision")
    hidden = np.empty((len(examples), HIDDEN), dtype="f")
    prompt = np.empty_like(hidden)
    targets = np.empty(len(examples), dtype="d")
    position = None
    with trace.open() as f:
        for i, (ex, line) in enumerate(zip(examples, f, strict=True)):
            row = json.loads(line)
            if (row["revision"] != revision or ex["seed"] != row["seed"]
                    or row["source"] != ex["sources"][0]
                    or row["value"] != json.loads(ex["answer"])[FIELDS[0]]):
                raise ValueError(f"unverified first-field label at row {i}")
            if position is None:
                position = row["position"]
            if type(position) is not int or position <= 0 or row["position"] != position:
                raise ValueError("inconsistent first-field opener")
            validate_row(row)
            ph = row.get("prompt_hidden")
            if (not isinstance(ph, list) or len(ph) != HIDDEN
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in ph)):
                raise ValueError("invalid prompt state")
            if probe is not None:
                expected_probes, idx, pvec = _bound_probe_row(row, probe, expected_probes)
                ph = pvec[idx]
            hidden[i], prompt[i], targets[i] = row["hidden"], ph, label(ex, row)
            if i % 2 and (ex["pair_id"] != examples[i - 1]["pair_id"]
                          or ex["family"] != examples[i - 1]["family"]
                          or ex["kind"] != examples[i - 1]["kind"] or targets[i] == targets[i-1]):
                raise ValueError("inconsistent first-field pair")
    if not np.isfinite(hidden).all() or not np.isfinite(prompt).all():
        raise ValueError("nonfinite float32 state")
    return hidden, prompt, targets


def train(manifest, training, validation, adapter, model_dir, trace, output, probe=None):
    head = json.loads(adapter.read_bytes())
    if head.get("version") != 2 or head.get("hidden") != HIDDEN:
        raise ValueError("expected a Qwen4 semantic projection")
    lexical = IntentProjection(head, model_dir)
    examples = build_teacher(manifest, training, validation)["examples"]
    first_dev = next(i for i, ex in enumerate(examples) if ex["family"] == "validation")
    hidden, prompt, y = load_trace(examples, trace, head["revision"], probe=probe)
    fit, dev = slice(None, first_dev), slice(first_dev, None)
    candidates = fit_context_head(hidden[fit], prompt[fit], y[fit], hidden[dev], prompt[dev], y[dev])
    base = np.array([lexical.logit(ex["question"])[0] for ex in examples[dev]])
    context, report = select_fusion(examples[dev], base, y[dev], prompt[dev], hidden[dev], candidates)
    report.update(revision=head["revision"], training_rows=first_dev,
                  validation_rows=len(base), native_best=candidates[0]["metrics"],
                  native_params=candidates[0]["meta"])
    report["sources"] = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in (
        ("manifest", manifest), ("training", training), ("validation", validation),
        ("adapter", adapter), ("trace", trace))}
    if probe is not None:
        report["probe"] = probe
    if context is not None:
        head["intent"]["context"] = _export_probe(context, probe)
    output.mkdir()
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "native.json").write_text(json.dumps(candidates[0]["context"], allow_nan=False) + "\n")
    data = (json.dumps(head, allow_nan=False) + "\n").encode() if context else adapter.read_bytes()
    (output / "adapter.json").write_bytes(data)
    print("native", report["native_best"]["validation"])
    print("selected", report["selected"])


def fusion_metrics(scores, y, kinds, projects):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if scores.shape != y.shape or len(y) % 2 or not np.all(np.isin(y, (-1.0, 1.0))):
        raise ValueError("need even pairs and y in {-1,+1}")
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite fused logit")
    correct = scores * y > 0                 # ties (incl. zero fallback) are wrong
    both = correct.reshape(-1, 2).all(axis=1)  # opposing-pair both-correct

    def by(labels):
        if labels is None:
            return {}
        labels = np.asarray(labels).reshape(-1)
        pairs = labels.reshape(-1, 2)
        if len(labels) != len(y) or np.any(pairs[:, 0] != pairs[:, 1]):
            raise ValueError("kind/project must be constant within each pair")
        out, plab = {}, labels[0::2]
        for k in sorted(set(plab.tolist()), key=str):
            pm, rm = plab == k, labels == k
            out[str(k)] = {"individual": int(correct[rm].sum()), "n": int(rm.sum()),
                           "both": int(both[pm].sum()), "pairs": int(pm.sum())}
        return out

    per_kind, per_project = by(kinds), by(projects)
    pr = [v["both"] / v["pairs"] for v in per_project.values()] or [both.mean()]
    ir = [v["individual"] / v["n"] for v in per_project.values()] or [correct.mean()]
    kind_rate = min((v["both"] / v["pairs"] for v in per_kind.values()), default=both.mean())
    metrics = {"individual": int(correct.sum()), "n": int(len(y)),
               "individual_rate": float(correct.mean()),
               "both_pairs": int(both.sum()), "pairs": int(len(both)),
               "pair_rate": float(both.mean()),
               "per_kind": per_kind, "per_project": per_project}
    # Project-cluster key: mean, then worst project, then weakest kind.
    key = (float(np.mean(pr)), float(np.min(pr)), float(np.mean(ir)),
           float(kind_rate), float(correct.mean()))
    return metrics, key


def _passes_guard(cand, base):
    """Per-kind (% and pooled) individual+both counts must not decrease."""
    if cand["individual"] < base["individual"] or cand["both_pairs"] < base["both_pairs"]:
        return False
    for k, b in base["per_kind"].items():
        c = cand["per_kind"].get(k)
        if c is None or c["individual"] < b["individual"] or c["both"] < b["both"]:
            return False
    return True


def select_fusion(examples, base, y, prompt, opener, candidates):
    """Demand no regressions per construction and at least two independent wins."""
    kinds = [ex["kind"] for ex in examples]
    projects = [ex["project"] for ex in examples]
    reference, key = fusion_metrics(base, y, kinds, projects)
    best = key + (0.0,)
    context = None
    winner = dict(scale=0.0, metrics=reference)
    rows = []
    for candidate in candidates:
        if candidate["meta"].get("zero_fallback"):
            continue
        original = candidate["context"]
        for scale in (0.25, 0.5, 1., 2., 3., 4., 6., 8.):
            folded = {k: (np.asarray(original[k], dtype="d") * scale).astype("f").tolist()
                      for k in ("opener", "prompt")}
            folded["bias"] = scale * original["bias"]
            if max(abs(folded["bias"]), *(max(map(abs, folded[k])) for k in ("prompt", "opener"))) > 1e4:
                continue
            scores = base + context_logit(folded, prompt, opener)
            record, rank = fusion_metrics(scores, y, kinds, projects)
            gains = [v["both"] - reference["per_project"][k]["both"]
                     for k, v in record["per_project"].items()]
            # A gain that vanishes when a single project is removed is too fragile.
            stable = sum(gains) > max(gains) and _passes_guard(record, reference)
            rows.append(dict(scale=scale, stable=stable, params=candidate["meta"],
                             correct=record["individual"], both=record["both_pairs"]))
            if stable and rank + (-scale,) > best:
                context, best = folded, rank + (-scale,)
                winner = dict(scale=scale, metrics=record, params=candidate["meta"])
    return context, dict(selected=winner, reference=reference, candidates=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "training", "validation", "adapter", "model-dir", "trace", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--probe", default=None, metavar="TEXT",
                        help="fixed probe text bound in every trace row; "
                             "selects that probe_hidden column as the prompt feature")
    train(**vars(parser.parse_args()))

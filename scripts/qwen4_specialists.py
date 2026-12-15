"""Small application-side selectors trained from verified Qwen4 actions."""
import hashlib
import json
import math
import random
import re

import eval_qwen4_evidence as ev

_PROJECT_RE = re.compile(r"project\s+([A-Za-z]+-\d+)'s\s+final\s+approved\s+quantity")
_ASSIGNMENT_RE = re.compile(
    r"Record (\d+): project (\S+) is assigned inventory code (\d+)\."
)
_BASELINE_RE = re.compile(
    r"Record (\d+): inventory code (\d+) has approved baseline quantity (\d+)\."
)
_ADJUSTMENT_RE = re.compile(
    r"Record (\d+): inventory code (\d+) has approved additive adjustment \+(\d+)\."
)


def checked_sum(prompt, content):
    if type(prompt) is not str or type(content) is not str:
        raise ValueError("prompt and content must be strings")

    projects = set(_PROJECT_RE.findall(prompt))
    if len(projects) != 1:
        raise ValueError("requested project is missing or ambiguous")
    project = next(iter(projects))

    lines = [line.strip() for line in prompt.splitlines()]

    assignments = []
    baselines = []
    adjustments = []
    for line in lines:
        m = _ASSIGNMENT_RE.fullmatch(line)
        if m:
            assignments.append((int(m.group(1)), m.group(2), int(m.group(3))))
            continue
        m = _BASELINE_RE.fullmatch(line)
        if m:
            baselines.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
            continue
        m = _ADJUSTMENT_RE.fullmatch(line)
        if m:
            adjustments.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))

    matching_assignments = [r for r in assignments if r[1] == project]
    if len(matching_assignments) != 1:
        raise ValueError("project assignment is missing or ambiguous")
    assignment_id, _, code = matching_assignments[0]

    matching_baselines = [r for r in baselines if r[1] == code]
    if len(matching_baselines) != 1:
        raise ValueError("approved baseline is missing or ambiguous")
    baseline_id, _, baseline = matching_baselines[0]

    matching_adjustments = [r for r in adjustments if r[1] == code]
    if len(matching_adjustments) != 1:
        raise ValueError("approved adjustment is missing or ambiguous")
    adjustment_id, _, adjustment = matching_adjustments[0]

    value = json.loads(content, object_pairs_hook=ev._unique)
    if not isinstance(value, dict):
        raise ValueError("content JSON must be an object")
    if set(value.keys()) != set(ev.STAGED_FIELDS):
        raise ValueError("content JSON fields do not match the required fields exactly")
    if any(type(value[field]) is not int for field in ev.STAGED_FIELDS):
        raise ValueError("all content JSON fields must be integers")

    expected = {
        "a_assignment_id": assignment_id,
        "b_code": code,
        "c_baseline_id": baseline_id,
        "d_baseline": baseline,
        "e_adjustment_id": adjustment_id,
        "f_adjustment": adjustment,
    }
    for field, record_value in expected.items():
        if value[field] != record_value:
            raise ValueError(f"extracted field {field} does not match approved record")

    value["quantity"] = value["d_baseline"] + value["f_adjustment"]
    return json.dumps(value, separators=(",", ":"))


def _hash_index(feature, dim):
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def _features(text):
    # Never learn specific record numbers, tool IDs, or inventory codes.
    words = re.findall(r"[a-z]+|#", re.sub(r"\d+", "#", text.lower()))
    terms = words + [a + "_" + b for a, b in zip(words, words[1:])]
    return sorted({_hash_index(term, 4096) for term in terms})


def _score(features, weights):
    return sum(weights.get(str(k), 0.0) for k in features)


def fit_evidence(examples):
    """Pairwise logistic regression on cited and uncited candidate lines."""
    pairs = []
    for lines, positives in examples:
        if len(positives) != 2 or not positives < set(lines):
            raise ValueError("need two supported lines and negative examples")
        for pos in sorted(positives):
            for neg in lines:
                if neg not in positives:
                    pairs.append((_features(pos), _features(neg)))
    if not pairs:
        raise ValueError("no verified evidence pairs")
    rng = random.Random(0)
    weights = {}
    for epoch in range(15):
        rng.shuffle(pairs)
        lr = 0.5 / (1 + 0.25 * epoch)
        for pos, neg in pairs:
            margin = _score(pos, weights) - _score(neg, weights)
            coeff = 1 / (1 + math.exp(margin))
            for k in sorted(set(pos) | set(neg)):
                w = weights.get(str(k), 0.0)
                weights[str(k)] = w + lr * (coeff * ((k in pos) - (k in neg)) - 1e-4 * w)
    return weights


def select_evidence(prompt, weights):
    archive, question = prompt.split("\n\n", 1)
    assignment, *lines = archive.splitlines()
    selected = sorted(lines, key=lambda line: -_score(_features(line), weights))[:2]
    return "\n".join([assignment, *selected]) + "\n\n" + question


TOOLS = {
    "get_weather": "Fetch the current weather for a station ID",
    "lookup_inventory": "Check stock for an inventory item ID",
    "track_shipment": "Track a shipment by parcel ID",
}


def fit_tools(examples):
    """Fit a sparse softmax classifier to verified tool selections."""
    examples = [(_features(text), label) for text, label in examples]
    if {label for _, label in examples} != set(TOOLS):
        raise ValueError("need verified calls to every tool")
    weights = {name: {} for name in TOOLS}
    for _ in range(15):
        for features, label in examples:
            logits = [_score(features, row) for row in weights.values()]
            exps = [math.exp(x - max(logits)) for x in logits]
            for (name, row), x in zip(weights.items(), exps):
                grad = x / sum(exps) - (name == label)
                for k in features:
                    w = row.get(str(k), 0.0)
                    row[str(k)] = w - 0.1 * (grad + 1e-4 * w)
    return weights


def select_tool(text, weights):
    return max(TOOLS, key=lambda name: _score(_features(text), weights[name]))


def select_tool_if_confident(text, weights):
    """Return the winning tool only if its posterior >= 0.9 and the
    input lexically mentions a content word of that tool; else None."""

    if not text or not weights:
        return None

    features = _features(text)
    names = list(TOOLS)
    logits = [_score(features, weights[name]) for name in names]
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    total = sum(exps)
    winner_idx = max(range(len(names)), key=lambda i: exps[i])
    if total == 0 or exps[winner_idx] / total < 0.9:
        return None

    def content_words(s):
        words = "".join(c if c.isalnum() else " " for c in s.lower()).split()
        stop = {"a", "an", "the", "for", "by", "of", "to", "in", "on", "at",
                "is", "get", "fetch", "check", "look", "up", "lookup", "current", "id"}
        out = set()
        for w in words:
            if w in stop:
                continue
            if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                w = w[:-1]
            out.add(w)
        return out

    winner = names[winner_idx]
    tool_words = content_words(winner.replace("_", " ")) | content_words(TOOLS[winner])
    if content_words(text) & tool_words:
        return winner
    return None

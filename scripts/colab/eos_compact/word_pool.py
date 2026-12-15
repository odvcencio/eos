"""Reuse each bit plane for repetition, position and ordered token pairs."""

import itertools
import math
import torch
import torch.nn.functional as F

# All terms are 512-wide. Q1 means a row has a single positive scale.
FEATURES = (
    "sum",
    "repeat",
    "front",
    "position",
    "next",
    "skip",
    "lexical",
    "direction",
    "role",
)
ORDER = ("position", "next", "skip", "direction", "role")
NO_ORDER = ("repeat", "lexical")
LAG = 113


def rotate(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def blocks(ids, lengths, signs, scales, wanted=FEATURES):
    """Input is packed (no pad) and lengths include empty strings."""
    if not set(wanted).issubset(FEATURES):
        raise ValueError("unsupported pooling terms")
    if not ids.numel():
        return scales.new_zeros(len(lengths), len(wanted), signs.shape[1])
    idx = torch.arange(len(ids), device=ids.device)
    start = lengths.cumsum(0) - lengths
    doc = torch.repeat_interleave(
        torch.arange(len(lengths), device=ids.device), lengths, output_size=len(ids)
    )
    w = scales[ids]
    s = signs[ids]

    def total(x):
        return torch.segment_reduce(x, "sum", lengths=lengths)

    result = {}
    if "sum" in wanted:
        result["sum"] = total(s * w[:, None])
    if "repeat" in wanted:
        # Substitute sqrt(tf) for raw tf when the coefficient is one.
        _, inv, count = torch.unique(
            doc * len(signs) + ids, return_inverse=True, return_counts=True
        )
        result["repeat"] = total(s * (w * (count[inv].float().rsqrt() - 1))[:, None])
    if set(wanted).intersection(("front", "position", "role")):
        offset = idx - start[doc]
        n = lengths[doc]
        pos = (n - 1 - 2 * offset).float() / (n - 1).clamp_min(1)
        early = total(s * (w * pos)[:, None])
        if "front" in wanted:
            # The document lead often contains a title. Avoid privileging
            # the first few words of very short phrases.
            result["front"] = early * ((lengths.float() - 8) / 24).clamp(0, 1)[:, None]
        if "position" in wanted:
            result["position"] = rotate(early)
        if "role" in wanted:
            # Compare the two halves without requiring equal token offsets.
            result["role"] = total(torch.roll(s, 97, 1) * (w * pos.sign())[:, None])
    if set(wanted).intersection(("lexical", "next", "skip", "direction")):
        left = torch.roll(s, LAG, 1)
        if "lexical" in wanted:
            result["lexical"] = total(left * s * w[:, None])
        for lag, key in ((1, "next"), (2, "skip")):
            if key not in wanted and not (lag == 1 and "direction" in wanted):
                continue
            mask = doc[:-lag] == doc[lag:]
            wt = mask * torch.sqrt(w[:-lag] * w[lag:])
            pair = left[:-lag] * s[lag:]

            def reduce_pairs(values):
                return total(F.pad(values * wt[:, None], (0, 0, 0, min(lag, len(ids)))))

            if key in wanted:
                result[key] = reduce_pairs(pair)
            if lag == 1 and "direction" in wanted:
                result["direction"] = reduce_pairs(
                    (pair - s[:-1] * left[1:]) * math.sqrt(0.5)
                )
    return torch.stack([result[k] for k in wanted], dim=1)


def basis(ids, signs, scales, wanted=FEATURES):
    parts = []
    for batch in ids.split(max(1, 49152 // ids.shape[1])):
        mask = batch != 0
        parts.append(blocks(batch[mask], mask.sum(1), signs, scales, wanted))
    return torch.cat(parts)


def combine(v, coeffs, wanted=FEATURES):
    result = v[:, wanted.index("sum")]
    for key, coeff in coeffs.items():
        if coeff:
            result = result + v[:, wanted.index(key)] * coeff
    return F.normalize(result)


def recipes():
    yield "plain", {}
    for key in FEATURES[1:]:
        for magnitude in (0.12, 0.30, 0.55, 0.85):
            yield f"{key}_{magnitude}", {key: magnitude}
    for k, weight in (
        ("position", 0.22),
        ("next", 0.28),
        ("role", 0.19),
        ("direction", 0.22),
    ):
        for rep in (0.28, 0.6):
            yield f"{k}-tf{rep}", {k: weight, "repeat": rep}
    for pos, pair in itertools.product((0.12, 0.25), (0.13, 0.25, 0.40)):
        yield f"order_{pos}_{pair}", {"position": pos, "next": pair, "skip": 0.4 * pair}

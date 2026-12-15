"""Small cross-checks for sparse scoring and tie handling on Colab."""

import torch
import numpy as np

from word_domains import measure_chunks
from word_fresh import large_search


def check():
    torch.manual_seed(31)
    for n in (11, 13, 919):
        docs = {str(i): "" for i in range(n)}
        queries = {
            str(i): {str((i + 1) % n): 2.0, str((i + 2) % n): 1.0} for i in range(57)
        }
        for levels in (1, 2, 7):
            q = torch.randint(levels, (len(queries), 4), device="cuda").float()
            d = torch.randint(levels, (n, 4), device="cuda").float()
            a = measure_chunks(q, d, docs, queries, limit=13)
            b = large_search(q, d, docs, queries, limit=7)
            assert set(a["per_query"]) == set(b["per_query"])
            np.testing.assert_allclose(
                list(a["per_query"].values()),
                list(b["per_query"].values()),
                rtol=2e-6,
                atol=1e-6,
            )
            assert abs(a["recall@10"] - b["recall@10"]) < 1e-6
    for bad in ({"0": 1.0}, {"not-in-corpus": 1.0}, {"1": -1.0}, {}):
        try:
            large_search(q[:1], d, docs, {"0": bad})
        except ValueError:
            continue
        raise ValueError("accepted invalid positive")
    print("OK: sparse ranking, ties, self-masks, invalid positives")


if __name__ == "__main__":
    check()

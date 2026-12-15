"""Prove candidate ordering and causal label scoring on deterministic toy sequences."""

import torch
from bench_choices import labels, likelihoods, positions


class Toy:
    def logits(self, tokens, coords):
        assert tokens == [[1, 4, 0], [2, 1, 4]]
        assert coords == [(0, 1), (0, 2), (1, 2)]
        prior = torch.tensor([tokens[i][j] for i, j in coords])
        return torch.eye(5)[(prior + 1) % 5] * 3.0


def check():
    assert labels("Review sentiment: negative or positive. News topic: ...")[1] == "negative | sports"
    assert labels("News topic: ... Review sentiment: negative or positive.")[-1] == "technology | positive"
    for q in ("None", "News topic: News topic:"):
        try:
            labels(q)
        except ValueError:
            continue
        raise AssertionError("bad prompt accepted")
    jobs = [([1, 4], [0, 1]), ([2, 1, 4], [1])]
    assert positions(jobs)[2:] == ([0, 1, 1], [2, 1])
    (a, b), (c, d) = likelihoods(Toy(), jobs)
    assert abs(a - 2 * b) < 1e-6 and c == d and abs(b - d - 3) < 1e-6
    print("label ordering and scoring passed")


if __name__ == "__main__":
    check()

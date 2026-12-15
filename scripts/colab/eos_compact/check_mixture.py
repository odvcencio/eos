"""Check packed vs separate LoRA factors, zero selection, and specialist gradients."""

import torch
from torch import nn
import torch.nn.functional as F

from train_needles import MixtureLinear


def test_mixture():
    torch.manual_seed(7)
    x = torch.randn(3, 7, 11)
    active = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    sel = [active.repeat_interleave(4, dim=-1)[:, None, :]]
    layer = MixtureLinear(nn.Linear(11, 13, bias=False).requires_grad_(False), 4, 8.0, sel)
    nn.init.normal_(layer.B, std=0.05)
    actual = layer(x)
    expected = layer.base(x)
    for i in range(3):
        a, b = layer.extract(i)
        expected += 2.0 * active[:, i : i + 1, None] * F.linear(F.linear(x, a), b)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert layer.base.weight.grad is None
    assert layer.A.grad[8:].abs().max().item() == 0
    assert layer.B.grad[:, 8:].abs().max().item() == 0
    sel[0] = None
    torch.testing.assert_close(layer(x), layer.base(x))


if __name__ == "__main__":
    test_mixture()
    print("mixture math ok")

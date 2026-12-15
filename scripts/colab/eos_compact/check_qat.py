"""Verify the training-only rounded-weight context and restoration on Colab."""

import torch
from torch import nn
from sft import q4_weights
from qa_common import q4


def smoke():
    torch.manual_seed(12)
    table = nn.Embedding(73, 64)
    head = nn.Linear(64, 73, bias=False)
    head.weight = table.weight
    model = nn.Sequential(table, head)
    state = table.weight.detach().clone()
    rounded = q4(state.bfloat16().float())
    x = torch.tensor([[3, 4, 3, 2]])
    with q4_weights(model, True):
        assert table.weight is head.weight
        torch.testing.assert_close(table.weight, rounded)
        model(x).sum().backward()
    assert table.weight is head.weight and table.weight.grad.abs().sum() > 0
    torch.testing.assert_close(table.weight, state, rtol=0, atol=0)
    try:
        with q4_weights(model, True):
            raise ArithmeticError
    except ArithmeticError:
        pass
    torch.testing.assert_close(table.weight, state, rtol=0, atol=0)
    print("Q4 training context and tied weights OK")


if __name__ == "__main__":
    smoke()

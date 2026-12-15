"""Check padding, in-batch collision masks, hard negative layout and gradients."""

import torch
import torch.nn.functional as F
from torch import nn
from encoder import D
from train_encoder import framing, knowledge, plan
from train_retrieval import gather, retrieval_loss
from distill_vectors import project_targets


def check_projection():
    torch.manual_seed(235)
    features = [torch.randn(102, 3, d).half() for d in (13, 19)]
    for table in features:
        table[1::2, 2] = 0
    arrays = [t.numpy() for t in features]
    a = project_targets(arrays, device="cuda", fit_size=64, width=16, batch=32)
    b = project_targets(arrays, device="cuda", fit_size=64, width=16, batch=96)
    torch.testing.assert_close(a, b, rtol=0.001, atol=0.0005)
    cpu = project_targets(arrays, device="cuda", fit_size=64, width=16, batch=13, host=True)
    assert cpu.device.type == "cpu"
    torch.testing.assert_close(a, cpu.cuda(), rtol=0.001, atol=0.0005)
    idx = torch.tensor([7, 2, 4, 2, 9, 0, 100], device="cuda")
    tables = [torch.arange(102, dtype=torch.int32), torch.arange(102), torch.randn(102), cpu]
    expected = gather([x.cuda() for x in tables], idx)
    for ref, observed in zip(expected, gather(tables, idx), strict=True):
        torch.testing.assert_close(ref, observed, rtol=0, atol=0)
    assert expected[1].tolist() == idx.tolist()
    assert a[1::2, 2].count_nonzero() == 0 and torch.isfinite(a).all()
    assert a[:, :2].norm(dim=2).min() > 0.999
    features[1][1, 2] = 1
    try:
        project_targets(arrays, device="cuda", fit_size=64, width=16)
    except ValueError:
        return
    raise AssertionError("inconsistent negative accepted")


def smoke():
    check_projection()
    torch.manual_seed(19)
    ids = torch.tensor([[17, 21, 0], [1, 8, 13], [0, 0, 0]], dtype=torch.int32)
    out = framing(ids)
    assert out.tolist() == [[2, 17, 21, 3, 0, 0, 0, 0], [2, 1, 8, 13, 3, 0, 0, 0], [2, 3, 0, 0, 0, 0, 0, 0]]
    group = torch.tensor([[1, 7, 4], [2, 7, 9], [3, 8, 0], [4, 2, 0]] * 2)
    batches, k = plan(group, 4, torch.Generator().manual_seed(1))
    assert sorted(batches.flatten().tolist()) == list(range(8)) and k == 2
    for b in batches:
        assert group[b[:k], 2].ne(0).all() and group[b[k:], 2].eq(0).all()
    group = group[:4]
    v = torch.randn(4, 3, D, requires_grad=True)
    target = F.normalize(torch.randn(4, 3, 512), dim=-1)
    target[2:, 2] = 0.0
    vectors = F.normalize(v, dim=-1).unbind(1)
    margins = torch.tensor([2.0, 3.0, 0.0, 0.0])
    projection = nn.Linear(D, 512, bias=False)

    def objective(z):
        return knowledge(z, target, group, projection) + retrieval_loss(
            z, group, margins, True, widths=(128, 256), weights=(0.2, 0.8)
        )

    loss = objective(vectors)
    changed = vectors[2].detach().clone()
    changed[2:] = 1000.0
    torch.testing.assert_close(loss, objective([vectors[0], vectors[1], changed]))
    loss.backward()
    assert torch.isfinite(v.grad).all() and v.grad[:2, 2].abs().sum() > 0
    assert v.grad[2:, 2].count_nonzero() == 0
    print("retrieval checks passed", loss.item())


if __name__ == "__main__":
    smoke()

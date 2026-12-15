"""Verify shared layer export, forward behavior and gradient accumulation on Colab."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from depth import Config, LlamaModel, objective, student
from prepare import OUT
from qa_common import load_base


def check():
    torch.manual_seed(713)
    for cfg in [
        Config(loop_start=2),
        Config(loop_end=11, loop_passes=2),
        Config(loop_start=4, loop_end=3, loop_passes=2),
    ]:
        try:
            cfg.schedule()
        except ValueError:
            continue
        raise AssertionError("accepted invalid schedule")
    teacher = LlamaModel().cuda().eval().requires_grad_(False)
    shared = student(teacher, True)
    direct = student(teacher, False)
    assert shared.schedule == (0, 1, 2, 3, 4, 2, 3, 4, 5, 6) and direct.schedule == tuple(range(7))
    for p, q in zip(shared.parameters(), direct.parameters(), strict=True):
        assert p.data_ptr() != q.data_ptr()
        torch.testing.assert_close(p, q)
    assert {p.data_ptr() for p in teacher.parameters()}.isdisjoint(
        p.data_ptr() for p in shared.parameters()
    )
    explicit = deepcopy(shared)
    explicit.model.layers = torch.nn.ModuleList(deepcopy(shared.model.layers[i]) for i in shared.schedule)
    explicit.schedule = tuple(range(10))
    tokens = torch.randint(12288, (2, 19), device="cuda")
    expected = explicit(tokens)
    actual = shared(tokens)
    torch.testing.assert_close(actual, expected)
    for out in [actual, expected]:
        out.square().mean().backward()
    for idx, layer in enumerate(shared.model.layers):
        copies = [
            dict(explicit.model.layers[j].named_parameters())
            for j, k in enumerate(shared.schedule)
            if k == idx
        ]
        for key, p in layer.named_parameters():
            torch.testing.assert_close(p.grad, sum(part[key].grad for part in copies), atol=1e-6, rtol=1e-4)
    with TemporaryDirectory() as folder:
        path = Path(folder)
        shared.export(path, OUT / "tokenizer.json")
        restored, _ = load_base(path)
        assert restored.schedule == shared.schedule
        # Export rounds only persistent weights. Keep the regenerated
        # sine and cosine buffers at their original precision.
        with torch.no_grad():
            for p in shared.parameters():
                p.copy_(p.bfloat16().float())
        torch.testing.assert_close(restored(tokens), shared(tokens), rtol=0, atol=0)
    loss, _ = objective(direct, teacher, tokens, torch.arange(0, 18, 4, device="cuda"))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in teacher.parameters())
    print("depth checks passed")


if __name__ == "__main__":
    check()

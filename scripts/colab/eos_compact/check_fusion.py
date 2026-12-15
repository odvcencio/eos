import torch
from fuse import concatenate, directions, moments, round_table, rotate
from train_retrieval import LENGTHS, fake_q4


def check():
    torch.manual_seed(721)
    a = torch.randn(257, 16, device="cuda")
    a[0] = 0
    rotated = a @ torch.linalg.qr(torch.randn(16, 16, device=a.device))[0]
    train = torch.randint(len(a), (2048, sum(LENGTHS)), device=a.device)
    left, right = concatenate([a]), concatenate([a, rotated])
    for cov in moments(right, train).values():
        _, axes = directions(cov, 16)
        b = right @ axes
        assert torch.allclose(b @ b.T, left @ left.T, atol=1e-5)
        x = rotate(b)
        packed = round_table(x)
        assert torch.allclose(x @ x.T, left @ left.T, atol=1e-5)
        assert not packed[0].any() and torch.isfinite(packed).all()
        assert (x - packed).norm() <= (x - fake_q4(x)).norm() + 1e-5
    for bad in ([a, rotated[:12]], [torch.zeros_like(a)], [a + 1]):
        try:
            concatenate(bad)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")
    print("fusion checks passed")


if __name__ == "__main__":
    check()

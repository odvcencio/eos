"""Colab checks for hash portability, document boundaries and frozen control."""

import torch
from word_span import PHI, Span, mix, sketch, split_words


def scalar(value):
    value &= 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    value = ((value ^ (value >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return value ^ (value >> 16)


@torch.inference_mode()
def check():
    values = [0, 1, 0xFFFF, 1 << 31, (1 << 32) - 1, PHI]
    codes = torch.tensor(values, device="cuda")
    assert list(map(scalar, values)) == mix(codes).tolist()
    for value, row in zip(values, sketch(codes).tolist(), strict=True):
        for i, coord in enumerate(row):
            raw = scalar(value + (i // 32 + 1) * PHI)
            assert coord == (1 if (raw >> (i % 32)) & 1 else -1)

    cont = torch.tensor([0, 0, 1, 1, 0, 1], device="cuda", dtype=torch.bool)
    ids = torch.tensor(
        [1, 2, 3, 1, 2, 3, 4, 2, 3, 1, 3, 2], device="cuda", dtype=torch.int32
    )
    n = torch.tensor([0, 7, 0, 5, 0], device="cuda")
    words = split_words(ids, n, cont)
    assert words.doc.tolist() == [1, 1, 1, 3, 3]
    assert words.offset.tolist() == [0, 1, 2, 0, 1, 2, 0, 0, 1, 0, 1, 2]
    assert words.count.tolist() == [2, 2, 1, 1, 1]
    assert words.size.tolist() == [3, 3, 1, 2, 3]
    assert words.code[0] != words.code[-1]
    assert split_words(ids[:0], n[:1], cont).size.numel() == 0

    enc = Span()
    texts = [
        "",
        "one",
        "dog dog dogs",
        "solar panel",
        "",
        "unaffordable chronometers and 1234?",
        "long text " * 400,
        "",
    ]
    batches = enc.tok.encode_batch_fast(texts, add_special_tokens=False)
    flat = torch.tensor(
        [i for row in batches for i in row.ids], device="cuda", dtype=torch.int32
    )
    n = torch.tensor([len(row.ids) for row in batches], device="cuda")
    combined = enc.vectors(flat, n)
    torch.testing.assert_close(
        combined["original"], enc.base_vectors(flat, n), atol=3e-6, rtol=1e-5
    )
    for i, piece in enumerate(flat.split(n.tolist())):
        solo = enc.vectors(piece, n[i : i + 1])
        for k, vec in solo.items():
            assert torch.isfinite(vec).all()
            torch.testing.assert_close(combined[k][i], vec[0], atol=4e-6, rtol=1e-5)
    print("checked control, hashes, boundaries and batching", len(combined), flush=True)


if __name__ == "__main__":
    check()

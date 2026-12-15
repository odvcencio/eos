"""Check quantization and the complete portable lookup path on an artificial table."""

import hashlib
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

from low_bits import compress, read_table
from portable import Encoder, write_planes


@torch.no_grad()
def check():
    torch.manual_seed(2041)
    vocab = ["[UNK]", "cafe", "z", "##y", "a", "1", "?", "run", "##s", "α"]
    tok = Tokenizer(WordPiece({s: i for i, s in enumerate(vocab)}, unk_token="[UNK]"))
    tok.normalizer = BertNormalizer(lowercase=True, strip_accents=True)
    tok.pre_tokenizer = BertPreTokenizer()
    texts = ["", "Café", "zy runs a", "α?", "Café runs " * 1025, "unknown", "1"]
    inputs = [tok.encode(s, add_special_tokens=False).ids for s in texts]
    w = torch.randn(len(vocab), 32, device="cuda")
    w[0].zero_()
    with tempfile.TemporaryDirectory() as folder:
        for bits in (1, 2, 3):
            codes, scales, rotation, chosen, loss = compress(w, bits, steps=5)
            assert loss[chosen] <= loss[0] and scales[0] == 0
            assert codes.max() < (1 << bits)
            torch.testing.assert_close(w @ w.T, (w @ rotation) @ (w @ rotation).T, atol=1e-4, rtol=1e-4)
            table = (2 * codes.float() - ((1 << bits) - 1)) * scales.float()[:, None]
            paths = [Path(folder) / f"q{bits}-{i}.pyz" for i in range(2)]
            for path in paths:
                write_planes(tok.to_str(), codes.cpu().numpy(), scales.cpu().numpy(), bits, path)
            assert len({hashlib.sha256(p.read_bytes()).digest() for p in paths}) == 1
            model = Encoder(paths[0])
            torch.testing.assert_close(read_table(paths[0]), table, rtol=0, atol=0)
            for ids, text in zip(inputs, texts, strict=True):
                assert ids == model.tok.encode(text, add_special_tokens=False).ids
                expected = F.normalize(table[ids].sum(0), dim=0)
                torch.testing.assert_close(
                    torch.tensor(model.embed(text), device="cuda"), expected, atol=3e-5, rtol=3e-5
                )
    print("low-bit checks passed")


if __name__ == "__main__":
    check()

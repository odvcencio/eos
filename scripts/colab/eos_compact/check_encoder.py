"""Check masking, padding, gradients, packing and the standard HF export on Colab."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from transformers import BertModel, AutoTokenizer

from encoder import LIMIT, VOCAB, Encoder, quantized
from train_mlm import MASKS, MaskedEncoder, mask_batch
from prepare_mlm import ROOT


def smoke():
    torch.manual_seed(726)
    net = Encoder().eval()
    vocab = (ROOT / "vocab.txt").read_text().splitlines()
    raw = torch.randint(5, VOCAB, (4, LIMIT - 2), dtype=torch.int32)
    raw[:, 4] = 3
    flag = torch.tensor([w.startswith("##") for w in vocab])
    ids, positions, labels = mask_batch(raw, flag)
    assert labels.shape == (4, MASKS)
    assert ids[:, 0].eq(2).all() and ids[:, -1].eq(3).all() and ids[:, 5].eq(3).all()
    assert labels.eq(raw.gather(1, positions - 1)).all()
    sample = torch.tensor([[-7.0, -3.5, 3.5, 7.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    result = quantized(sample, 4)
    torch.testing.assert_close(result[0], torch.tensor([-7.0, -4.0, 4.0, 7.0]))
    assert result[1].eq(0).all()
    result.sum().backward()
    assert sample.grad.eq(1).all()
    with TemporaryDirectory() as tmp:
        net.export(Path(tmp), ROOT / "vocab.txt")
        ref = BertModel.from_pretrained(tmp, add_pooling_layer=False, local_files_only=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
        inputs = tokenizer(
            ["foo", "Time for the second test!", "Tunis and Tunisia"], padding=True, return_tensors="pt"
        )
        x, visible = inputs.input_ids, inputs.attention_mask.bool()
        assert x[0, 0] == 2 and x[0, -1] == 0
        with torch.no_grad():
            h = ref(**inputs).last_hidden_state
            actual = net.hidden(x, visible[:, None, None, :])
            z = net(x)
            err = (actual - h).abs().max().item()
            print("max hidden error", err)
            torch.testing.assert_close(actual, h, rtol=1e-4, atol=2.0e-5)
            torch.testing.assert_close(
                z, F.normalize((h * visible[..., None]).sum(1)), atol=1.0e-5, rtol=1.0e-4
            )
            for bits in (0, 4, 8):
                padded = net(F.pad(x, (0, 13)), bits)
                torch.testing.assert_close(padded, net(x, bits), atol=1.0e-5, rtol=1.0e-4)
                torch.testing.assert_close(padded.norm(dim=1), torch.ones(len(x)))
    if torch.cuda.is_available():
        masked = MaskedEncoder().cuda()
        inputs = [t.cuda() for t in (ids, positions, labels)]
        opt = torch.optim.AdamW(masked.parameters(), lr=0.001, fused=True)
        first = masked(*inputs)
        first.backward()
        opt.step()
        second = masked(*inputs)
        print("masked fitting step", first.item(), second.item())
        assert torch.isfinite(first) and second.item() < first.item()
    print("encoder checks passed", sum(p.numel() for p in net.parameters()))


if __name__ == "__main__":
    smoke()

"""Colab checks for causal ordering, a train step and native-compatible export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from lm import LlamaModel
from prepare import OUT, prompt
from pretrain import causal_loss


def smoke():
    torch.manual_seed(6543)
    model = LlamaModel().cuda()
    print("parameters", sum(p.numel() for p in model.parameters()))
    assert model.model.embed_tokens.weight is model.lm_head.weight
    x = torch.randint(0, 12288, (2, 70), device="cuda")
    with torch.no_grad():
        short = model(x[:, :15])
        full = model(x)
        torch.testing.assert_close(short, full[:, :15], atol=3e-5, rtol=1e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, fused=True)
    original = causal_loss(model, x)
    original.backward()
    opt.step()
    improved = causal_loss(model, x)
    print("fit", float(original.detach()), float(improved.detach()))
    assert improved < original
    with TemporaryDirectory() as tmp:
        model.export(Path(tmp), OUT / "tokenizer.json")
        ref = (
            AutoModelForCausalLM.from_pretrained(
                tmp, dtype=torch.float32, use_safetensors=True, local_files_only=True
            )
            .cuda()
            .eval()
        )
        with torch.no_grad():
            model.bfloat16().float()
            expected = ref(x, use_cache=False).logits
            ours = model(x)
        print("max HF logit difference", (expected - ours).abs().max().item())
        torch.testing.assert_close(expected, ours, atol=1e-4, rtol=1e-4)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    cases = [
        "  café Δ 🌲\n50%",
        "中文 테스트",
        "Is 1984 a leap year?",
        "In 1929, $2.40",
        "What's it LIKE?!  99999",
        "The capital of France is",
        "What is helium?",
    ]
    probes = {s: tok.encode(s).ids for x in cases for s in (x, prompt(x))}
    Path("token-probes.json").write_text(json.dumps(probes, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    smoke()

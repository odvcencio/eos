"""A small bidirectional encoder with standard BERT weights and mean pooling."""

import json
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F

D, HEADS, FF, LAYERS, LIMIT, VOCAB = 256, 4, 1024, 6, 256, 32768
EPS = 1.0e-5
CONFIG = dict(
    architectures=["BertModel"],
    model_type="bert",
    vocab_size=VOCAB,
    hidden_size=D,
    num_hidden_layers=LAYERS,
    num_attention_heads=HEADS,
    intermediate_size=FF,
    max_position_embeddings=LIMIT,
    hidden_act="gelu",
    layer_norm_eps=EPS,
    type_vocab_size=2,
    position_embedding_type="absolute",
    pad_token_id=0,
    hidden_dropout_prob=0.05,
    attention_probs_dropout_prob=0.0,
)


def quantized(w, bits):
    """Per-row symmetric round-to-nearest, matching the BERT exporter."""
    if not bits:
        return w
    levels = (1 << (bits - 1)) - 1
    x = w.detach()
    step = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-10) / levels
    approx = (x.abs() / step + 0.5).floor().clamp_max(levels) * x.sign() * step
    return w + (approx - x)


def linear(layer, h, bits):
    return F.linear(h, quantized(layer.weight, bits), layer.bias)


def norm():
    return nn.LayerNorm(D, eps=EPS)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.norm1 = norm()
        self.intermediate = nn.Linear(D, FF)
        self.output = nn.Linear(FF, D)
        self.norm2 = norm()
        self.drop = nn.Dropout(CONFIG["hidden_dropout_prob"])

    def forward(self, x, mask, bits):
        b, t, _ = x.shape
        joined = linear(self.qkv, x, bits).view(b, t, 3, HEADS, D // HEADS)
        q, k, v = joined.permute(2, 0, 3, 1, 4).unbind(0)
        # True keys participate in SDPA. Padding keys are invisible.
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = h.transpose(1, 2).reshape(b, t, D)
        x = self.norm1(x + self.drop(linear(self.proj, h, bits)))
        h = F.gelu(linear(self.intermediate, x, bits))
        return self.norm2(x + self.drop(linear(self.output, h, bits)))


def init(m):
    if isinstance(m, (nn.Embedding, nn.Linear)):
        nn.init.normal_(m.weight, std=0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(VOCAB, D, padding_idx=0)
        self.position = nn.Embedding(LIMIT, D)
        self.segment = nn.Embedding(2, D)
        self.norm = norm()
        self.drop = nn.Dropout(CONFIG["hidden_dropout_prob"])
        self.layers = nn.ModuleList(Block() for _ in range(LAYERS))
        self.apply(init)
        with torch.no_grad():
            self.word.weight[0].zero_()

    def hidden(self, ids, mask=None, bits=0):
        words = F.embedding(ids, quantized(self.word.weight, bits), padding_idx=0)
        pos = quantized(self.position.weight, bits)[: ids.shape[1]]
        typ = quantized(self.segment.weight, bits)[0]
        x = self.drop(self.norm(words + typ + pos))
        for layer in self.layers:
            x = layer(x, mask, bits)
        return x

    def forward(self, ids, bits=0):
        visible = ids.ne(0)
        x = self.hidden(ids, visible[:, None, None, :], bits)
        summed = (x.float() * visible.unsqueeze(-1)).sum(1)
        return F.normalize(summed, dim=-1)

    def hf_state(self):
        out = {}

        def put(key, layer):
            for name, tensor in layer.state_dict().items():
                out[f"{key}.{name}"] = tensor.contiguous().cpu()

        put("embeddings.word_embeddings", self.word)
        put("embeddings.position_embeddings", self.position)
        put("embeddings.token_type_embeddings", self.segment)
        put("embeddings.LayerNorm", self.norm)
        for i, block in enumerate(self.layers):
            prefix = f"encoder.layer.{i}."
            for tensor, data in block.qkv.state_dict().items():
                for key, value in zip(["query", "key", "value"], data.chunk(3, dim=0)):
                    out[prefix + "attention.self." + key + "." + tensor] = value.clone().cpu()
            put(prefix + "attention.output.dense", block.proj)
            put(prefix + "attention.output.LayerNorm", block.norm1)
            put(prefix + "intermediate.dense", block.intermediate)
            put(prefix + "output.dense", block.output)
            put(prefix + "output.LayerNorm", block.norm2)
        return out

    def export(self, folder, vocab):
        from transformers import BertTokenizerFast

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tok = BertTokenizerFast(str(vocab), do_lower_case=True, model_max_length=LIMIT)
        assert tok.get_vocab() == {w: i for i, w in enumerate(vocab.read_text().splitlines())}
        tok.save_pretrained(folder)
        shutil.copyfile(vocab, folder / "vocab.txt")
        (folder / "config.json").write_text(json.dumps(CONFIG, indent=2))
        (folder / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": LIMIT}))
        (folder / "1_Pooling").mkdir(exist_ok=True)
        (folder / "1_Pooling" / "config.json").write_text(
            json.dumps(
                {
                    "word_embedding_dimension": D,
                    "pooling_mode_mean_tokens": True,
                    "pooling_mode_cls_token": False,
                    "pooling_mode_max_tokens": False,
                }
            )
        )
        (folder / "modules.json").write_text(
            json.dumps(
                [
                    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
                    {
                        "idx": 1,
                        "name": "1",
                        "path": "1_Pooling",
                        "type": "sentence_transformers.models.Pooling",
                    },
                    {
                        "idx": 2,
                        "name": "2",
                        "path": "2_Normalize",
                        "type": "sentence_transformers.models.Normalize",
                    },
                ],
                indent=2,
            )
        )
        (folder / "2_Normalize").mkdir(exist_ok=True)
        (folder / "2_Normalize" / "config.json").write_text("{}")
        save_file(self.hf_state(), folder / "model.safetensors", metadata={"format": "pt"})


def restore(checkpoint):
    model = Encoder()
    model.load_state_dict(load_file(checkpoint), strict=True)
    return model.cuda()

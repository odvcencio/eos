"""Small RoPE decoder with independent weights, grouped attention and a tied head."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab_size: int = 12288
    hidden_size: int = 512  # width
    num_layers: int = 10  # physical layers
    num_q_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 64
    intermediate_size: int = 1344
    max_seq_len: int = 512
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    eps: float = 1e-5
    loop_start: int = 0
    loop_end: int = 0
    loop_passes: int = 1

    def schedule(self):
        physical = tuple(range(self.num_layers))
        if self.loop_passes == 1 and self.loop_start == self.loop_end == 0:
            return physical
        if not (0 <= self.loop_start < self.loop_end <= self.num_layers and self.loop_passes >= 2):
            raise ValueError("invalid shared layer block")
        return (
            physical[: self.loop_start]
            + physical[self.loop_start : self.loop_end] * self.loop_passes
            + physical[self.loop_end :]
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


class RoPE(nn.Module):
    """Full half-split (GPT-NeoX) rotation: [x1|x2] -> [x1 cos - x2 sin | x2 cos + x1 sin]."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        half = head_dim // 2
        inv_freq = 1.0 / theta ** (torch.arange(0, half, dtype=torch.float32) / half)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (T, half)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D)
        cos = self.cos[: x.shape[2]].to(x.dtype)[None, None]
        sin = self.sin[: x.shape[2]].to(x.dtype)[None, None]
        return x * cos + self._rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n_q, self.n_kv, self.d = c.num_q_heads, c.num_kv_heads, c.head_dim
        assert self.n_q % self.n_kv == 0
        self.n_rep = self.n_q // self.n_kv
        self.q_proj = nn.Linear(c.hidden_size, self.n_q * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.n_kv * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.n_kv * c.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_q * c.head_dim, c.hidden_size, bias=False)
        self.rope = RoPE(c.head_dim, c.max_seq_len, c.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q, self.d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.d).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.n_rep > 1)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.eps)
        self.mlp = SwiGLU(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class LlamaModel(nn.Module):
    """Llama-compatible layout: model.embed_tokens, model.layers.{i}.*, model.norm, lm_head (tied)."""

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.schedule = config.schedule()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.model.norm = RMSNorm(config.hidden_size, config.eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.apply(self._init)
        for layer in self.model.layers:
            for mat in (layer.self_attn.o_proj, layer.mlp.down_proj):
                nn.init.normal_(mat.weight, std=0.02 / math.sqrt(2 * config.num_layers))
        if config.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, *, hidden_only=False):
        x = self.model.embed_tokens(input_ids)
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        for index in self.schedule:
            x = self.model.layers[index](x)
        x = self.model.norm(x)
        return x if hidden_only else self.lm_head(x)

    @torch.no_grad()
    def export(self, dest: Path, tokenizer: Path):
        from safetensors.torch import save_file

        dest.mkdir(exist_ok=True, parents=True)
        state = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in self.state_dict().items()
            if k != "lm_head.weight" or not self.config.tie_embeddings
        }
        save_file(state, dest / "model.safetensors", metadata={"format": "pt"})
        shutil.copyfile(tokenizer, dest / "tokenizer.json")
        (dest / "config.json").write_text(json.dumps(hf_config_dict(self.config), indent=2))
        (dest / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "eos_token": "<|endoftext|>",
                    "model_max_length": self.config.max_seq_len,
                    "additional_special_tokens": ["<|user|>", "<|assistant|>"],
                },
                indent=2,
            )
        )


def hf_config_dict(c: Config = Config()) -> dict:
    """For config.json / LlamaConfig; tied weights are handled by HF on load."""
    fields = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": c.vocab_size,
        "hidden_size": c.hidden_size,
        "intermediate_size": c.intermediate_size,
        "num_hidden_layers": c.num_layers,
        "num_attention_heads": c.num_q_heads,
        "num_key_value_heads": c.num_kv_heads,
        "head_dim": c.head_dim,
        "max_position_embeddings": c.max_seq_len,
        "rope_theta": c.rope_theta,
        "rms_norm_eps": c.eps,
        "tie_word_embeddings": c.tie_embeddings,
        "torch_dtype": "bfloat16",
        "eos_token_id": 0,
        "bos_token_id": None,
    }
    if c.loop_passes > 1:
        fields.update(
            model_type="eos_loop",
            architectures=["EosDecoderForCausalLM"],
            loop_start=c.loop_start,
            loop_end=c.loop_end,
            loop_passes=c.loop_passes,
        )
    return fields

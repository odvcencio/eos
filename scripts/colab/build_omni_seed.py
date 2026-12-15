#!/usr/bin/env python3
"""Build a compact WordPiece static embedder and optional trainable Omni BERT seed.

Only input token weights are transferred. Neither source decoder runs here.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel, BertTokenizerFast

from omni_sources import SOURCES, VOCAB_SHA256, VOCAB_URL, cached, materialize, sha256_file


def lexical_features(
    vocab: list[str], tokenizer: Tokenizer, path: Path, shape: tuple[int, int]
) -> torch.Tensor:
    """Map one donor to student surfaces without assuming any shared token IDs."""
    if path.stat().st_size != math.prod(shape) * 2:
        raise ValueError(f"wrong BF16 file size for {shape}")
    table = torch.from_file(str(path), size=math.prod(shape), dtype=torch.bfloat16).view(shape)
    features = torch.empty(len(vocab), shape[1])
    for start in range(0, len(vocab), 512):
        chunk = vocab[start : start + 512]
        # A continuation never starts a new word. For standalone words give
        # initial and space-prefixed forms equal weight regardless of BPE length.
        plain = [word.removeprefix("##") for word in chunk]
        initial = [i for i, word in enumerate(chunk) if not word.startswith("##")]
        surfaces = plain + [" " + chunk[i] for i in initial]
        pieces = tokenizer.encode_batch(surfaces, add_special_tokens=False)
        lengths = torch.tensor([len(p.ids) for p in pieces])
        if len(pieces) != len(surfaces) or (lengths == 0).any():
            raise ValueError("empty donor tokenization")
        ids = torch.tensor([i for p in pieces for i in p.ids])
        if ids.min() < 0 or ids.max() >= shape[0]:
            raise ValueError("donor token ID out of bounds")
        rows = table[ids].float()
        if not torch.isfinite(rows).all():
            raise ValueError("non-finite donor weights")
        means = torch.segment_reduce(rows, "mean", lengths=lengths)
        if initial:
            means[initial] = (means[initial] + means[len(chunk) :]) * 0.5
        features[start : start + len(chunk)] = means[: len(chunk)]
    return features


def compress(features: list[torch.Tensor], dim: int, seed: int) -> torch.Tensor:
    """Equalize donor scales before fitting a joint, seeded PCA to student rows."""
    if not features or any(x.ndim != 2 or len(x) != len(features[0]) for x in features):
        raise ValueError("expected aligned two-dimensional feature matrices")
    limit = min(len(features[0]) - 1, sum(x.shape[1] for x in features))
    if not 0 < dim <= limit:
        raise ValueError(f"projection width must be in [1, {limit}]")
    merged = torch.cat([F.normalize(x - x.mean(0), dim=1) for x in features], dim=1)
    if not torch.isfinite(merged).all():
        raise ValueError("non-finite features")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        _, _, basis = torch.pca_lowrank(merged, q=min(dim + 16, limit), center=True, niter=2)
    basis = basis[:, :dim]
    # Fix the arbitrary sign of each principal axis.
    pivots = basis.abs().argmax(dim=0)
    basis = basis * basis[pivots, torch.arange(dim)].sign()
    result = F.normalize((merged - merged.mean(0)) @ basis, dim=1)
    if not torch.isfinite(result).all() or (result.norm(dim=1) == 0).any():
        raise ValueError("degenerate projection")
    return result


def whiten(table: torch.Tensor) -> torch.Tensor:
    """ZCA whitening for the projected vocabulary, preserving unused rows."""
    mask = table.norm(dim=1) > 0
    x = table[mask]
    if len(x) <= x.shape[1] or not torch.isfinite(table).all():
        raise ValueError("insufficient or non-finite rows for whitening")
    x = x - x.mean(0)
    eigenvalues, axes = torch.linalg.eigh(x.T @ x / len(x))
    if eigenvalues[-1] <= 0:
        raise ValueError("constant token table")
    scales = eigenvalues.clamp_min(eigenvalues[-1] * 1e-5).rsqrt()
    result = torch.zeros_like(table)
    result[mask] = F.normalize(x @ ((axes * scales) @ axes.T), dim=1)
    return result


def idf_weights(tokenizer, corpus: Path) -> torch.Tensor:
    """Compute smoothed document frequencies using only a supplied training split."""
    counts = Counter()
    n = 0
    with corpus.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("split", "train")).lower() != "train":
                raise ValueError(f"non-training split at {corpus}:{line_no}")
            texts = [row.get("query"), row.get("positive") or row.get("document")]
            texts = [t for t in texts if isinstance(t, str) and t.strip()]
            if not texts:
                raise ValueError(f"missing training text at {corpus}:{line_no}")
            for ids in tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]:
                counts.update(set(ids))
                n += 1
    if not n:
        raise ValueError("empty training corpus")
    return torch.tensor([1 + math.log((1 + n) / (1 + counts[i])) for i in range(len(tokenizer))])


def write_static(output: Path, tokenizer, table: torch.Tensor, weights: torch.Tensor, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output)
    vocab_path = output / "vocab.json"
    vocab_path.write_text(
        json.dumps(tokenizer.get_vocab(), ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    path = output / "eos_static_embedder.safetensors"
    save_file({"token_embeddings.weight": table, "token_weights": weights}, str(path))
    meta = {
        "schema": "eos.static_embedder.v1",
        "model_name": name,
        "vocab_size": len(tokenizer),
        "embedding_dim": table.shape[1],
        "pooling": "weighted_mean",
        "normalization": "l2",
        "vocab_sha256": sha256_file(vocab_path),
        "safetensors_sha256": sha256_file(path),
    }
    (output / "eos_static_embedder_weights.json").write_text(json.dumps(meta, indent=2) + "\n")


def write_encoder(
    output: Path, tokenizer, table: torch.Tensor, layers: int, heads: int, context: int, seed: int
) -> None:
    """Initialize new contextual layers for --mode mini, with no donor transformer blocks."""
    width = table.shape[1]
    if layers < 1 or heads < 1 or width % heads or context < 3:
        raise ValueError("invalid BERT dimensions or head count")
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=width,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        intermediate_size=4 * width,
        max_position_embeddings=context,
        pad_token_id=tokenizer.pad_token_id,
        omni_seed=True,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        model = BertModel(config)
        word = model.get_input_embeddings().weight
        # Preserve the BERT initialization of special tokens, including zero padding.
        active = table.norm(dim=1) > 0
        word[active] = table[active] * (config.initializer_range * math.sqrt(width))
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    mapping = tokenizer.get_vocab()
    vocab = sorted(mapping, key=mapping.get)
    (output / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")


def build(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("choose an empty output directory")
    vocab_path = args.vocab or cached(args.cache_dir / "vocab.txt", VOCAB_SHA256, args.download, VOCAB_URL)
    vocab = vocab_path.read_text(encoding="utf-8").splitlines()
    mapping = {word: i for i, word in enumerate(vocab)}
    special = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}
    if len(mapping) != len(vocab) or "" in mapping or not special <= mapping.keys():
        raise ValueError("expected unique WordPiece vocabulary with BERT special tokens")
    # The first positional argument is vocab_file in Transformers 4 and vocab in 5.
    tokenizer = BertTokenizerFast(str(vocab_path), do_lower_case=True, model_max_length=args.context)
    if tokenizer.get_vocab() != mapping:
        raise ValueError("WordPiece tokenizer changed the vocabulary or ID order")
    active = [i for i, t in enumerate(vocab) if t not in special and not re.fullmatch(r"\[unused\d+\]", t)]
    words = [vocab[i] for i in active]
    if args.dim < 1 or args.dim >= len(words) or args.layers < 0:
        raise ValueError("invalid dimension or layer count")
    table = torch.zeros(len(vocab), args.dim)
    donors = []
    if args.source == "random":
        # Same vocabulary and weighting as the donors, no pretrained signal.
        rng = torch.Generator().manual_seed(args.seed)
        table[active] = F.normalize(torch.randn(len(words), args.dim, generator=rng), dim=1)
    else:
        features = []
        for key in SOURCES if args.source == "both" else [args.source]:
            source = SOURCES[key]
            tok, raw = materialize(source, args.cache_dir, args.download)
            features.append(lexical_features(words, Tokenizer.from_file(str(tok)), raw, source.shape))
            donors.append(asdict(source))
        table[active] = compress(features, args.dim, args.seed)
        del features
    if args.whiten:
        table = whiten(table)
    weights = idf_weights(tokenizer, args.idf_corpus) if args.idf_corpus else torch.ones(len(vocab))
    name = f"eos-omni-seed-{args.source}-{args.dim}"
    write_static(args.output_dir / "static_export", tokenizer, table, weights, name)
    if args.layers:
        write_encoder(
            args.output_dir / "hf_bert", tokenizer, table, args.layers, args.heads, args.context, args.seed
        )
    manifest = {
        "schema": "eos.omni_seed.v1",
        "name": name,
        "donors": donors,
        "seed": args.seed,
        "vocab_url": None if args.vocab else VOCAB_URL,
        "vocab_sha256": sha256_file(vocab_path),
        "idf_corpus_sha256": sha256_file(args.idf_corpus) if args.idf_corpus else None,
        "vocab_size": len(vocab),
        "active_rows": len(active),
        "dim": args.dim,
        "layers": args.layers,
        "heads": args.heads,
        "context": args.context,
        "torch_version": torch.__version__,
        "whiten": args.whiten,
        "trained_steps": 0,
    }
    (args.output_dir / "seed.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=(*SOURCES, "both", "random"), default="both")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing pinned inputs from Hugging Face"
    )
    parser.add_argument("--vocab", type=Path, help="Custom uncased WordPiece vocab.txt")
    parser.add_argument("--idf-corpus", type=Path, help="Training-only JSONL for static token weights")
    parser.add_argument("--whiten", action="store_true", help="Whiten projected rows before training")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=0, help="Also initialize a fresh BERT at this depth")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()

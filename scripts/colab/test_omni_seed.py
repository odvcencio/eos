"""Offline tests for the Omni seed, training handoff and local Qwen4 scorer."""

import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import omni_sources as sources
from run_omni_seed_trial import trial_settings


class SourceTest(unittest.TestCase):
    def test_matched_trials(self):
        corpus = Path("train.jsonl")
        groups = list(trial_settings(corpus))
        self.assertEqual(len(groups), len({label for label, _, _ in groups}))
        for extra in ([], ["--whiten", "--idf-corpus", corpus]):
            self.assertEqual(
                {source for _, source, flags in groups if source != "random" and flags == extra},
                {"inkling", "qwen4", "both"},
            )
        self.assertIn(("random-idf", "random", ["--idf-corpus", corpus]), groups)
        self.assertFalse(any("--idf-corpus" in flags for _, _, flags in trial_settings(None)))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "table.bin"
        self.payload = b"abcdefgh"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.source = sources.Source("repo", "sha", "file", "w", (2, 2), self.digest, "unused")

    def fetch(self, status=206, wrong_range=False, short=False, digest=None, **overrides):
        info = {"shape": [2, 2], "dtype": "BF16", "data_offsets": [4, 12], **overrides}
        header = json.dumps({"w": info}).encode()
        blob = struct.pack("<Q", len(header)) + header + b"head" + self.payload + b"tail"

        def response(req, timeout):
            a, b = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
            data = blob[a : b + 1]
            if short and data == self.payload:
                data = data[:-1]
            stream = io.BytesIO(data)
            stream.status = status
            stream.headers = {"Content-Range": f"bytes {a + wrong_range}-{b}/{len(blob)}"}
            return stream

        with patch("urllib.request.urlopen", side_effect=response) as opener:
            sources.cached(self.path, digest or self.digest, True, "https://example.invalid/", self.source)
            return opener.call_count

    def test_only_fetches_one_tensor_and_reuses_verified_cache(self):
        self.assertEqual(self.fetch(), 3)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(self.fetch(), 0)
        self.path.write_bytes(b"untouched")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.fetch()
        self.assertEqual(self.path.read_bytes(), b"untouched")

    def test_no_partial_cache_on_failure(self):
        for params in (
            {"status": 200},
            {"wrong_range": True},
            {"short": True},
            {"dtype": "F16"},
            {"shape": [1, 4]},
            {"data_offsets": [9, 17]},
            {"digest": "wrong"},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.fetch(**params)
            self.assertFalse(self.path.exists())
        with self.assertRaises(FileNotFoundError):
            sources.cached(self.path, self.digest, False, "https://example.invalid/")


class OmniSeedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, seed, train, teachers
        try:
            import torch
            import build_omni_seed as seed
            import distill_eos_embed_v2 as train
            import teacher_cache_builder as teachers
        except ModuleNotFoundError as exc:
            if exc.name not in ("torch", "tokenizers", "transformers", "safetensors"):
                raise
            raise unittest.SkipTest(f"requires the Colab ML dependencies ({exc.name})") from exc

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_retokenize_then_average_variants(self):
        raw = self.root / "raw"
        table = torch.tensor([[2, 4], [4, 8], [10, 20]], dtype=torch.bfloat16)
        raw.write_bytes(table.view(torch.int16).numpy().tobytes())
        mapping = {"foo": [0, 1], " foo": [2], "bar": [1]}

        def encode(texts, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return [SimpleNamespace(ids=mapping[t]) for t in texts]

        def run():
            return seed.lexical_features(
                ["foo", "##bar"], SimpleNamespace(encode_batch=encode), raw, (3, 2)
            )

        torch.testing.assert_close(run(), torch.tensor([[6.5, 13.0], [4.0, 8.0]]))
        for invalid in ([], [3], [-1]):
            mapping["foo"] = invalid
            with self.assertRaises(ValueError):
                run()
        raw.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "size"):
            run()

    def test_joint_projection(self):
        rng = torch.Generator().manual_seed(7)
        a = torch.randn(40, 26, generator=rng)
        b = torch.randn(40, 28, generator=rng)
        mixed = seed.compress([a, b], 5, 42)
        torch.testing.assert_close(mixed.norm(dim=1), torch.ones(40))
        torch.testing.assert_close(mixed, seed.compress([a, b], 5, 42))
        for donor in [a, b]:
            pure = seed.compress([donor], 5, 42)
            self.assertFalse(torch.allclose(pure @ pure.T, mixed @ mixed.T))
        for features, dim in (([a], 27), ([a, b[:-1]], 4), ([], 1)):
            with self.assertRaises(ValueError):
                seed.compress(features, dim, 42)

    def test_whitening_preserves_unused_rows(self):
        x = torch.randn(100, 8, generator=torch.Generator().manual_seed(2))
        x[:, 0] *= 8
        x[0].zero_()
        out = seed.whiten(x)
        torch.testing.assert_close(out[0], x[0])
        torch.testing.assert_close(out[1:].norm(dim=1), torch.ones(99))
        self.assertLess(torch.linalg.cond(torch.cov(out.T)), torch.linalg.cond(torch.cov(x.T)))

    def test_qwen4_scores(self):
        scorer = teachers.Qwen4Reranker(8088, "local")
        with patch("http.client.HTTPConnection") as client:
            conn = client.return_value
            resp = conn.getresponse.return_value
            resp.status = 200
            resp.read.return_value = b'{"model":"local","logprobs":[-1.0,-3.0]}'
            self.assertEqual(scorer.score_pairs([("q", "doc")], 1), [2.0])
            client.assert_called_once_with("127.0.0.1", 8088, timeout=120)
            method, route, body, _ = conn.request.call_args.args
            self.assertEqual((method, route), ("POST", "/v1/score"))
            req = json.loads(body)
            self.assertEqual(req["continuations"], ["A", "B"])
            self.assertEqual(req["score_mode"], "reference")
            for alias, values in (("other", [-1, -2]), ("local", [-1]), ("local", [0, float("nan")])):
                resp.read.return_value = json.dumps({"model": alias, "logprobs": values}).encode()
                with self.assertRaises(ValueError):
                    scorer.score_pairs([("q", "doc")], 1)
            conn.close.assert_called()

    def test_cache_uses_qwen4_logits_and_rejects_mixed_resume(self):
        pairs = self.root / "pairs.jsonl"
        pairs.write_text('{"query":"qa","positive":"pa"}\n{"query":"qb","positive":"pb"}\n')
        cache = self.root / "cache"
        argv = [
            "cache",
            "--code-pairs",
            str(pairs),
            "--output-dir",
            str(cache),
            "--qwen4-port",
            "8088",
            "--checkpoint-format",
            "jsonl",
            "--num-negatives",
            "1",
            "--rerank-teacher",
            "local",
        ]
        with (
            patch.object(teachers, "DenseTeacher") as dense,
            patch.object(teachers.Qwen4Reranker, "score_pairs", return_value=[3.0, -1.0, 5.0, 0.5]),
            patch.object(sys, "argv", argv),
        ):
            dense.return_value.encode.side_effect = lambda texts, batch_size: torch.zeros(len(texts), 4)
            teachers.main()
        data = (cache / "teacher_cache_shard_00000.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["reranker_pos_logit"] for row in data], [3.0, 5.0])
        self.assertEqual([json.loads(row)["reranker_neg_logits"] for row in data], [[-1.0], [0.5]])
        with (
            patch.object(sys, "argv", [*argv[:-1], "other", "--resume"]),
            self.assertRaisesRegex(ValueError, "different scoring"),
        ):
            teachers.main()

    def test_static_and_bert_training_roundtrip(self):
        vocab = self.root / "vocab.txt"
        vocab.write_text(
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n"
            + "\n".join("hello world eos tiny teacher model student embedding search query".split())
            + "\n"
        )
        out = self.root / "seed"
        seed.build(
            Namespace(
                cache_dir=self.root,
                source="random",
                vocab=vocab,
                dim=8,
                layers=2,
                heads=2,
                context=32,
                seed=42,
                output_dir=out,
                download=False,
                idf_corpus=None,
                whiten=False,
            )
        )
        static = out / "static_export"
        tok, table, inverse = train.load_static_seed(static, 8)
        torch.testing.assert_close(torch.nn.functional.softplus(inverse), torch.ones(len(tok)))
        model = train.AutoModel.from_pretrained(out / "hf_bert", local_files_only=True)
        self.assertIsNot(model.encoder.layer[0], model.encoder.layer[1])
        with patch.object(model.config, "omni_seed", False), self.assertRaisesRegex(ValueError, "fresh"):
            train.share_encoder_layers(model)
        train.share_encoder_layers(model)
        self.assertIs(model.encoder.layer[0], model.encoder.layer[1])
        word = model.get_input_embeddings().weight.detach()
        torch.testing.assert_close(word[0], torch.zeros(8))
        torch.testing.assert_close(torch.nn.functional.normalize(word[5:]), table[5:])
        self.assertEqual(tok("hello world")["input_ids"], [2, 5, 6, 3])
        rows = [
            {
                "query": q,
                "positive": p,
                "negatives": [n],
                "reranker_pos_logit": 1.2,
                "reranker_neg_logits": [-0.5],
            }
            for q, p, n in [("hello", "world", "model"), ("teacher", "student", "search")]
        ]
        shard = self.root / "teacher_cache_shard_00000.jsonl"
        shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
        weights = seed.idf_weights(tok, shard)
        self.assertLess(weights[5], weights[7])
        for mode, extra in (
            ("static", ["--static-init", str(static), "--static-dim", "8"]),
            ("mini", ["--student-model", str(out / "hf_bert"), "--share-encoder-layers"]),
        ):
            dest = self.root / mode
            argv = [
                "distill",
                "--mode",
                mode,
                "--teacher-cache",
                str(self.root),
                "--output-dir",
                str(dest),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--max-length",
                "24",
                "--tq-block-dims",
                "4,4",
                *extra,
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(train.main(), 0)
            ckpt = torch.load(dest / f"checkpoint_{mode}.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["global_step"], 1)
            self.assertTrue(all(torch.isfinite(v).all() for v in ckpt["model"].values()))
        _, learned, _ = train.load_static_seed(self.root / "static/static_export", 8)
        self.assertFalse(torch.equal(learned, table))
        from safetensors.torch import load_file

        saved = load_file(self.root / "mini/hf_bert_export/model.safetensors")
        for key, tensor in saved.items():
            if key.startswith("encoder.layer.0."):
                self.assertTrue(torch.equal(tensor, saved[key.replace("layer.0.", "layer.1.")]))
        self.assertIn("encoder.layer.0.attention.self.query.weight", saved)
        shard.write_text('{"split":"test","query":"hello"}\n')
        with self.assertRaisesRegex(ValueError, "non-training"):
            seed.idf_weights(tok, shard)
        (static / "vocab.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            train.load_static_seed(static, 8)


if __name__ == "__main__":
    unittest.main()

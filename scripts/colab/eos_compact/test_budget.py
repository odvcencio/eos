"""Offline checks for full-vocabulary loss and packed token sampling."""

import copy
import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lm import Config, LlamaModel
    from pretrain import CTX, Blocks, chunked_loss, training_loss


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class ChunkedLossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make_model(self, tied):
        config = Config(
            vocab_size=17,
            hidden_size=8,
            num_layers=1,
            num_q_heads=2,
            num_kv_heads=1,
            head_dim=4,
            intermediate_size=12,
            max_seq_len=8,
            tie_embeddings=tied,
        )
        torch.manual_seed(1234)
        return LlamaModel(config).cpu().float()

    def assert_chunk_matches_reference(self, tied, chunk_tokens):
        model = self.make_model(tied)
        reference_model = copy.deepcopy(model)
        # Two sequences predict ten tokens. Four leaves a short final chunk.
        batch = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])

        reference_logits = reference_model(batch[:, :-1])
        reference_loss = F.cross_entropy(
            reference_logits.flatten(0, 1), batch[:, 1:].long().flatten()
        )
        (reference_loss * 0.75).backward()

        actual_loss = chunked_loss(model, batch, chunk_tokens)
        (actual_loss * 0.75).backward()

        self.assertTrue(torch.is_tensor(actual_loss))
        self.assertEqual(actual_loss.ndim, 0)
        torch.testing.assert_close(actual_loss, reference_loss, rtol=1e-5, atol=1e-6)
        reference_params = dict(reference_model.named_parameters())
        actual_params = dict(model.named_parameters())
        self.assertEqual(reference_params.keys(), actual_params.keys())
        for name in reference_params:
            self.assertIsNotNone(reference_params[name].grad, name)
            self.assertIsNotNone(actual_params[name].grad, name)
            torch.testing.assert_close(
                actual_params[name].grad,
                reference_params[name].grad,
                rtol=2e-4,
                atol=2e-6,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )

    def test_tied_embedding_and_chunk_sizes(self):
        for chunk_tokens in (1, 4, 32):
            with self.subTest(chunk_tokens=chunk_tokens):
                self.assert_chunk_matches_reference(True, chunk_tokens)

    def test_untied_embedding_and_chunk_sizes(self):
        for chunk_tokens in (1, 4, 32):
            with self.subTest(chunk_tokens=chunk_tokens):
                self.assert_chunk_matches_reference(False, chunk_tokens)

    def test_zero_chunk_size_is_invalid(self):
        model = self.make_model(tied=True)
        batch = torch.tensor([[1, 2, 3]])
        with self.assertRaises(ValueError):
            chunked_loss(model, batch, 0)
        with self.assertRaises(ValueError):
            training_loss(model, -1, eager=True)

    def test_validation_matches_reference(self):
        model = self.make_model(tied=True).eval()
        batch = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
        with torch.inference_mode():
            logits = model(batch[:, :-1]).flatten(0, 1)
            expected = F.cross_entropy(logits, batch[:, 1:].long().flatten())
            actual = training_loss(model, 4, eager=True)(batch)
        torch.testing.assert_close(actual, expected)

    def test_head_saves_only_gradients_for_backward(self):
        model = self.make_model(tied=True)
        batch = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])
        loss = chunked_loss(model, batch, 4)
        saved = [tuple(t.shape) for t in loss.grad_fn.saved_tensors]
        self.assertEqual(saved, [(10, 8), (17, 8)])


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class PackedTokensTest(unittest.TestCase):
    def test_unsigned_windows_and_sampler_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokens.bin"
            ids = np.arange(4 * CTX + 7, dtype="<u2")
            ids[:4] = [0, 32767, 32768, 65535]
            ids.tofile(path)
            source = Blocks(path, seed=4, device="cpu")
            self.assertEqual(source.words.element_size(), 2)
            expected = torch.from_numpy(ids.astype(np.int32))
            order = torch.randperm(4, generator=torch.Generator().manual_seed(4))
            indices = order[:, None] * CTX + torch.arange(CTX + 1)
            first = source.get(2)
            resumed = Blocks(path, seed=7, device="cpu")
            resumed.resume(source.state())
            second = source.get(2)
            torch.testing.assert_close(torch.cat([first, second]), expected[indices])
            torch.testing.assert_close(resumed.get(2), second)
            torch.testing.assert_close(resumed.get(3), source.get(3))
            with self.assertRaises(ValueError):
                source.get(5)


if __name__ == "__main__":
    unittest.main()

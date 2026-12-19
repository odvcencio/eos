"""Check the shared-depth training schedule on a small CPU model."""

import importlib.util
import unittest

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("torch", "tokenizers", "pyarrow", "safetensors"))
if HAS_DEPS:
    import torch

    from depth import training_schedule
    from lm import Config, LlamaModel, hf_config_dict


@unittest.skipUnless(HAS_DEPS, "requires the compact training dependencies")
class StagedDepthTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(
            vocab_size=32, hidden_size=16, num_layers=4, num_q_heads=2, num_kv_heads=1,
            head_dim=8, intermediate_size=24, max_seq_len=8, loop_start=1, loop_end=3, loop_passes=2,
        )

    def test_forward_and_backward_keep_the_same_parameters(self):
        model = LlamaModel(self.config)
        weights = list(map(id, model.parameters()))
        inputs = torch.arange(10).reshape(2, 5)
        full = model(inputs).detach()
        visits = []
        hooks = [
            layer.register_forward_hook(lambda _m, _x, _out, n=n: visits.append(n))
            for n, layer in enumerate(model.model.layers)
        ]
        try:
            for step, expected in [(1, (0, 1, 2, 3)), (2, (0, 1, 2, 1, 2, 3))]:
                visits.clear()
                model.schedule = training_schedule(self.config, step, 2)
                model.zero_grad(set_to_none=True)
                logits = model(inputs)
                self.assertEqual(tuple(visits), expected)
                logits.square().sum().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertEqual(list(map(id, model.parameters())), weights)
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                self.assertEqual(hf_config_dict(model.config)["loop_passes"], 2)
            torch.testing.assert_close(logits, full, rtol=0, atol=0)
        finally:
            for hook in hooks:
                hook.remove()

    def test_boundaries(self):
        for steps in [1, 2, 3, 10, 11]:
            depths = [len(training_schedule(self.config, i, steps)) for i in range(1, steps + 1)]
            self.assertEqual(depths, [4] * (steps // 2) + [6] * (steps - steps // 2))
        with self.assertRaisesRegex(ValueError, "requires --shared"):
            training_schedule(Config(), 1, 10)
        for i in [0, 6]:
            with self.assertRaisesRegex(ValueError, "out of range"):
                training_schedule(self.config, i, 5)


if __name__ == "__main__":
    unittest.main()

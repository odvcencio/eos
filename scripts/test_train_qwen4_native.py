"""Compare the training gradient with explicit attention over duplicate spans."""
import copy
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is required to check the training gradient")

import train_qwen4_native as train


class NativeTrainingTests(unittest.TestCase):
    def test_inserted_prompt_numbers_leave_generated_history_intact(self):
        first = dict(groups=[dict(keys=["bias", "k0/15", "m0/1", "m7/-1"], count=2)], positive=0)
        second = dict(groups=[dict(keys=["m0/3", "m1/-2", "m6/1"], count=1)], positive=-1)
        sequences = [[first, dict(target=4), second], [second]]
        before = copy.deepcopy(sequences)
        augmented = train.augment_history(sequences, 2)
        self.assertEqual(sequences, before)
        self.assertEqual(len(augmented), 9)
        self.assertEqual(augmented[1]["groups"][0], dict(keys=["bias", "k0/15", "m1/1"], count=2))
        self.assertEqual(augmented[5]["groups"][0]["keys"], ["m0/3", "m3/-2"])
        self.assertEqual(augmented[8]["groups"][0]["keys"], ["m2/3", "m3/-2"])
        self.assertEqual([r["positive"] for r in augmented], [0]*3 + [-1]*6)
        self.assertEqual(train.augment_history(sequences, 0), [first, second, second])

    def test_trace_labels_and_boundaries(self):
        example = dict(seed="42", answer='{"x":32,"y":9}', sources=[73, 0])
        start = dict(seed="42", target=3, position=4, prompt_tokens=507000,
                     query=["q0/8"], groups=[dict(count=1, keys=["bias"])], positive=0)
        steps = [start, dict(seed="42", position=5, prompt_tokens=507000, target=2, positive=-1),
                 dict(start, position=12, target=9, positive=-1)]
        train.validate_group(steps, example)
        for i, change in [(0, dict(groups=[dict(count=2)])), (1, dict(position=7)),
                          (0, dict(positive=-1)), (2, dict(positive=0)), (1, dict(target=7)),
                          (1, dict(query=["q0/8"])), (2, dict(seed="43"))]:
            bad = steps.copy()
            bad[i] = dict(steps[i], **change)
            with self.assertRaises(ValueError):
                train.validate_group(bad, example)

    def test_hidden_only_attention_diagnostics(self):
        h = torch.tensor([[1.], [-1.]] * 7)
        q = torch.zeros(14, 0)
        keys = torch.ones(14, 1, 1)
        counts = torch.ones(14, 1)
        y = torch.tensor([0, 1] * 7)
        report = train.diagnostics((h, q, keys, counts, y), torch.tensor([[10.]]))
        self.assertEqual(report["unablated"]["correct"], 14)
        self.assertEqual(report["hidden_zero"]["correct"], 7)
        self.assertNotIn("query_zero", report)

    def test_pointer_gradient(self):
        torch.manual_seed(0)
        hidden = torch.randn(1, 3)
        query = torch.randn(1, 2)
        keys = torch.randn(1, 3, 4)
        counts = torch.tensor([[2, 3, 5]])
        w = torch.randn(4, 5, requires_grad=True)
        scores = train.pointer_logits(hidden, query, keys, counts, w)
        loss = torch.nn.functional.cross_entropy(scores, torch.tensor([1]))
        grad, = torch.autograd.grad(loss, w)
        raw = torch.repeat_interleave(keys[0], counts[0], dim=0)
        x = torch.cat([hidden[0] / hidden.norm(), query[0]])
        expanded = torch.cat([raw @ w @ x, torch.zeros(1)])
        exact = -expanded.softmax(dim=0)[2:5].sum().log()
        expected, = torch.autograd.grad(exact, w)
        torch.testing.assert_close(loss, exact)
        torch.testing.assert_close(grad, expected)

    def test_null_target_and_mask(self):
        h = torch.randn(2, 5)
        q = torch.randn(2, 2)
        keys = torch.randn(2, 2, 4, requires_grad=True)
        w = torch.randn(4, 7, requires_grad=True)
        counts = torch.tensor([[2., 1.], [1., 0.]])
        logits = train.pointer_logits(h, q, keys, counts, w)
        self.assertTrue(torch.equal(logits[:, -1], torch.zeros(2)))
        self.assertTrue(torch.isneginf(logits[1, 1]))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2]))
        loss.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertTrue(torch.equal(keys.grad[1, 1], torch.zeros(4)))

    def test_lora_export_reproduces_trained_logits(self):
        rows = [dict(hidden=torch.randn(2048).tolist(), logits=[0.] * 10, target=i % 10)
                for i in range(24)]
        factors, metrics = train.fit_lora(rows[:20], rows[20:], "cpu", max_steps=10)
        h, logits, y = train.tensors(rows[20:], "cpu")
        z = logits + h @ torch.tensor(factors["a"]).T @ torch.tensor(factors["b"]).T
        self.assertAlmostEqual(torch.nn.functional.cross_entropy(z, y).item(),
                               metrics["validation"]["loss"], places=5)

    def test_lora_resume_preserves_parent_logits_across_scale_change(self):
        torch.manual_seed(9923)
        rows = [dict(hidden=(torch.randn(2048) * (1 + i % 4)).tolist(),
                     logits=[0.] * 10, target=i % 10) for i in range(32)]
        factors, _ = train.fit_lora(rows[:12], rows[12:16], "cpu", max_steps=5)
        _, metrics = train.fit_lora(rows[16:28], rows[28:], "cpu", max_steps=5, initial=factors)
        h, logits, y = train.tensors(rows[16:28], "cpu")
        z = logits + h @ torch.tensor(factors["a"]).T @ torch.tensor(factors["b"]).T
        self.assertAlmostEqual(torch.nn.functional.cross_entropy(z, y).item(),
                               metrics["initial_train"]["loss"], places=5)
        for bad in [dict(factors, a=factors["a"][:1]),
                    dict(factors, b=[[float("nan")] * 4] * 10)]:
            with self.assertRaises(ValueError):
                train.fit_lora(rows[:12], rows[12:16], "cpu", max_steps=5, initial=bad)

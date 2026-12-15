import importlib.util
import unittest
from collections import Counter

from qwen4_intent_data import CONTRAST_TEMPLATES, GENERALIZATION_CONTRAST_TEMPLATES
from qwen4_scope_data import (
    EXTRA_TRAIN_CONTRAST_TEMPLATES,
    TRAIN_CONTRAST_TEMPLATES,
    TRAIN_ORIGINAL_TEMPLATES,
    VALIDATION_CONTRAST_TEMPLATES,
    VALIDATION_ORIGINAL_TEMPLATES,
    _make,
    contrast_families,
    curriculum_examples,
    examples,
    supplement_examples,
)
from train_qwen4_intent import average_adapters


class ScopeDataTest(unittest.TestCase):
    def test_order_balanced_roles(self):
        from qwen4_scope_data import role_examples
        templates = ["Choose {D} instead of {E} now", "Rely on {D} rather than {E} here",
                     "Ignore {E} and use {D} now", "Skip {E} and follow {D} carefully"]
        pairs = [("the northern valley report", "a southern harbour manual")]
        rows = list(role_examples(pairs, templates, seed=7))
        self.assertEqual(rows, list(role_examples(pairs, templates, seed=7)))
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(labels.index(1) < labels.index(2) for _, labels in rows), 10)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(Counter(a[0]), Counter(b[0]))
            self.assertNotEqual(a[0], b[0])
        for bad in ("{D} and {E} with sandbox", "{D} and {D} again", "{D} r{E} must fail",
                    VALIDATION_CONTRAST_TEMPLATES[0], templates[0]):
            with self.assertRaises(ValueError):
                list(role_examples(pairs, [*templates, bad], seed=1))

    def test_calibration_handles_ambiguous_or_isolated_roles(self):
        import numpy as np
        from calibrate_qwen4_scope import calibrate, evaluate
        # A single strong excluded word without evidence for the other
        # role must not reverse the base decision. In a true contrast,
        # swapping the two spans must reverse the answer.
        single = np.array([[2, -2], [-2, 2], [.01, .01], [.99, .99]])
        contrast = np.array([[1, 1], [2, -2], [.2, .2], [.95, .95]])
        data = dict(protected=single, single=single, contrast=contrast)
        record = calibrate(data, 0)
        self.assertEqual(record["single"]["activated"], 0)
        self.assertEqual(record["contrast"]["both"], 1)
        self.assertEqual(record["protected"]["both"], 1)
        self.assertEqual(evaluate(contrast, 0, .2, .95)["activated"], 2)
        self.assertEqual(evaluate(contrast, 0, .2, .951)["activated"], 0)
        self.assertEqual(evaluate(contrast, 0, .201, .95)["activated"], 0)
        with self.assertRaises(ValueError):
            calibrate(data, float("nan"))

    def test_roles_and_mirrored_choices(self):
        out = list(examples([("Alpha Beta", "Gamma")]))
        self.assertEqual(len(out), 12)
        self.assertEqual(out[0], (["follow", "the", "chain", "for", "alpha", "beta"], [0, 0, 0, 0, 1, 1]))
        self.assertEqual(out[2], (["choose", "alpha", "beta", "instead", "of", "gamma"], [0, 1, 1, 0, 0, 2]))
        for (wa, la), (wb, lb) in zip(out[2::2], out[3::2], strict=True):
            self.assertEqual(Counter(wa), Counter(wb))
            for ws, ls, chosen, rejected in [
                (wa, la, ["alpha", "beta"], ["gamma"]),
                (wb, lb, ["gamma"], ["alpha", "beta"]),
            ]:

                def span(role):
                    return [w for w, label in zip(ws, ls, strict=True) if label == role]

                self.assertEqual(span(1), chosen)
                self.assertEqual(span(2), rejected)

    def test_disjoint_templates(self):
        test = [x.replace("{A}", "{D}").replace("{B}", "{E}")
                for x in CONTRAST_TEMPLATES + GENERALIZATION_CONTRAST_TEMPLATES]
        original = TRAIN_ORIGINAL_TEMPLATES + VALIDATION_ORIGINAL_TEMPLATES
        contrasts = (TRAIN_CONTRAST_TEMPLATES + EXTRA_TRAIN_CONTRAST_TEMPLATES
                     + VALIDATION_CONTRAST_TEMPLATES + test
                     + [t for group in contrast_families() for t in group])
        all_templates = original + contrasts
        self.assertEqual(len(all_templates), len(set(t.lower() for t in all_templates)))
        for template in all_templates:
            ws, ls = _make(template, ["desired"], ["excluded"])
            self.assertEqual(ls.count(1), 1)
            self.assertEqual(ls.count(2), int(template in contrasts))
            self.assertTrue(all(w.isalpha() and w.islower() for w in ws))

    def test_curriculum_mirrors(self):
        pairs = [("alpha beta", "gamma"), ("delta epsilon", "zeta eta")]
        rows = list(curriculum_examples(pairs))
        self.assertEqual(rows, list(curriculum_examples(pairs)))
        self.assertNotEqual(rows, list(curriculum_examples(pairs, seed=8)))
        self.assertEqual(len(rows), 24 * len(pairs))
        extra = list(supplement_examples(pairs, 41))
        self.assertEqual(extra, list(supplement_examples(pairs, 41)))
        self.assertEqual(len(extra), 14 * len(pairs))
        contrasts = [(ws, ls) for ws, ls in rows + extra if 2 in ls]
        for (a, la), (b, lb) in zip(contrasts[::2], contrasts[1::2], strict=True):
            self.assertEqual(Counter(a), Counter(b))
            for role in (1, 2):
                self.assertEqual([w for w, x in zip(a, la, strict=True) if x == role],
                                 [w for w, x in zip(b, lb, strict=True) if x == 3 - role])

    def test_averaging_rejects_scope(self):
        intent = dict(
            positive_key="A",
            negative_key="B",
            gain=1.0,
            embedding=[1.0],
            unembedding=[0.0],
            hidden=[0.0],
            bias=0.0,
        )
        a = {"intent": intent}
        b = {"intent": dict(intent, scope={})}
        for pair in [(a, b), (b, a), (b, b)]:
            with self.assertRaises(ValueError):
                average_adapters(*pair)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch")
    def test_packed_training_matches_export(self):
        import torch
        import numpy as np
        from train_qwen4_scope import Scope
        from probe_qwen4_scope import roles

        torch.manual_seed(0)
        model = Scope(hidden=4, width=12).eval()
        table = torch.randn(6, 4)
        ids = torch.tensor([[2, 0, 0], [1, 3, 4], [3, 2, 0]])
        lengths = torch.tensor([1, 3, 2])
        with torch.no_grad():
            expected = model(ids, lengths, table).softmax(-1).numpy()
        exported = model.to_dict()
        for i, n in enumerate(lengths.tolist()):
            got = roles(exported, table[ids[i, :n]].numpy())
            np.testing.assert_allclose(got, expected[i, :n], rtol=1e-6, atol=1e-7)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch")
class SpanLossTest(unittest.TestCase):
    def test_gradients(self):
        import torch
        from train_qwen4_scope import span_loss_value
        z = torch.zeros(1, 3, 3, requires_grad=True)
        loss = span_loss_value(z, torch.tensor([[1, 1, 2]]))
        loss.backward()
        self.assertLess(z.grad[0, 0, 1].item(), 0)
        self.assertGreater(z.grad[0, 0, 0].item(), 0)
        self.assertGreater(z.grad[0, 0, 2].item(), 0)
        self.assertGreater(z.grad[0, 2, 1].item(), 0)
        self.assertLess(z.grad[0, 2, 2].item(), 0)

    def test_padding_is_masked(self):
        import torch
        from train_qwen4_scope import span_loss_value
        t = torch.tensor([[1, 1, -100, -100]])
        a = torch.tensor([[[0.0, 1.0, -1.0], [0.0, 1.0, -1.0], [0.0, -50.0, 50.0], [50.0, -50.0, 0.0]]])
        b = torch.tensor([[[0.0, 1.0, -1.0], [0.0, 1.0, -1.0], [5.0, -5.0, 0.0], [-10.0, 0.0, 20.0]]])
        self.assertAlmostEqual(span_loss_value(a, t).item(), span_loss_value(b, t).item())

    def test_repeated_member_same_loss(self):
        import torch
        from train_qwen4_scope import span_loss_value
        one = torch.tensor([[[0.2, 0.5, -0.1]]])
        two = span_loss_value(one.repeat(1, 2, 1), torch.tensor([[1, 1]]))
        three = span_loss_value(one.repeat(1, 3, 1), torch.tensor([[1, 1, 1]]))
        self.assertAlmostEqual(two.item(), three.item())


if __name__ == "__main__":
    unittest.main()

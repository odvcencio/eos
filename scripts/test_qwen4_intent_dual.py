import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from probe_qwen4_scope import IntentProjection


class _CountingRows:
    def __init__(self, data):
        self.data = data
        self.calls = []

    def __call__(self, word):
        self.calls.append(word)
        return self.data[word]


def _tiny_rows():
    return {
        "alpha": (
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([[2.0, 0.0], [0.0, 2.0]]),
        ),
        "beta": (np.array([[2.0, 1.0]]), np.array([[-1.0, 4.0]])),
        "big": (np.zeros((129, 2)), np.zeros((129, 2))),
    }


_MISSING = object()


class IntentProjectionScopeTests(unittest.TestCase):
    def setUp(self):
        self.rows = _CountingRows(_tiny_rows())
        self._table_patch = patch(
            "probe_qwen4_scope.table_encoder", return_value=self.rows
        )
        self._roles_patch = patch("probe_qwen4_scope.roles")
        self.mock_table = self._table_patch.start()
        self.mock_roles = self._roles_patch.start()
        self.addCleanup(self._roles_patch.stop)
        self.addCleanup(self._table_patch.stop)
        self.mock_roles.return_value = np.array(
            [[0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.4, 0.4, 0.2]], dtype=np.float64
        )

    def _head(
        self,
        *,
        scope=_MISSING,
        embedding=_MISSING,
        unembedding=_MISSING,
        bias=0.5,
        gain=2.0,
        hidden=_MISSING,
        revision="tiny-rev",
        context=_MISSING,
    ):
        intent = {
            "hidden": [0.0, 0.0] if hidden is _MISSING else hidden,
            "embedding": [1.0, 2.0] if embedding is _MISSING else embedding,
            "unembedding": [3.0, -1.0] if unembedding is _MISSING else unembedding,
            "bias": bias,
            "gain": gain,
        }
        if context is not _MISSING:
            intent["context"] = context
        if scope is _MISSING:
            intent["scope"] = {
                "width": 12,
                "min_mass": 0.05,
                "min_peak": 0.8,
                "embedding": [0.0, 1.0],
                "unembedding": [1.0, 0.0],
            }
        elif scope is not None:
            intent["scope"] = scope
        return {"revision": revision, "intent": intent}

    def _projector(self, model_name="tiny-rev", **kwargs):
        return IntentProjection(self._head(**kwargs), Path(model_name))

    def _assert_features(self, values, base, scoped, mass, peak):
        self.assertAlmostEqual(values[0], base, places=9)
        self.assertAlmostEqual(values[1], scoped, places=9)
        self.assertAlmostEqual(values[2], mass, places=9)
        self.assertAlmostEqual(values[3], peak, places=9)

    def test_one_lookup_per_unique_word(self):
        projector = self._projector()
        self.mock_table.assert_called_once_with(Path("tiny-rev"))
        projector.features("alpha beta alpha")
        projector.features("beta alpha beta")
        projector.features("alpha alpha alpha")
        self.assertEqual(self.rows.calls, ["alpha", "beta"])
        self.mock_table.assert_called_once_with(Path("tiny-rev"))

    def test_base_and_scoped_evidence_multi_token_and_repeats(self):
        projector = self._projector()
        values = projector.features("alpha beta alpha")
        self._assert_features(values, 11.0, 1.2, 1.1 / 3.0, 0.7)
        self.mock_roles.assert_called_once()
        scope_arg, rows_arg = self.mock_roles.call_args.args
        self.assertIs(scope_arg, projector.scope)
        self.assertEqual(scope_arg["width"], 12)
        np.testing.assert_array_equal(scope_arg["embedding"], np.array([0.0, 1.0]))
        np.testing.assert_array_equal(scope_arg["unembedding"], np.array([1.0, 0.0]))
        np.testing.assert_array_equal(
            rows_arg, np.array([[0.5, 0.5], [2.0, 1.0], [0.5, 0.5]])
        )

        undirected = self._projector(
            scope={"width": 12, "min_mass": 0.05, "min_peak": 0.8}
        )
        undirected_values = undirected.features("alpha beta alpha")
        self._assert_features(undirected_values, 11.0, 4.3, 1.1 / 3.0, 0.7)

    def test_gate_true_uses_scoped_evidence_without_bias(self):
        self.mock_roles.return_value = np.array(
            [[0.05, 0.05, 0.90], [0.10, 0.80, 0.10]], dtype=np.float64
        )
        projector = self._projector()
        self._assert_features(projector.features("alpha beta"), 4.0, -2.55, 0.425, 0.9)
        logit, activated = projector.logit("alpha beta")
        self.assertAlmostEqual(logit, -2.55, places=9)
        self.assertTrue(activated)
        score, activated = projector.score("alpha beta")
        self.assertAlmostEqual(score, 2.0 * float(np.tanh(-2.55)), places=9)
        self.assertTrue(activated)

    def test_gate_false_uses_base_plus_bias(self):
        cases = [
            ("peak", [[0.2, 0.5, 0.3], [0.1, 0.2, 0.7]], 0.35, 0.7, 0.6),
            ("mass", [[0.0, 0.0, 1.0], [0.9, 0.0, 0.1]], 0.0, 1.0, -3.0),
        ]
        for label, probs, mass, peak, scoped in cases:
            with self.subTest(label=label):
                self.mock_roles.return_value = np.array(probs, dtype=np.float64)
                projector = self._projector()
                self._assert_features(
                    projector.features("alpha beta"), 4.0, scoped, mass, peak
                )
                logit, activated = projector.logit("alpha beta")
                self.assertAlmostEqual(logit, 4.5, places=9)
                self.assertFalse(activated)

    def test_lexical_fallback_without_scope(self):
        projector = self._projector(scope=None)
        self._assert_features(projector.features("alpha beta"), 4.0, 0.0, 0.0, 0.0)
        self.mock_roles.assert_not_called()
        logit, activated = projector.logit("alpha beta")
        self.assertAlmostEqual(logit, 4.5, places=9)
        self.assertFalse(activated)
        score, activated = projector.score("alpha beta")
        self.assertAlmostEqual(score, 2.0 * float(np.tanh(4.5)), places=9)
        self.assertFalse(activated)

        empty_scope = self._projector(scope={})
        self._assert_features(empty_scope.features("alpha beta"), 4.0, 0.0, 0.0, 0.0)
        self.mock_roles.assert_not_called()

    def test_gate_false_fallback_matches_no_scope_and_undirected_scope(self):
        results = []
        for kwargs in (
            {"scope": None},
            {"scope": {"width": 12, "min_mass": 0.05, "min_peak": 0.8}},
            {},
        ):
            projector = self._projector(**kwargs)
            values = projector.features("alpha beta alpha")
            self.assertAlmostEqual(values[0], 11.0, places=9)
            results.append(projector.logit("alpha beta alpha"))
        for logit, activated in results:
            self.assertAlmostEqual(logit, 11.5, places=9)
            self.assertFalse(activated)

    def test_invalid_input_fallback_unchanged_by_scope(self):
        cases = [
            ("no scope", {"scope": None}),
            ("scope", {"scope": {"width": 12, "min_mass": 0.05, "min_peak": 0.8}}),
            ("directed scope", {}),
        ]
        invalid_texts = ["", "alpha " * 129, "alpha " * 700, "big"]
        for label, kwargs in cases:
            with self.subTest(label=label):
                projector = self._projector(**kwargs)
                self.mock_roles.reset_mock()
                self.rows.calls.clear()
                for text in invalid_texts:
                    self.assertIsNone(projector.features(text))
                    self.assertEqual(projector.logit(text), (0.0, False))
                    self.assertEqual(projector.score(text), (0.0, False))
                self.mock_roles.assert_not_called()

    def test_scope_directions_must_be_paired(self):
        scopes = [
            {"width": 12, "min_mass": 0.05, "min_peak": 0.8, "embedding": [0.0, 1.0]},
            {"width": 12, "min_mass": 0.05, "min_peak": 0.8, "unembedding": [1.0, 0.0]},
        ]
        for scope in scopes:
            with self.subTest(scope=scope):
                with self.assertRaises(ValueError):
                    self._projector(scope=scope)
        self.mock_table.assert_not_called()

    def test_scope_direction_shape_and_finiteness(self):
        bad_values = [
            [1.0],
            [1.0, 2.0, 3.0],
            [[1.0, 2.0]],
            [[1.0], [2.0]],
            [],
            1.0,
            "12",
            [1.0, "x"],
            [None, 1.0],
            [np.inf, 0.0],
            [0.0, np.nan],
            [-np.inf, 0.0],
            [1j, 0.0],
            [True, False],
        ]
        valid = {"embedding": [0.0, 1.0], "unembedding": [1.0, 0.0]}
        for bad in bad_values:
            for key in ("embedding", "unembedding"):
                with self.subTest(key=key, bad=repr(bad)):
                    scope = {
                        "width": 12,
                        "min_mass": 0.05,
                        "min_peak": 0.8,
                        **valid,
                        key: bad,
                    }
                    with self.assertRaises(ValueError):
                        self._projector(scope=scope)
        for bad_scope in (["width"], 12):
            with self.subTest(bad_scope=repr(bad_scope)):
                with self.assertRaises(ValueError):
                    self._projector(scope=bad_scope)

    def test_scope_directions_converted_to_float64_and_copied(self):
        embedding = np.array([0, 1])
        unembedding = np.array([1.0, 0.0])
        base_embedding = [1.0, 2.0]
        scope = {
            "width": 12,
            "min_mass": 0.05,
            "min_peak": 0.8,
            "embedding": embedding,
            "unembedding": unembedding,
        }
        projector = self._projector(scope=scope, embedding=base_embedding)
        self.assertEqual(projector.scope["embedding"].shape, (2,))
        self.assertEqual(projector.scope["embedding"].dtype, np.dtype(np.float64))
        self.assertEqual(projector.scope["unembedding"].dtype, np.dtype(np.float64))
        base_embedding[0] = 999.0
        embedding[1] = 999
        unembedding[0] = 999.0
        self._assert_features(
            projector.features("alpha beta alpha"), 11.0, 1.2, 1.1 / 3.0, 0.7
        )

        tuple_projector = self._projector(
            scope={
                "width": 12,
                "min_mass": 0.05,
                "min_peak": 0.8,
                "embedding": (0, 1),
                "unembedding": (1, 0),
            }
        )
        self.assertEqual(tuple_projector.scope["embedding"].dtype, np.dtype(np.float64))
        self.assertEqual(
            tuple_projector.scope["unembedding"].dtype, np.dtype(np.float64)
        )

    def test_existing_revision_hidden_context_validation(self):
        attempts = [
            ("revision", lambda: self._projector(model_name="other")),
            ("hidden", lambda: self._projector(hidden=[0.0, 1.0])),
            ("context", lambda: self._projector(context={})),
        ]
        for label, attempt in attempts:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    attempt()

    def test_no_mutation_of_head_rows_or_probs(self):
        head = self._head()
        head_snapshot = copy.deepcopy(head)
        rows_snapshot = {
            word: (inp.copy(), out.copy())
            for word, (inp, out) in self.rows.data.items()
        }
        probs = np.array(
            [[0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.4, 0.4, 0.2]], dtype=np.float64
        )
        probs_snapshot = probs.copy()
        self.mock_roles.return_value = probs

        projector = IntentProjection(head, Path("tiny-rev"))
        projector.features("alpha beta alpha")
        projector.score("alpha beta alpha")

        self.assertEqual(head, head_snapshot)
        self.assertIsInstance(head["intent"]["embedding"], list)
        self.assertIsInstance(head["intent"]["scope"]["embedding"], list)
        self.assertIsInstance(head["intent"]["scope"]["unembedding"], list)
        for word, (inp, out) in self.rows.data.items():
            expected_inp, expected_out = rows_snapshot[word]
            np.testing.assert_array_equal(inp, expected_inp)
            np.testing.assert_array_equal(out, expected_out)
        np.testing.assert_array_equal(probs, probs_snapshot)

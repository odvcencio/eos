"""Offline checks for the incremental Colab notebook and learner input boundary."""

import ast
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import sys
from types import SimpleNamespace
import zipfile

from addon import read_kit, write_inputs
from addon_examples import additional_test, custom, dates, expose_frozen, train_pairs, validate_id, SPLITS
from addon_kit import BANK, CORE, DOCS, make_kit
from audit_needle import audit
from calibrate_addon import augment, challenge, conservative_cut, partition, transfers, POSITIVE, NEGATIVE
from make_addon import ADDON_FILES, build
from make_notebook import source_zip
from run import adapters, causal_model, digest


class AddonTests(unittest.TestCase):
    def test_cutoff_and_negative_split(self):
        cut = conservative_cut([0.10, 0.80, 0.91], [False, True, True])
        self.assertTrue(0.1 < cut <= 0.8)
        cut = conservative_cut([0.82, 0.82, 0.92], [True, False, True])
        self.assertLessEqual(cut, 0.82)
        cut = conservative_cut([0.2, 0.3] + [0.9] * 199, [True, False] + [True] * 199)
        self.assertTrue(0.3 < cut <= 0.9)
        for v, t in [
            ([0.2], [False]),
            ([0.2, 1.1], [True, False]),
            ([0.2, 0.5], [True]),
            ([float("nan"), 0.5], [True, False]),
        ]:
            with self.assertRaises(ValueError):
                conservative_cut(v, t)
        values = ["Paris", "ｐＡＲＩＳ ", " other", "THIRD"]
        buckets = partition(values, (1, 1, 1))
        self.assertEqual(len(buckets), 3)
        with self.assertRaises(ValueError):
            partition(values, (1, 1, 2))

    def test_extra_phrasings_do_not_leak_dates(self):
        groups = {s: {t: [dict(question=t + "?", answer="A", tags=[t])] for t in CORE[:3]} for s in SPLITS}
        data = dates(groups, (95, 35, 60))
        train, neg = augment(data["train"], POSITIVE, NEGATIVE, 22, 41)
        self.assertTrue(all(not x["tags"] for x in neg))
        self.assertLessEqual({x["answer"] for x in train}, {x["answer"] for x in data["train"]})
        first = additional_test(data, groups, 25)
        other = transfers(data, groups, first, 18)
        last, missing = challenge(data, groups, first + other, 42)
        self.assertEqual(len(missing), 42)
        values = [
            re.search(r"\d{4}-\d\d-\d\d", x["answer"])[0]
            for part in [*data.values(), first, other, last]
            for x in part
        ]
        self.assertEqual(len(values), len(set(values)))

    def test_installed_needle_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "before", root / "after"
            for bank in (old, new):
                bank.mkdir()
                (bank / "base.mll").write_bytes(b"base")
                (bank / "x.needle").write_bytes(b"x")
            (new / "y.needle").write_bytes(b"y")
            cases = root / "cases.jsonl"
            cases.write_text(
                "".join(
                    json.dumps(
                        dict(question="q", context=c, tags=["x"], aliases=[], kind="capital", answer="a")
                    )
                    + "\n"
                    for c in ("a", "b", "a")
                )
            )
            decoded = []

            def fake(cli, bank, requests):
                results = []
                for req in requests:
                    probe = req.get("route_only", False)
                    if not probe:
                        decoded.append(req["context"])
                    changed = bank == new and req["context"] == "a"
                    results.append(
                        dict(
                            active=[dict(id="y" if changed else "x", weight=1.0)],
                            generated_tokens=int(not probe),
                            stop_reason="route_only" if probe else "eos_token",
                            answer="b" if changed else "a",
                        )
                    )
                return results

            with patch("audit_needle.query", new=fake):
                stats = audit("cpu", old, new, [cases])
                self.assertEqual(decoded, ["a", "a"])
                self.assertEqual(
                    stats["total"],
                    dict(n=2, changed_route=1, changed_answer=1, lost=1, gained=0, duplicate_prompts=1),
                )
                (new / "x.needle").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    audit("cpu", old, new, [cases])

    def test_extra_pairs_keep_the_original_test_fixed(self):
        groups = {
            s: {
                t: [dict(question=t + str(i) + "?", answer=str(i), tags=[t]) for i in range(10)]
                for t in CORE[:3]
            }
            for s in SPLITS
        }
        data = dates(groups, (100, 20, 25))
        snapshot = json.dumps(data)
        combined = train_pairs(data, groups, 9)
        self.assertEqual(combined[:100], data["train"])
        self.assertEqual(len(combined), 109)
        self.assertTrue(all(x["tags"] == ["dates", "ordering"] for x in combined[100:]))
        more = additional_test(data, groups, 30)
        self.assertEqual(more, additional_test(data, groups, 30))
        self.assertEqual(json.dumps(data), snapshot)

        def date_values(rows):
            return {re.search(r"\d{4}-\d\d-\d\d", ex["answer"])[0] for ex in rows}

        self.assertEqual(len(date_values(more)), 30)
        for split in SPLITS:
            self.assertFalse(date_values(data[split]) & date_values(more))
        self.assertTrue(date_values(combined[100:]) <= date_values(data["train"]))

    def test_activation_practice_uses_only_single_questions(self):
        bank = {
            "ordering": {"token_gate": {}},
            "calendar": {"token_gate": {}, "completion": "answer_suffix_v1"},
        }
        gate = SimpleNamespace(
            encode=lambda tok, rows: [x["question"] for x in rows],
            predict=lambda gates, features, c: ({}, {features: 1} if features in gates else {}),
        )
        items = [
            dict(question=q, tags=["dates"], context="", answer="same")
            for q in ("ordering", "calendar", "none")
        ]
        items.append(dict(items[0], tags=["dates", "geography"]))
        with patch.dict(sys.modules, {"gates": gate}):
            result = expose_frozen(items, bank, None)
        self.assertEqual(result, items + [{**items[0], "tags": ["dates", "ordering"]}])
        self.assertEqual(items[0]["tags"], ["dates"])

    def test_rehearsal_and_new_skill_stay_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            splits = {part: [{"which": "new-" + part}] for part in SPLITS}
            background = {part: [{"which": "previous-" + part}] for part in (*SPLITS, "instructions")}
            write_inputs(folder, splits, background)
            for name, part in (
                ("dev", "dev"),
                ("specialists", "train"),
                ("instructions", "instructions"),
                ("retention", "test"),
            ):
                self.assertEqual(json.loads((folder / (name + ".jsonl")).read_text()), background[part][0])
            for part in SPLITS:
                self.assertEqual(
                    json.loads((folder / ("addon_" + part + ".jsonl")).read_text()), splits[part][0]
                )

    def test_public_scripts(self):
        root = Path(__file__).resolve().parent
        names = set(ADDON_FILES)
        self.assertEqual(len(names), len(ADDON_FILES))
        zip_bytes = source_zip(root, ADDON_FILES)
        self.assertEqual(source_zip(root, ADDON_FILES[::-1]), zip_bytes)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            self.assertEqual(set(z.namelist()), names)
            for name in names:
                for node in ast.walk(ast.parse(z.read(name))):
                    if (
                        isinstance(node, ast.ImportFrom)
                        and node.module
                        and (root / (node.module + ".py")).is_file()
                    ):
                        self.assertIn(node.module + ".py", names)
        notebook = build(root)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                compile(code, cell["id"], "exec")
                if cell["id"] == "sources":
                    self.assertIn(hashlib.sha256(zip_bytes).hexdigest(), code)

    def test_dates_disjoint(self):
        groups = {s: {t: [dict(question=t + "?", answer="A", tags=[t])] for t in CORE[:3]} for s in SPLITS}
        data = dates(groups, (125, 30, 35))
        self.assertEqual(data, dates(groups, (125, 30, 35)))
        seen = set()
        for part, cases in data.items():
            for ex in cases:
                iso = date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", ex["answer"])[0])
                self.assertNotIn(iso, seen)
                seen.add(iso)
                self.assertIn("dates", ex["tags"])
                self.assertEqual(len(ex["answer"].split(" | ")), len(ex["tags"]))
                if part != "test":
                    self.assertNotIn("ordering", ex["tags"])
        self.assertEqual(sum("ordering" in x["tags"] for x in data["test"]), 7)

    def test_custom(self):
        rows = [dict(split=k, question=k + "?", answer=k) for k in SPLITS]
        bank = {
            "geography": {"token_gate": {}},
            "calendar": {"completion": "answer_suffix_v1", "token_gate": {}},
        }
        for name in ["geography", "choose", "base", "../a", "a:b", "Auto", "auto", "a" * 64]:
            with self.assertRaises(ValueError):
                validate_id(name, bank)
        with tempfile.TemporaryDirectory() as folder:

            def load(items, ctx=False):
                p = Path(folder) / "in.jsonl"
                p.write_text("".join(json.dumps(x) + "\n" for x in items))
                return custom(p, "new", bank, ctx)

            self.assertEqual(list(load(rows)), list(SPLITS))
            pair = dict(rows[2], partner="geography", answer="a | b")
            self.assertEqual(load([*rows[:2], pair])["test"][0]["tags"], ["geography", "new"])
            for change in (
                dict(question=" TRAIN? "),
                dict(answer=""),
                dict(context="<|user|>"),
                dict(partner="geography"),
                dict(partner=["geography"]),
                dict(split="other"),
                dict(partner="calendar", answer="a | b"),
                dict(private=True),
            ):
                with self.assertRaises(ValueError):
                    load([*rows[:2], {**rows[2], **change}])
            with self.assertRaises(ValueError):
                load(rows, True)
            with self.assertRaises(ValueError):
                load([{**r, "context": "same doc"} for r in rows], True)

    def test_kit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = "small_general"
            names = (
                list(causal_model(parent))
                + list(adapters("updated/adapters", CORE))
                + list(adapters("document_bank", DOCS))
                + list(adapters("records/adapters", ["reader"]))
            )
            for path in names:
                p = root / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(p.name.encode())
            key = hashlib.sha256()
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                key.update(bytes.fromhex(digest(root / parent / name)))
            for path in root.glob("**/needle_spec.json"):
                path.write_text(
                    json.dumps(dict(id=path.parent.name, base_model="sha256:" + key.hexdigest()))
                )
            (root / "manifest.json").write_text(json.dumps({n: digest(root / n) for n in names}))
            (root / "small_general" / "extra.txt").write_text("extra")
            out = root / "kit.zip"
            make_kit(root, out)
            bank, hashes = read_kit(out, root / "out")
            self.assertEqual(set(bank), set(BANK))
            self.assertEqual(len(hashes), 25)
            self.assertTrue(all("extra" not in p for p in hashes))
            (root / parent / "tokenizer.json").write_text("changed")
            with self.assertRaises(ValueError):
                make_kit(root, root / "bad.zip")
            (root / "manifest.json").write_text(json.dumps({n: digest(root / n) for n in names}))
            with self.assertRaises(ValueError):
                make_kit(root, root / "mismatched.zip")

"""Synthetic tests for the isolated, offline comparison."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import analyze_ollama_label_matching as analysis


class RulesTests(unittest.TestCase):
    def test_exact_and_normalized_turkish_labels(self):
        cases = [
            ("yaprak_sarma", "exact", "yaprak_sarma"),
            ("  YAprak__SARMA  ", "normalized", "yaprak_sarma"),
            ("KİSIR", "normalized", "kisir"),
            ("ÇİĞ-KÖFTE", "normalized", "cig_kofte"),
            ("Biber Dolma", "existing_alias", "biber_dolmasi"),
        ]
        for name, category, label in cases:
            with self.subTest(name=name):
                found = analysis.classify("proposal", "predicted", name, "baklava")
                self.assertEqual((found.category, found.label), (category, label))

    def test_semantic_aliases_are_exact_whole_phrases(self):
        for name, label in (
            ("Stuffed Grape Leaves", "yaprak_sarma"), ("Stuffed Vine Leaves", "yaprak_sarma"),
            ("Turkish Delight", "lokum"), ("Fried Anchovies", "hamsi"), ("Yaprak Dolması", "yaprak_sarma"),
        ):
            with self.subTest(name=name):
                proposed = analysis.classify("proposal", "predicted", name, "baklava")
                self.assertEqual((proposed.category, proposed.label), ("semantic_alias", label))
                self.assertIsNone(analysis.classify("production", "predicted", name, "baklava").label)
        self.assertEqual(analysis.classify("proposal", "predicted", "Kebab", "borek").label, "kebap")
        self.assertIsNone(analysis.classify("proposal", "predicted", "Kebab Wrap", "kebap").label)
        self.assertIsNone(analysis.classify("proposal", "predicted", "Stuffed Grape Leaves Salad", "yaprak_sarma").label)

    def test_generic_ambiguous_outside_and_unknown_labels_are_distinct(self):
        for name, category in (
            ("Dolma", "ambiguous"), ("köfte", "ambiguous"), ("stuffed peppers", "ambiguous"),
            ("Turkish Food", "generic"), ("Food", "generic"), ("Pepperoni Pizza", "outside"),
            ("Pide", "outside"), ("luhmacoon", "unmapped"),
        ):
            with self.subTest(name=name):
                found = analysis.classify("proposal", "predicted", name, "borek")
                self.assertEqual((found.category, found.label), (category, None))

    def test_multiple_foods_and_alternatives_are_rejected(self):
        for name in ("baklava, simit", "baklava ve simit", "Baklava and Simit", "baklava / simit"):
            self.assertEqual(analysis.classify("proposal", "predicted", name, "baklava").category, "multiple")
        for name in ("Baklava or Simit", "baklava ya da simit", "muhtemelen simit"):
            self.assertEqual(analysis.classify("proposal", "predicted", name, "baklava").category, "ambiguous")

    def test_status_and_invalid_values_are_distinguished(self):
        for status in ("not_food", "uncertain"):
            self.assertEqual(analysis.classify("proposal", status, None, "baklava").category, status)
        for status, name in (("error", None), ("predicted", None), ("predicted", "unknown"),
                             ("predicted", " `...` "), ("predicted", "baklava\n"), ("predicted", "a" * 101)):
            self.assertEqual(analysis.classify("proposal", status, name, "baklava").category, "invalid")

    def test_ood_dictionary_cannot_change_id_mapping(self):
        self.assertEqual(analysis.ood_prediction("predicted", "Pepperoni Pizza"), "pizza")
        self.assertIsNone(analysis.ood_prediction("predicted", "spaghetti"))
        with patch.dict(analysis.OOD_ALIASES, {"stuffed grape leaves": "pizza"}):
            answer = analysis.classify("proposal", "predicted", "Stuffed Grape Leaves", "baklava")
            self.assertEqual(answer.label, "yaprak_sarma")


class EvaluationTests(unittest.TestCase):
    def test_rejections_remain_in_total_denominator_and_match_ignores_truth(self):
        pairs = [
            ("ID", "yaprak_sarma", "yaprak_sarma", "predicted", "Stuffed Grape Leaves"),
            ("ID", "borek", "borek", "predicted", "Stuffed Grape Leaves"),
            ("ID", "biber_dolmasi", "biber_dolmasi", "predicted", "dolma"),
            ("OOD", "pizza", "borek", "predicted", "pepperoni pizza"),
            ("OOD", "lasagna", "borek", "predicted", "börek"),
            ("NON_FOOD", "non_food", "simit", "predicted", "Food"),
            ("NON_FOOD", "non_food", "simit", "not_food", None),
        ]
        results = analysis.analyze(pairs, "proposal")
        groups = results["by_kind"]
        self.assertEqual(groups["ID"]["overall_accuracy"], analysis.ratio(1, 3))
        self.assertEqual(groups["ID"]["accepted_accuracy"], analysis.ratio(1, 2))
        self.assertEqual(groups["ID"]["accepted_wrong"], analysis.ratio(1, 3))
        self.assertEqual(groups["ID"]["matched_25"], analysis.ratio(2, 3))
        self.assertEqual(groups["ID"]["disagreement"], analysis.ratio(1, 3))
        self.assertEqual(groups["OOD"]["matched_25"], analysis.ratio(1, 2))
        self.assertEqual(groups["OOD"]["ood_dictionary_accuracy"], analysis.ratio(1, 2))
        self.assertEqual(groups["NON_FOOD"]["raw_food"], analysis.ratio(1, 2))
        self.assertEqual(groups["NON_FOOD"]["not_food"], analysis.ratio(1, 2))
        self.assertEqual(results["total_agreement_accuracy"], analysis.ratio(1, 2))
        self.assertEqual(analysis.ratio(0, 0)["rate"], None)

    def test_freeze_precedes_any_index_access_and_tampering_is_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            path = root / "outputs/ollama_label_matching/frozen_rules.json"
            with patch.object(analysis, "OUTPUTS_DIR", root / "outputs"), patch.object(
                analysis, "load_indices"
            ) as load, patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(analysis.main(["evaluate"]), 1)
                self.assertEqual(analysis.main(["freeze"]), 0)
                snapshot = path.read_bytes()
                self.assertEqual(analysis.main(["freeze"]), 0)
                self.assertEqual(path.read_bytes(), snapshot)
                load.assert_not_called()
                path.write_bytes(b"tampered")
                self.assertEqual(analysis.main(["evaluate"]), 1)
                self.assertEqual(analysis.main(["freeze"]), 1)
                self.assertEqual(path.read_bytes(), b"tampered")
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()

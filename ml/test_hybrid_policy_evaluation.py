"""Synthetic tests of offline policy replay, selection and isolation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import evaluate_hybrid_policy as simulation
from collect_hybrid_calibration import EXPECTED_25_CLASSES, bytes_sha256, canonical_json, mobilenet_scores


def mobile(energy=4.0, confidence=0.9):
    return simulation.production.ValidatedMobileNetOutput("baklava", "Baklava", confidence, energy)


class ReplayTests(unittest.TestCase):
    def test_current_policy_matches_backend_status_label_and_confidence(self):
        cached = mobilenet_scores({label: 12.345678 if label == "baklava" else 0.0
                                   for label in EXPECTED_25_CLASSES})
        rebuilt = simulation.production_mobile(cached)
        self.assertEqual(rebuilt.energy_score, round(cached["energy_score"], 4))
        self.assertEqual(rebuilt.confidence, round(cached["top3"][0]["probability"], 4))
        current = simulation.Policy("current_hybrid")
        for name, branch in (
            ("Baklava", "S6_agreement"), ("Börek", "S7_disagreement"),
            ("dolma", "S8_generic"), ("sushi", "S9a_unlisted"),
        ):
            with self.subTest(name=name):
                actual = simulation.decide(current, rebuilt, 0.87, "predicted", name)
                expected = simulation.as_decision(simulation.production.reconcile_predictions(name, rebuilt), branch)
                self.assertEqual(actual, expected)

    def test_solo_modes_preserve_production_roles(self):
        self.assertEqual(simulation.decide(simulation.Policy("mobilenet_only"),
                                           mobile(), 0.8, "not_food", None).label, "baklava")
        ollama = simulation.decide(simulation.Policy("ollama_only"), mobile(), 0.8, "predicted", "sushi")
        self.assertEqual(ollama.label, "sushi")
        self.assertIsNone(ollama.confidence)

    def test_ood_gate_strict_boundary_and_specific_labels(self):
        policy = simulation.Policy("outside_id90", 4.0)
        self.assertEqual(simulation.decide(policy, mobile(3.9999), 0.9, "predicted", "sushi").label, "sushi")
        self.assertEqual(simulation.decide(policy, mobile(4.0), 0.9, "predicted", "sushi").status, "uncertain")
        for name in ("food", "dolma", "baklava and simit", "an unknown new dish"):
            with self.subTest(name=name):
                self.assertEqual(simulation.decide(policy, mobile(3.9), 0.99, "predicted", name).status, "uncertain")

    def test_confidence_and_energy_boundaries_preserve_disagreement(self):
        raw = simulation.Policy("raw_90", 4.0, "raw", 0.9)
        calibrated = simulation.Policy("calibrated_90", 4.0, "calibrated", 0.9)
        self.assertEqual(simulation.decide(raw, mobile(), 0.8999, "predicted", "tanımlı olmayan ad").label, "baklava")
        self.assertEqual(simulation.decide(calibrated, mobile(), 0.8999, "predicted", "tanımlı olmayan ad").status, "uncertain")
        self.assertEqual(simulation.decide(calibrated, mobile(), 0.9, "predicted", "tanımlı olmayan ad").label, "baklava")
        self.assertEqual(simulation.decide(raw, mobile(3.9999), 0.99, "predicted", "tanımlı olmayan ad").status, "uncertain")
        self.assertEqual(simulation.decide(raw, mobile(), 0.99, "predicted", "börek").branch, "disagreement")

    def test_not_food_invalid_and_errors_cannot_be_promoted(self):
        policy = simulation.Policy("raw_80", 4.0, "raw", 0.8)
        for status in ("not_food", "error", "uncertain"):
            with self.subTest(status=status):
                self.assertEqual(simulation.decide(policy, mobile(), 0.99, status, None).status, status)
        self.assertEqual(simulation.decide(policy, None, 0.99, "predicted", "baklava").status, "error")
        self.assertEqual(simulation.decide(policy, mobile(), 0.99, "predicted", "unknown").status, "error")


class EvaluationTests(unittest.TestCase):
    def test_metrics_penalize_unverified_and_keep_food_rejections_in_denominator(self):
        model = mobile()
        records = [
            simulation.Case("ID", "baklava", model, 0.9, "predicted", "baklava"),
            simulation.Case("ID", "baklava", model, 0.9, "uncertain", None),
            simulation.Case("near_ood", "lasagna", model, 0.9, "predicted", "lasagne"),
            simulation.Case("far_ood", "pizza", model, 0.9, "predicted", "yeni ad"),
            simulation.Case("NON_FOOD", "non_food", model, 0.9, "not_food", None),
        ]
        report = simulation.evaluate(records, simulation.Policy("ollama_only"))
        self.assertEqual(report["groups"]["ID"]["correct_food"], simulation.ratio(1, 2))
        self.assertEqual(report["groups"]["OOD"]["correct_food"], simulation.ratio(1, 2))
        self.assertEqual(report["overall"]["accepted_accuracy"], simulation.ratio(2, 3))
        self.assertEqual(report["overall"]["wrong_or_unverified"], simulation.ratio(1, 5))
        self.assertEqual(report["non_food_detected"], simulation.ratio(1, 1))
        self.assertEqual(report["unverified_names"], {"yeni ad": 1})

    @staticmethod
    def metric(correct, accepted, id_correct, ood_correct, false_accept=0):
        return {
            "non_food_false_accept": simulation.ratio(false_accept, 10),
            "overall": {"accepted_accuracy": simulation.ratio(correct, accepted), "counts": {"uncertain": 0}},
            "groups": {"ID": {"correct_food": simulation.ratio(id_correct, 10)},
                       "OOD": {"correct_food": simulation.ratio(ood_correct, 10)}},
        }

    def test_safety_target_tie_and_fallback_selection(self):
        rules = [simulation.Policy(name) for name in ("z", "b", "a", "unsafe")]
        scores = {
            "current_hybrid": self.metric(8, 9, 8, 0),
            "z": self.metric(10, 11, 6, 4),
            "b": self.metric(9, 10, 5, 4),
            "a": self.metric(9, 10, 5, 4),
            "unsafe": self.metric(20, 20, 10, 10, 1),
        }
        self.assertEqual(simulation.select_policy("dev_cal", rules, scores), (rules[0], True))
        self.assertEqual(simulation.select_policy("dev_cal", rules[1:], scores), (rules[2], True))
        scores["a"] = self.metric(8, 9, 6, 6)
        scores["b"] = self.metric(8, 10, 8, 8)
        self.assertEqual(simulation.select_policy("dev_cal", rules[1:], scores), (rules[2], False))
        with self.assertRaises(ValueError):
            simulation.select_policy("dev_val", rules, scores)

    def test_preregistration_and_selection_precede_split_reads(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve() / "outputs"
            frozen_path = root / "mobilenet_energy_ood/frozen_thresholds.json"
            frozen_path.parent.mkdir(parents=True)
            source = {"fit_split": "dev_cal", "temperature": 1.2, "cache_fingerprint": "a",
                      "thresholds": {"energy": dict.fromkeys(("id95", "id90", "id85", "id80", "balanced"), 4.0)}}
            frozen_path.write_bytes(canonical_json({"selection": source, "sha256": bytes_sha256(canonical_json(source))}))
            output = root / "hybrid_policy_offline"

            def loader(_cache, split, _samples, _temperature):
                self.assertTrue((output / "preregistered_policies.json").is_file())
                if split == "dev_val":
                    envelope = json.loads((output / "frozen_policy.json").read_bytes())
                    self.assertEqual(envelope["configuration"]["fit_split"], "dev_cal")
                return [simulation.Case("ID", "baklava", mobile(), 0.9, "predicted", "baklava")], {"mobilenet": "a"}

            with patch.object(simulation, "OUTPUTS_DIR", root), patch.object(
                simulation.matching, "require_frozen", return_value={"sha256": "label"}
            ), patch.object(simulation, "load_indices", return_value={"dev_cal": [], "dev_val": []}), patch.object(
                simulation, "load_cases", side_effect=loader
            ) as mock:
                result = simulation.run()
            self.assertTrue(result["target_met"])
            self.assertEqual([call.args[1] for call in mock.call_args_list], ["dev_cal", "dev_val"])


if __name__ == "__main__":
    unittest.main()

"""Synthetic checks for energy scoring, threshold isolation and cache integrity."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import calibrate_mobilenet_energy as analysis
from collect_hybrid_calibration import (
    EXPECTED_25_CLASSES, Sample, bytes_sha256, canonical_json, mobilenet_scores,
)


def dataset(split="dev_cal", permutation=None):
    groups = np.array(["ID", "ID", "ID", "near_ood", "far_ood", "NON_FOOD"])
    energy = np.array([9.0, 6.0, 6.0, 6.0, 2.0, 90.0])
    correct = np.array([True, False, True, False, False, False])
    order = np.arange(len(groups)) if permutation is None else permutation
    values = {name: (-energy if name == "entropy" else energy)[order] for name in analysis.SCORES}
    return analysis.DevelopmentScores(split, groups[order], correct[order], values)


class MetricTests(unittest.TestCase):
    def test_score_directions_and_temperature_do_not_change_energy(self):
        logits = np.array([[9.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        energy = np.array([9.01, 1.55])
        raw = analysis.compute_scores(logits, energy, 1.0)
        scaled = analysis.compute_scores(logits, energy, 1.5)
        for name in analysis.SCORES:
            values = analysis.orient(name, scaled[name])
            self.assertGreater(values[0], values[1])
        np.testing.assert_array_equal(raw["energy"], scaled["energy"])
        np.testing.assert_array_equal(raw["entropy"], scaled["entropy"])
        self.assertNotEqual(raw["calibrated_msp"][0], scaled["calibrated_msp"][0])

    def test_roc_pr_and_fpr95_match_hand_calculation_with_ties(self):
        result = analysis.separability(np.array([3.0, 1.0]), np.array([2.0, 1.0]))
        self.assertAlmostEqual(result["auroc"], 0.625)
        self.assertAlmostEqual(result["aupr_id"], 0.75)
        self.assertAlmostEqual(result["aupr_ood"], 7 / 12)
        self.assertEqual(result["fpr95"], analysis.fraction(2, 2))
        self.assertEqual(result["fpr95_id_acceptance"], analysis.fraction(2, 2))
        perfect = analysis.separability(np.array([4.0, 5.0]), np.array([0.0, 1.0]))
        self.assertEqual(perfect["auroc"], 1.0)
        self.assertEqual(perfect["fpr95"]["count"], 0)

    def test_deterministic_thresholds_and_grouped_equality(self):
        data = dataset()
        selected = analysis.choose_thresholds(data)
        self.assertEqual(selected, analysis.choose_thresholds(dataset(permutation=[5, 4, 2, 0, 3, 1])))
        self.assertEqual(selected["energy"]["id95"], 6.0)
        self.assertEqual(selected["entropy"]["id95"], -6.0)
        result = analysis.operating_point(data, "energy", 6.0)
        self.assertEqual(result["groups"]["ID"]["accept"], analysis.fraction(3, 3))
        self.assertEqual(result["groups"]["ID"]["classification_accuracy_accepted"], analysis.fraction(2, 3))
        self.assertEqual(result["groups"]["near_ood"]["accept"], analysis.fraction(1, 1))
        self.assertEqual(result["groups"]["far_ood"]["reject"], analysis.fraction(1, 1))
        self.assertEqual(result["groups"]["NON_FOOD"]["accept"], analysis.fraction(1, 1))
        self.assertEqual(analysis.operating_point(data, "entropy", -6.0)["groups"], result["groups"])

    def test_balanced_tie_prefers_more_id_and_then_stricter_bound(self):
        data = analysis.DevelopmentScores(
            "dev_cal", np.array(["ID", "ID", "near_ood", "far_ood"]), np.zeros(4, dtype=bool),
            {name: np.array([4., 2., 3., 1.]) for name in analysis.SCORES},
        )
        self.assertEqual(analysis.choose_thresholds(data)["energy"]["balanced"], 2.0)
        # ID [4, 4], OOD [3, 2] gives the best point exactly at the tied ID score.
        perfect = analysis.DevelopmentScores(
            data.split, data.groups, data.correct, {name: np.array([4., 4., 3., 2.]) for name in analysis.SCORES},
        )
        self.assertEqual(analysis.choose_thresholds(perfect)["energy"]["balanced"], 4.0)

    def test_validation_uses_unchanged_calibration_thresholds(self):
        cal = dataset()
        val = dataset("dev_val")
        val.values["energy"][:] -= 4
        choices = analysis.choose_thresholds(cal)
        with self.assertRaises(ValueError):
            analysis.choose_thresholds(val)
        with patch.object(analysis, "choose_thresholds", side_effect=AssertionError):
            result = analysis.evaluate(val, choices)
        self.assertEqual(result["energy"]["frozen_points"]["id95"]["threshold"], 6.0)
        self.assertEqual(result["energy"]["frozen_points"]["id95"]["groups"]["ID"]["accept"]["count"], 0)

    def test_invalid_threshold_and_backend_rounding_boundary(self):
        data = dataset()
        data.values["energy"][1] = 6.00001
        self.assertEqual(analysis.operating_point(data, "energy", 6.00001)["groups"]["ID"]["accept"]["count"], 2)
        rounded = analysis.operating_point(data, "energy", 6.00001, rounded_energy=True)
        self.assertEqual(rounded["groups"]["ID"]["accept"]["count"], 1)
        with self.assertRaises(ValueError):
            analysis.operating_point(data, "energy", float("nan"))


class CacheTests(unittest.TestCase):
    def test_manifest_is_frozen_before_validation_is_opened(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve() / "outputs"
            confidence = root / "mobilenet_temperature_scaling/results.json"
            confidence.parent.mkdir(parents=True)
            confidence.write_bytes(canonical_json({
                "temperature": 1.25, "fit_split": "dev_cal", "included_kind": "ID",
                "splits": {"dev_cal": {"before": {"count": 572}}},
                "source": {"config_fingerprint": "a" * 64},
            }))
            def fake_load(_cache, split, _samples, _temperature):
                manifest = root / "mobilenet_energy_ood/frozen_thresholds.json"
                if split == "dev_val":
                    self.assertTrue(manifest.is_file())
                groups = np.repeat(analysis.GROUPS, [572 if split == "dev_cal" else 573, 90, 210, 120])
                values = np.linspace(1, 20, len(groups))
                return analysis.DevelopmentScores(
                    split, groups, np.ones(len(groups), dtype=bool), dict.fromkeys(analysis.SCORES, values),
                ), "a" * 64
            with patch.object(analysis, "OUTPUTS_DIR", root), patch.object(
                analysis, "load_indices", return_value={"dev_cal": [], "dev_val": []}
            ), patch.object(analysis, "load_scores", side_effect=fake_load) as loader, patch(
                "sys.stdout", new_callable=io.StringIO
            ):
                self.assertEqual(analysis.main(), 0)
            self.assertEqual([call.args[1] for call in loader.call_args_list], ["dev_cal", "dev_val"])

    def test_missing_invalid_and_read_only_cache_records(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            config = {"model_id": "mobilenetv3_small_25class", "checkpoint_sha256": "a" * 64}
            fingerprint = bytes_sha256(canonical_json(config))
            cache = root / "dev_cal/mobilenet" / fingerprint
            cache.mkdir(parents=True)
            sample = Sample("record", "dev_cal", "ID", "asure", "f" * 64, "f" * 64)
            path = cache / f'{bytes_sha256(b"record")}.json'
            with self.assertRaises(ValueError):
                analysis.load_scores(root, "dev_cal", [sample], 1.2)
            body = {
                "identity": {
                    "record_id": "record", "split": "dev_cal", "kind": "ID", "expected_label": "asure",
                    "index_sha256": "f" * 64, "rgb_or_ood_sha256": "f" * 64, "engine": "mobilenet",
                    "config_fingerprint": fingerprint, "config": config, "image_sha256": "b" * 64,
                },
                "processed_sha256": "c" * 64,
                "result": {**mobilenet_scores(dict.fromkeys(EXPECTED_25_CLASSES, 0.0)), "duration_seconds": 1.0},
            }
            path.write_bytes(canonical_json({"record": body, "sha256": bytes_sha256(canonical_json(body))}))
            original = path.read_bytes()
            data, cache_id = analysis.load_scores(root, "dev_cal", [sample], 1.2)
            self.assertEqual(cache_id, fingerprint)
            self.assertAlmostEqual(data.values["energy"][0], np.log(25))
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(ValueError):
                analysis.load_scores(root, "dev_cal", [sample, sample], 1.2)
            broken = json.loads(original)
            broken["record"]["result"]["energy_score"] += 1
            broken["sha256"] = bytes_sha256(canonical_json(broken["record"]))
            path.write_bytes(canonical_json(broken))
            with self.assertRaises(ValueError):
                analysis.load_scores(root, "dev_cal", [sample], 1.2)


if __name__ == "__main__":
    unittest.main()

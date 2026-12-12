"""Synthetic tests that require no model, service or development data."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import calibrate_mobilenet_confidence as calibration
from collect_hybrid_calibration import (
    EXPECTED_25_CLASSES, Sample, bytes_sha256, canonical_json, mobilenet_scores,
)


def synthetic(split="dev_cal", labels=(0, 1)):
    return calibration.IDLogits(split, np.tile([math.log(4), 0.0, 0.0], (len(labels), 1)), np.array(labels))


class MetricTests(unittest.TestCase):
    def test_fit_matches_analytic_optimum_and_reduces_nll(self):
        data = synthetic()
        temperature = calibration.fit_temperature(data)
        self.assertTrue(math.isfinite(temperature) and temperature > 0)
        self.assertAlmostEqual(temperature, 2.0, places=11)
        scores = [calibration.evaluate(data, t)[0]["metrics"]["nll"] for t in (1.0, temperature, 3.0)]
        self.assertLess(scores[1], min(scores[0], scores[2]))

    def test_boundary_optima_and_invalid_temperatures_are_rejected(self):
        for labels in ((0, 0), (1, 2)):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                calibration.fit_temperature(synthetic(labels=labels))
        for temperature in (0, -1, math.inf, math.nan):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                calibration.evaluate(synthetic(), temperature)

    def test_large_logits_are_stable_and_all_class_ranks_are_preserved(self):
        data = calibration.IDLogits("dev_cal", np.array([
            [1e6, -1e6, -1e6, 0], [-1e6, -1e6, 0, 1e6], [0, 0, 0, 0],
        ]), np.array([1, 3, 0]))
        before, ranks = calibration.evaluate(data, 1.0)
        after, scaled_ranks = calibration.evaluate(data, 0.125)
        self.assertTrue(np.isfinite(list(after["metrics"].values())).all())
        self.assertGreater(after["metrics"]["nll"], 1e6)
        self.assertEqual(ranks[0].tolist(), [0, 3, 1, 2])
        np.testing.assert_array_equal(ranks, scaled_ranks)
        for key in ("top1_accuracy", "top3_accuracy", "macro_f1"):
            self.assertEqual(before["metrics"][key], after["metrics"][key])
        self.assertEqual(after["bins"][-1]["count"], 2)

    def test_metrics_and_bins_match_hand_computed_results(self):
        data = calibration.IDLogits("dev_cal", np.tile(np.log([0.75, 0.125, 0.125]), (2, 1)), np.array([0, 1]))
        result, _ = calibration.evaluate(data, 1.0)
        expected = {
            "top1_accuracy": 0.5, "top3_accuracy": 1.0, "macro_f1": 2 / 9,
            "nll": -(math.log(0.75) + math.log(0.125)) / 2, "brier": 0.71875,
            "ece": 0.25, "mean_confidence": 0.75, "accuracy_minus_confidence": -0.25,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(result["metrics"][key], value)
        bins = result["bins"]
        self.assertEqual(len(bins), 15)
        self.assertEqual(sum(item["count"] for item in bins), 2)
        self.assertEqual(bins[11]["count"], 2)
        self.assertAlmostEqual(bins[11]["mean_confidence"], 0.75)
        self.assertEqual(bins[11]["accuracy"], 0.5)
        self.assertIsNone(bins[0]["accuracy"])

    def test_validation_does_not_fit_and_results_are_reproducible(self):
        cal, val = synthetic(), synthetic("dev_val")
        first = calibration.compare(cal, val)
        with patch.object(calibration, "fit_temperature", wraps=calibration.fit_temperature) as fit:
            second = calibration.compare(cal, synthetic("dev_val", labels=(0, 0)))
            fit.assert_called_once_with(cal)
        self.assertEqual(first["temperature"], second["temperature"])
        self.assertEqual(first["splits"]["dev_cal"], second["splits"]["dev_cal"])
        self.assertNotEqual(first["splits"]["dev_val"], second["splits"]["dev_val"])
        self.assertEqual(canonical_json(first), canonical_json(calibration.compare(cal, val)))
        diagram = calibration.reliability_svg("dev_val", first["splits"]["dev_val"])
        self.assertEqual(ET.fromstring(diagram).tag, "{http://www.w3.org/2000/svg}svg")
        with self.assertRaises(ValueError):
            calibration.fit_temperature(val)
        with self.assertRaises(ValueError):
            calibration.compare(val, cal)


class CacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config = {"model_id": "mobilenetv3_small_25class", "checkpoint_sha256": "f" * 64}
        self.fingerprint = bytes_sha256(canonical_json(self.config))
        self.directory = self.root / "dev_cal" / "mobilenet" / self.fingerprint
        self.directory.mkdir(parents=True)
        self.sample = Sample("sample", "dev_cal", "ID", "asure", "a" * 64, "a" * 64)
        self.path = self.directory / f'{bytes_sha256(b"sample")}.json'
        self.body = {
            "identity": {
                "split": "dev_cal", "record_id": "sample", "kind": "ID",
                "expected_label": "asure", "index_sha256": "a" * 64, "rgb_or_ood_sha256": "a" * 64,
                "engine": "mobilenet", "config": self.config, "config_fingerprint": self.fingerprint,
                "image_sha256": "b" * 64,
            },
            "processed_sha256": "c" * 64,
            "result": {
                **mobilenet_scores(dict.fromkeys(EXPECTED_25_CLASSES, 0.0)), "duration_seconds": 1.0,
            },
        }

    def write(self):
        self.path.write_bytes(canonical_json({
            "record": self.body, "sha256": bytes_sha256(canonical_json(self.body)),
        }))

    def load(self, *samples):
        return calibration.load_id_logits(self.root, "dev_cal", list(samples))

    def test_missing_or_corrupt_json_is_rejected(self):
        for content in (None, b"{", b'{"record":{},"sha256":"corrupt"}'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                if content is not None:
                    self.path.write_bytes(content)
                self.load(self.sample)

    def test_resealed_invalid_provenance_or_model_output_is_rejected(self):
        cases = (
            ("identity", "split", "dev_val"), ("identity", "expected_label", "baklava"),
            ("identity", "index_sha256", "d" * 64), ("identity", "config_fingerprint", "a" * 64),
            ("result", "logits", {"asure": 0.0}), ("result", "status", "error"),
        )
        for section, field, value in cases:
            with self.subTest(section=section, field=field), patch.dict(self.body[section], {field: value}):
                self.write()
                with self.assertRaises(ValueError):
                    self.load(self.sample)

    def test_load_only_id_records_and_preserve_protected_files(self):
        self.write()
        non_id = [Sample(kind, "dev_cal", kind, "irrelevant", "", "") for kind in ("OOD", "NON_FOOD")]
        protected = [
            self.path,
            *(self.directory / f'{bytes_sha256(s.record_id.encode())}.json' for s in non_id),
            self.root / "checkpoint.pt",
        ]
        for path in protected[1:]:
            path.write_bytes(b"must not be read as a prediction")
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in protected}
        content, fingerprint, config = self.load(self.sample, *non_id)
        self.assertEqual(content.values.shape, (1, 25))
        self.assertEqual(content.labels.tolist(), [0])
        self.assertEqual(fingerprint, self.fingerprint)
        self.assertEqual(config, self.config)
        after = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in protected}
        self.assertEqual(before, after)
        with self.assertRaises(ValueError):
            self.load(self.sample, self.sample)
        with self.assertRaises(ValueError):
            calibration.load_id_logits(self.root, "dev_val", [self.sample])


if __name__ == "__main__":
    unittest.main()

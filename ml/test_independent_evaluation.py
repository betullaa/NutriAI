"""Held-out workflow tests. All source bytes and model results are synthetic."""

import asyncio
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

import evaluate_independent_test as evaluation
import collect_hybrid_calibration as collector


def sample(record_id="a", kind="ID", label="baklava"):
    raw = record_id.encode()
    digest = collector.bytes_sha256(raw)
    return evaluation.HeldOut(record_id, kind, label, record_id, digest, digest)


def mobile(top="baklava"):
    return {"duration_seconds": 0.1, **collector.mobilenet_scores({
        label: 3.0 if label == top else 0.0 for label in collector.EXPECTED_25_CLASSES
    })}


class IsolationTests(unittest.TestCase):
    def test_no_live_command_reads_without_approval(self):
        with patch.object(evaluation, "frozen_inputs") as facts, patch.object(evaluation, "Sources") as sources, patch(
            "sys.stderr", new_callable=io.StringIO
        ):
            for argv in (["prepare"], ["collect", "--model", "ollama"], ["evaluate"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    evaluation.main(argv)
        facts.assert_not_called()
        sources.assert_not_called()

    def test_exact_and_perceptual_collisions_and_test_duplicates(self):
        reference = {"dev": ("old", "ref", 0, 0)}
        held = {"a": ("raw-a", "old", 0, 0), "b": ("raw-b", "rgb-b", 1, 1),
                "c": ("raw-c", "rgb-b", 2**64 - 1, 2**64 - 1)}
        report = evaluation.overlap_report(reference, held)
        self.assertEqual(report["exact_collisions"], [["a", "dev"], ["c", "b"]])
        self.assertIn(["b", "dev", 1, 1], report["near_candidates"])
        self.assertNotIn(["a", "dev", 0, 0], report["near_candidates"])

    def test_archive_only_opens_evaluation_non_food(self):
        with io.BytesIO() as memory, ZipFile(memory, "w") as archive:
            for member in ("evaluation/non_food/0.jpg", "evaluation/food/0.jpg", "training/non_food/0.jpg"):
                archive.writestr(member, b"mock")
            for info in archive.infolist():
                if "/non_food/" in info.filename and info.filename.startswith("evaluation/"):
                    self.assertEqual(evaluation.bounded_member(archive, info), b"mock")
                else:
                    with self.assertRaises(ValueError), patch.object(archive, "open") as opened:
                        evaluation.bounded_member(archive, info)
                    opened.assert_not_called()

    def test_review_receipt_and_exact_collision_gate(self):
        with TemporaryDirectory() as temp, patch.object(evaluation, "COUNTS", {"ID": 1}):
            root = Path(temp).resolve()
            from dataclasses import asdict

            payload = {"protocol_sha256": "protocol", "source_hashes": {},
                       "rows": [asdict(sample())],
                       "audit": {"exact_collisions": [], "near_candidates": [["a", "ref", 1, 2]]}}
            receipt = evaluation.seal(root / "cohort.json", payload)
            with self.assertRaises(ValueError):
                evaluation.approved_rows(root, "protocol", None)
            self.assertEqual(evaluation.approved_rows(root, "protocol", receipt)[0], [sample()])
            payload["audit"]["exact_collisions"] = [["a", "ref"]]
            with patch.object(evaluation, "unseal", return_value=(payload, receipt)), self.assertRaises(ValueError):
                evaluation.approved_rows(root, "protocol", receipt)

    def test_backend_preprocessing_uses_valid_images_only(self):
        with io.BytesIO() as buffer:
            Image.new("RGB", (8, 6), "red").save(buffer, format="PNG")
            image = buffer.getvalue()
        self.assertTrue(evaluation.preprocess(image).startswith(b"\xff\xd8"))
        with self.assertRaises(OSError):
            evaluation.preprocess(b"not a photo")


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_repairs_failed_or_corrupt_records_without_extra_model_calls(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            rows = [sample("b"), sample("a")]
            cohort = "a" * 64
            config = {"test_mock": "mobilenet"}
            calls = []

            async def interrupted(raw):
                calls.append(raw)
                if raw == b"b":
                    raise asyncio.CancelledError()
                return mobile()

            async def success(raw):
                calls.append(raw)
                return mobile()

            def run(predict):
                return evaluation.collect_model(
                    root, rows, cohort, "mobilenet", config, lambda _kind, source: source.encode(),
                    lambda raw: raw, predict,
                )

            with self.assertRaises(asyncio.CancelledError):
                await run(interrupted)
            self.assertEqual(await run(success), {"reused": 1, "completed": 1, "failed": 0})
            directory = root / "predictions" / cohort / "mobilenet"
            stem = collector.bytes_sha256(b"a")
            file = directory / f"{stem}.json"
            self.assertNotIn("baklava", evaluation.unseal(file)[0]["identity"].values())
            file.write_bytes(b"{")

            async def failure(_raw):
                return {"status": "error"}

            self.assertEqual(await run(failure), {"reused": 1, "completed": 0, "failed": 1})
            self.assertTrue((directory / f"{stem}.error.json").is_file())
            self.assertEqual(await run(success), {"reused": 1, "completed": 1, "failed": 0})
            self.assertEqual(calls, [b"a", b"b", b"b", b"a"])
            with self.assertRaises(ValueError):
                evaluation.seal(directory / "configuration.json", {"different": "model"})

    async def test_changed_image_is_not_sent_to_predictor(self):
        with TemporaryDirectory() as temp:
            async def predict(_raw):
                self.fail("Prediction must be blocked.")
            summary = await evaluation.collect_model(
                Path(temp).resolve(), [sample()], "a" * 64, "ollama", {},
                lambda *_: b"changed", lambda raw: raw, predict,
            )
            self.assertEqual(summary["failed"], 1)


class MetricsTests(unittest.TestCase):
    def test_metric_counts_and_four_systems_are_deterministic(self):
        rows = [sample("a"), sample("b", label="borek"), sample("c", "NON_FOOD", "non_food")]
        predictions = {
            "mobilenet": {row.record_id: mobile() for row in rows},
            "ollama": {
                "a": {"status": "predicted", "label": "Baklava", "duration_seconds": 2.0},
                "b": {"status": "predicted", "label": "Börek", "duration_seconds": 4.0},
                "c": {"status": "not_food", "label": None, "duration_seconds": 1.0},
            },
        }
        report = evaluation.metrics_report(rows, predictions, 1.3)
        self.assertEqual(report, evaluation.metrics_report(rows[::-1], predictions, 1.3))
        self.assertEqual(tuple(report["systems"]), evaluation.SYSTEMS)
        self.assertEqual(report["mobilenet_multiclass"]["top1_correct_count"], 1)
        self.assertEqual(report["mobilenet_multiclass"]["top3_correct_count"], 1)
        self.assertAlmostEqual(report["mobilenet_multiclass"]["before"]["metrics"]["macro_f1"], (2 / 3) / 25)
        self.assertEqual(report["systems"]["mobilenet_only"]["non_food_false_accept"]["numerator"], 1)
        self.assertEqual(report["systems"]["ollama_only"]["id_correct"]["numerator"], 2)
        self.assertEqual(report["systems"]["raw_90"]["id_correct"], evaluation.hybrid.ratio(1, 2))
        self.assertEqual(report["systems"]["raw_90"]["pooled"]["uncertain"], evaluation.hybrid.ratio(1, 3))
        self.assertEqual(report["systems"]["raw_90"]["non_food_detected"], evaluation.hybrid.ratio(1, 1))
        self.assertEqual(report["model_seconds"]["ollama"]["ID"]["median"], 3.0)


if __name__ == "__main__":
    unittest.main()

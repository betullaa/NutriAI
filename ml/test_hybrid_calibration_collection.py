"""Synthetic tests for the development-only calibration collector."""

import asyncio
from contextlib import nullcontext
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import collect_hybrid_calibration as calibration


class IndexAndImageTests(unittest.TestCase):
    def test_cli_forwards_optional_positive_limit(self):
        command = ["collect", "--split", "dev_cal", "--model", "ollama"]
        with patch.object(calibration, "load_indices", return_value={"dev_cal": []}), patch.object(
            calibration, "run_collection", new_callable=AsyncMock, return_value={"failed": 0}
        ) as run, patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
            for flags, expected in (([], None), (["--limit", "5"], 5)):
                self.assertEqual(calibration.main(command + flags), 0)
                self.assertEqual(run.await_args.args[0].limit, expected)
            for invalid in ("0", "-1", "1.5"):
                with self.subTest(invalid=invalid), self.assertRaises(SystemExit) as exit_code:
                    calibration.main(command + ["--limit", invalid])
                self.assertEqual(exit_code.exception.code, 2)
            self.assertEqual(run.await_count, 2)

    def test_index_rejects_wrong_hash_schema_and_field_count(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "index.csv"
            for raw, columns, digest in (
                (b"id\na\n", ["id"], "0" * 64),
                (b"id\na\n", ["other"], None),
                (b"id,name\na\n", ["id", "name"], None),
                (b"id\na,b\n", ["id"], None),
            ):
                with self.subTest(raw=raw, columns=columns, digest=digest):
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        calibration.read_index(path, columns, digest or calibration.bytes_sha256(raw))

    def test_id_path_and_protected_source_overrides_are_rejected(self):
        row = dict(zip(calibration.OUTPUT_CSV_COLUMNS, [
            "tf25_eval:1145", "dev_cal", "ID", "id", "asure", "yunusserhat/TurkishFoods-25",
            "eval", "ml/data/clean_eval_25.csv", "1145", "", "a" * 64,
        ], strict=True))
        self.assertEqual(calibration.parse_sample(row, "dev_cal", False).index, 1145)
        for override in (
            {"source_split": "test"}, {"image_path": "leziznet_ood/a.jpg"},
            {"source_csv": "ml/data/test.csv"}, {"calibration_split": "dev_val"},
            {"original_index": "1146", "record_id": "tf25_eval:1146"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                calibration.parse_sample(row | override, "dev_cal", False)

    def test_paths_reject_traversal_absolute_and_windows_aliases(self):
        for relative in ("../test.arrow", "ood_images_25/../leziznet/a.png",
                         "/root/test.arrow", "C:/test.arrow", "x\\..\\test.arrow"):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                calibration.checked_path(Path.cwd(), relative)

    def test_backend_preprocessing_bytes_match(self):
        from PIL import Image
        from app.utils.image_processing import validate_and_process_image
        from prepare_non_food_dataset import legacy_compat_image_hash

        with Image.new("RGB", (32, 17), "purple") as image, io.BytesIO() as stream:
            exif = Image.Exif()
            exif[274] = 6
            image.save(stream, format="JPEG", exif=exif)
            raw = stream.getvalue()
        with Image.open(io.BytesIO(raw)) as image:
            digest = legacy_compat_image_hash(image)
        sample = calibration.Sample("id", "dev_cal", "ID", "asure", digest, digest)
        expected = validate_and_process_image(raw, "JPEG").processed_data
        self.assertTrue(expected)
        self.assertEqual(calibration.preprocess(sample, raw), expected)
        incorrect = calibration.Sample("id", "dev_cal", "ID", "asure", digest, "0" * 64)
        with self.assertRaisesRegex(ValueError, "RGB PNG"):
            calibration.preprocess(incorrect, raw)

    def test_local_image_with_changed_bytes_is_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "ood_images_25").mkdir()
            relative = "ood_images_25/synthetic.png"
            (root / relative).write_bytes(b"changed")
            sample = calibration.Sample("ood", "dev_val", "OOD", "pizza", "0" * 64, "0" * 64, relative)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                calibration.DevelopmentImages(root).read(sample)

    def test_image_loader_rejects_protected_and_cross_split_paths_before_open(self):
        images = calibration.DevelopmentImages(Path.cwd())
        cases = (
            ("test", "ID", ""),
            ("dev_cal", "ID", "hf_cache/turkish_foods-25-test.arrow"),
            ("dev_cal", "OOD", "leziznet_ood/image.png"),
            ("dev_cal", "NON_FOOD", "food5k_non_food/validation/image.jpg"),
        )
        for split, kind, path in cases:
            sample = calibration.Sample("synthetic", split, kind, "test", "0" * 64, "0" * 64, path)
            with self.subTest(path=path), patch.object(Path, "open") as open_file:
                with self.assertRaises(ValueError):
                    images.read(sample)
                open_file.assert_not_called()


class CacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name).resolve()
        self.calls = []
        self.raw = {"a": b"a", "b": b"b"}
        self.samples = [self.sample("b"), self.sample("a")]
        self.config = {"model_id": "mock", "checkpoint_sha256": "a" * 64, "preprocessing_version": "test"}

    @staticmethod
    def sample(record_id, split="dev_cal"):
        return calibration.Sample(record_id, split, "ID", "asure", "a" * 64, "a" * 64)

    async def predict(self, processed):
        self.calls.append(processed)
        return calibration.mobilenet_scores(dict.fromkeys(calibration.EXPECTED_25_CLASSES, 1.0))

    async def collect(self, *, samples=None, split="dev_cal", engine="mobilenet", config=None, predict=None,
                      limit=None):
        return await calibration.collect(
            self.samples if samples is None else samples,
            split, engine, self.config if config is None else config,
            self.output, lambda sample: self.raw[sample.record_id],
            lambda sample, raw: raw, predict or self.predict, limit=limit,
        )

    async def test_first_five_cached_records_are_reused_by_full_run(self):
        ids = "gebacfd"
        self.raw = {record_id: record_id.encode() for record_id in ids}
        self.samples = [self.sample(record_id) for record_id in ids]

        async def ollama(processed):
            self.calls.append(processed)
            return {"status": "predicted", "label": "Simit", "error": None}

        self.assertEqual(await self.collect(engine="ollama", predict=ollama, limit=5),
                         {"reused": 0, "completed": 5, "failed": 0})
        self.assertEqual(self.calls, [b"a", b"b", b"c", b"d", b"e"])
        self.assertEqual(await self.collect(engine="ollama", predict=ollama),
                         {"reused": 5, "completed": 2, "failed": 0})
        self.assertEqual(self.calls[-2:], [b"f", b"g"])
        self.assertEqual(len(list(self.output.glob("dev_cal/ollama/*"))), 1)
        self.assertEqual(await self.collect(engine="ollama", predict=ollama, limit=10),
                         {"reused": 7, "completed": 0, "failed": 0})

    async def test_interruption_keeps_completed_records_in_deterministic_order(self):
        async def interrupted(processed):
            if processed == b"b":
                raise asyncio.CancelledError
            return await self.predict(processed)

        with self.assertRaises(asyncio.CancelledError):
            await self.collect(predict=interrupted)
        self.assertEqual(self.calls, [b"a"])
        self.assertEqual(await self.collect(), {"reused": 1, "completed": 1, "failed": 0})
        self.assertEqual(self.calls, [b"a", b"b"])
        self.assertEqual((await self.collect())["reused"], 2)

    async def test_corrupt_and_incomplete_success_records_are_replaced(self):
        await self.collect()
        files = sorted(self.output.rglob("*.json"))
        files[0].write_bytes(b"{")
        envelope = json.loads(files[1].read_bytes())
        del envelope["record"]["result"]["logits"]
        envelope["sha256"] = calibration.bytes_sha256(calibration.canonical_json(envelope["record"]))
        files[1].write_bytes(calibration.canonical_json(envelope))
        self.assertEqual((await self.collect())["completed"], 2)
        self.assertEqual((await self.collect())["reused"], 2)

    async def test_missing_input_and_model_failures_are_retried(self):
        async def fail(_processed):
            return {"status": "predicted", "logits": {"asure": math.nan}}

        del self.raw["b"]
        self.assertEqual((await self.collect(predict=fail))["failed"], 2)
        self.assertEqual(len(list(self.output.rglob("*.error.json"))), 2)
        self.raw["b"] = b"b"
        self.assertEqual((await self.collect())["completed"], 2)

    async def test_fingerprint_split_model_and_image_invalidate_independently(self):
        await self.collect()
        self.raw["a"] = b"a changed"
        self.assertEqual((await self.collect())["completed"], 1)
        for config in (
            self.config | {"checkpoint_sha256": "c" * 64},
            self.config | {"preprocessing_version": "v2"},
        ):
            self.assertEqual((await self.collect(config=config))["completed"], 2)
        self.assertEqual((await self.collect(samples=[self.sample("a", "dev_val")], split="dev_val"))["completed"], 1)

        async def ollama(_processed):
            return {"status": "not_food", "label": None, "error": None}

        self.assertEqual((await self.collect(engine="ollama", predict=ollama))["completed"], 2)
        self.assertEqual((await self.collect(engine="ollama", predict=ollama))["reused"], 2)
        with self.assertRaises(ValueError):
            await self.collect(split="dev_val")

    async def test_failed_atomic_replace_leaves_old_record_readable(self):
        await self.collect()
        original = {path: path.read_bytes() for path in self.output.rglob("*.json")}
        self.raw["a"] = b"new bytes"
        with patch.object(calibration.os, "replace", side_effect=OSError), self.assertRaises(OSError):
            await self.collect()
        self.assertEqual({path: path.read_bytes() for path in self.output.rglob("*.json")}, original)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def test_mobilenet_adapter_preserves_checkpoint_class_order_and_raw_scores(self):
        names = calibration.EXPECTED_25_CLASSES[::-1]
        output = Mock(shape=(1, 25))
        output.__getitem__ = Mock(return_value=Mock(tolist=lambda: [1000.0, 999.0] + [997.0] * 23))
        classifier = SimpleNamespace(class_names=names, _prepare_tensor=Mock(return_value="tensor"),
                                     model=Mock(return_value=output))
        torch = SimpleNamespace(inference_mode=nullcontext)
        result = calibration.mobilenet_forward(classifier, b"processed", torch)
        classifier._prepare_tensor.assert_called_once_with(b"processed")
        classifier.model.assert_called_once_with("tensor")
        self.assertEqual(result["label"], names[0])
        self.assertEqual(len(result["logits"]), 25)
        self.assertEqual(result["logits"][names[0]], 1000.0)
        self.assertEqual(len(result["top3"]), 3)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)
        self.assertAlmostEqual(result["energy_score"], 1000 + math.log(1 + math.exp(-1) + 23 * math.exp(-3)))
        self.assertFalse(result["is_calibrated"])

    async def test_ollama_adapter_uses_backend_payload_and_rejects_changed_digest(self):
        import httpx
        from app.services.food_recognition import OLLAMA_MODEL, PROMPT

        digest = "a" * 64
        posts = []

        def reply(request):
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": OLLAMA_MODEL, "digest": digest}]})
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "mock"})
            self.assertEqual(request.url.path, "/api/generate")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], OLLAMA_MODEL)
            self.assertEqual(payload["prompt"], PROMPT)
            posts.append(payload)
            return httpx.Response(200, json={"response": '{"is_food": true, "food_name": "Simit"}'})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            config, predict = await calibration.create_ollama(client)
            self.assertEqual(config["model_digest"], digest)
            result = await predict(b"synthetic")
            self.assertEqual((result["status"], result["label"], result["error"]), ("predicted", "Simit", None))
            self.assertNotIn("confidence", result)
            digest = "b" * 64
            with self.assertRaisesRegex(ValueError, "digest"):
                await predict(b"synthetic")
        self.assertEqual(len(posts), 1)


if __name__ == "__main__":
    unittest.main()

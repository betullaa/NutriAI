"""Synthetic coverage for conservative cohort selection and isolated replay."""

import asyncio
from dataclasses import asdict
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import filter_independent_test as filtering
from test_independent_evaluation import mobile, sample


class FilterTests(unittest.TestCase):
    def setUp(self):
        rows = [sample(i) for i in ("a", "b", "c", "d", "e", "f", "g", "h")]
        rows += [sample("non_food", "NON_FOOD", "non_food")]
        self.source = {
            "protocol_sha256": "base", "source_hashes": {},
            "rows": [asdict(row) for row in rows],
            "audit": {
                "exact_collisions": [["a", "train:1"], ["c", "b"]],
                "near_candidates": [
                    ["d", "dev_cal:f5k_cal_1", 7, 8],
                    ["d", "food5k_non_food_staging.csv:f5k_cal_1:abc", 7, 8],
                    ["d", "food5k_non_food_staging.csv:f5k_cal_1:def", 7, 8],
                    ["e", "d", 9, 9], ["non_food", "e", 18, 8],
                    ["g", "h", 3, 1],
                ],
            },
        }

    def test_exact_near_components_cross_cohort_and_dedup(self):
        result = filtering.derive(self.source, "protocol", "source")
        self.assertEqual([r["record_id"] for r in result["rows"]], ["b", "f"])
        self.assertEqual(result["excluded_counts"], {"ID": 6, "NON_FOOD": 1})
        self.assertEqual(result["counts_after"], {"ID": 2})
        self.assertEqual(result["id_classes_before"], {"baklava": 8})
        self.assertEqual(result["id_classes_after"], {"baklava": 2})
        self.assertEqual((result["near_pairs_input"], result["near_pairs_unique"]), (6, 4))
        self.assertEqual(result["exclusions"]["c"]["reasons"], ["exact_test_duplicate"])
        self.assertEqual(result["exclusions"]["a"]["reasons"], ["exact_external"])
        self.assertEqual(result["exclusions"]["non_food"]["reasons"],
                         ["unresolved_near_external", "unresolved_near_within_test", "cross_cohort"])
        self.assertEqual(len(result["exclusions"]["d"]["near_candidates"][0]["source_refs"]), 3)

    def test_filter_is_invariant_to_record_and_edge_order(self):
        expected = filtering.derive(self.source, "protocol", "source")
        self.source["rows"].reverse()
        self.source["audit"]["exact_collisions"].reverse()
        self.source["audit"]["near_candidates"].reverse()
        self.assertEqual(filtering.derive(self.source, "protocol", "source"), expected)

    def test_corrupt_manifest_is_rejected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cohort.json"
            filtering.original.seal(path, self.source)
            path.write_bytes(path.read_bytes().replace(b'"base"', b'"fake"'))
            with self.assertRaises(ValueError):
                filtering.original.unseal(path)

    def test_live_command_requires_approval_before_opening_sources(self):
        with patch.object(filtering.original, "Sources") as sources, patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit):
                filtering.main(["collect", "--model", "mobilenet"])
        sources.assert_not_called()


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_is_isolated_from_unfiltered_cache(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            baseline = root / filtering.original.VERSION
            filtered = root / filtering.VERSION
            baseline.mkdir()
            (baseline / "untouched").write_bytes(b"original")
            cohort = "a" * 64
            rows = [sample("a"), sample("b")]
            calls = []

            async def predict(raw):
                calls.append(raw)
                if raw == b"b" and calls.count(raw) == 1:
                    raise asyncio.CancelledError
                return mobile()

            async def run(path):
                return await filtering.original.collect_model(
                    path, rows, cohort, "mobilenet", {"synthetic": True},
                    lambda _, locator: locator.encode(), lambda raw: raw, predict,
                )

            with self.assertRaises(asyncio.CancelledError):
                await run(filtered)
            self.assertEqual(await run(filtered), {"completed": 1, "failed": 0, "reused": 1})
            self.assertEqual(calls, [b"a", b"b", b"b"])
            self.assertFalse((baseline / "predictions").exists())
            self.assertEqual((baseline / "untouched").read_bytes(), b"original")
            self.assertEqual(len(list((filtered / "predictions" / cohort / "mobilenet").glob("*.json"))), 3)


if __name__ == "__main__":
    unittest.main()

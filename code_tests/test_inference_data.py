"""Check inference release bindings without downloading questions or weights."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.canary.data import read_jsonl, sha256
from tools.canary.inference_data import CONFIG, freeze, prepare
from tools.canary.release_io import object_sha


class InferenceDataTests(unittest.TestCase):
    def test_frozen_metadata(self):
        defaults = json.loads((CONFIG / "benchmark_default.json").read_text())
        manifest = CONFIG / "balanced20_v1.json"
        self.assertEqual(sha256(manifest), defaults["release_sha256"])
        ids = json.loads((CONFIG / "inference_validation_ids.json").read_text())
        self.assertEqual(set(ids), {"gsm8k", "bbh", "humanevalplus", "gpqa"})
        for task, keys in ids.items():
            self.assertEqual(len(keys), defaults["counts"][task]["validation"])
            self.assertEqual(len(keys), len(set(keys)))

    def test_validation_order_and_test_identity(self):
        rule = dict(source_dataset="gsm8k", source_split="calibration", domain="math")
        rows = [dict(id=x, heldout_id=x) for x in ("first", "second")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            freeze("gsm8k", rows, [dict(id="test", heldout_id="test")],
                   ["second", "first"], rule, root)
            directory = root / "tasks/gsm8k"
            dev = list(read_jsonl(directory / "validation.jsonl"))
            self.assertEqual([r["source_id"] for r in dev], ["second", "first"])
            test = next(read_jsonl(directory / "test.jsonl"))
            self.assertEqual(test["id"], object_sha(["gsm8k", "test", "test"])[:24])

    def test_reject_changed_split_before_download(self):
        with tempfile.TemporaryDirectory() as tmp, patch("tools.canary.inference_data.fetch") as fetch:
            work = Path(tmp)
            path = work / "development/tasks/bbh/test.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("incompatible\n")
            with self.assertRaisesRegex(ValueError, "differs from balanced20_v1"):
                prepare(work)
            fetch.assert_not_called()
            self.assertEqual(path.read_text(), "incompatible\n")

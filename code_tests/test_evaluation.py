"""Regression tests for standalone data verification and scoring."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import evaluation


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(
            dataset="gsm8k",
            benchmark_root=self.root,
            gold_dir=None,
            output=self.root / "sample.jsonl",
            grading_env=self.root,
            limit=1,
        )

    def test_verify_both_full_splits_before_limit(self):
        counts = {"gsm8k": {"validation": 1, "test": 2}}
        files = {}
        for split, count in counts["gsm8k"].items():
            key = f"tasks/gsm8k/{split}.jsonl"
            path = self.root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "".join(
                    json.dumps({"id": f"{split}-{i}", "task": "gsm8k"}) + "\n"
                    for i in range(count)
                )
            )
            files[key] = evaluation.sha(path)
        manifest = self.root / "release.json"
        manifest.write_text(json.dumps({"files": files, "counts": counts}))
        with patch.object(
            evaluation,
            "DATA",
            dict(counts=counts, release_sha256=evaluation.sha(manifest)),
        ):
            validation, test = evaluation.inputs(self.args)
            self.assertEqual((len(validation), len(test)), (1, 1))
            for key in files:
                path = self.root / key
                original = path.read_text()
                path.write_text(original + "\n")
                with self.assertRaisesRegex(ValueError, "input hash mismatch"):
                    evaluation.inputs(self.args)
                path.write_text(original)
            manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "release hash mismatch"):
                evaluation.inputs(self.args)

    def test_gsm8k_policy_and_output_provenance(self):
        row = dict(id="a", task="gsm8k", verifier={"answer": "#### 42"})
        record = dict(id="a", output="</think>\n#### 42", finish_reason="stop")
        score = evaluation.grade(self.args, [row], [record])
        self.assertEqual(score["accuracy"], 1)
        receipt = json.loads(Path(str(self.args.output) + ".grades.jsonl").read_text())
        self.assertNotIn("gold", receipt["grade"])
        self.assertEqual(receipt["id"], "a")
        with self.assertRaisesRegex(ValueError, "Mismatched example ID"):
            evaluation.grade(self.args, [row], [dict(record, id="b")])

    def test_code_assets_stay_under_gold_root(self):
        gold = self.root / "gold"
        gold.mkdir()
        (gold / "escape").symlink_to(self.root)
        for name in ("../x", "/x", "escape/x"):
            with self.assertRaises(ValueError):
                evaluation.code_gold(gold, {"verifier": {"gold_file": name}})


if __name__ == "__main__":
    unittest.main()

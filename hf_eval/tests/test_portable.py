"""CPU-only checks for portable input preparation and grade provenance."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)

    def invoke(self, arguments):
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate.main(arguments)

    def test_prepare_all_task_configs_without_models(self):
        for task in evaluate.TASKS:
            source = self.work / (task + ".jsonl")
            verifier = {"answer": "1"}
            extra = []
            if task in ("humanevalplus", "livecodebench"):
                gold = self.work / (task + "-gold.json")
                gold.write_text("{}\n")
                verifier = {"gold_file": gold.name}
                extra = ["--gold-dir", str(self.work)]
            source.write_text(json.dumps(dict(id="sample", task=task, problem="Example prompt", verifier=verifier)) + "\n")
            study = self.work / task
            self.invoke(["prepare", "--task", task, "--policy", "random", "--input-jsonl", str(source),
                         "--study", str(study), "--small", str(self.work / "small"),
                         "--large", str(self.work / "large")] + extra)
            plan = evaluate.read(study / "plan.json")
            self.assertEqual(plan["inference_batch"], 4)
            self.assertEqual(plan["shard_ids"][0], ["sample"])
            self.assertEqual(evaluate.sha(source), evaluate.sha(study / "input" / task / "test.jsonl"))
            self.assertIsNone(plan["checkpoint_sha256"])

    def test_code_grade_report_and_resume_preserve_generation_hash(self):
        task = "humanevalplus"
        source = self.work / "input.jsonl"
        gold = self.work / "gold.json"
        gold.write_text("{}\n")
        source.write_text(json.dumps(dict(id="sample", task=task, problem="Example prompt",
                                         verifier=dict(gold_file=gold.name))) + "\n")
        study = self.work / "run"
        common = ["--task", task, "--policy", "random", "--study", str(study)]
        self.invoke(["prepare"] + common + ["--input-jsonl", str(source), "--gold-dir", str(self.work),
                     "--small", str(self.work / "small"), "--large", str(self.work / "large")])
        plan = evaluate.read(study / "plan.json")
        from comb_jellies.fixed_slots import execution_for
        path = study / f"artifacts/evaluation/{task}/random-42/shard-00/sample.json"
        record = dict(id="sample", task=task, policy="random", seed=42, threshold=None,
                      num_tokens=1, llm_choices=0, output_token_ids=[1], actions=[1], scores=[],
                      agreement_check=False, uses_gold=False, prompt_tokens=1, output="example",
                      finish_reason="stop", compute={"large_forward_calls": 0},
                      contract=plan["contract"], calibration_sha256=None, checkpoint_sha256=None,
                      inference_execution=execution_for(plan), shard=0)
        evaluate.save(path, record)
        from scripts import stratos_grading
        with patch.object(stratos_grading, "grade_row", return_value={"status": "correct"}) as grader:
            self.invoke(["grade"] + common)
            self.invoke(["report"] + common)
            self.invoke(["grade"] + common)
            self.assertEqual(grader.call_count, 1)
        receipt = evaluate.read(study / f"artifacts/grades/{task}/sample.json")
        self.assertEqual(receipt["generation_sha256"], evaluate.sha(path))
        self.assertNotEqual(receipt["generation_sha256"], evaluate.sha(gold))
        result = evaluate.read(study / "report.json")["results"][task]["random"]
        self.assertEqual(result["mean_llm_choices"], 0)
        self.assertEqual(result["score"], 1)

    def test_baseline_entry_points(self):
        for name in ("random.py", "entropy.py"):
            result = subprocess.run([sys.executable, str(ROOT.parent / "baseline" / name), "verify"],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout)["status"], "verified")


if __name__ == "__main__":
    unittest.main()

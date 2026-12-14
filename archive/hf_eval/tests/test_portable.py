"""CPU-only checks for portable input preparation and grade provenance."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import shutil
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
            result = subprocess.run([sys.executable, str(ROOT.parents[1] / "baseline" / name), "verify"],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout)["status"], "verified")

    def router_fixture(self):
        assets = self.work / "package/hf_eval"
        shutil.copytree(ROOT / "configs", assets / "configs")
        (assets / "code").symlink_to(ROOT / "code", target_is_directory=True)
        checkpoints = assets.parent / "checkpoints"
        checkpoints.mkdir()
        registry = []
        for router in evaluate.ROUTERS:
            path = checkpoints / (router + ".pt")
            path.write_bytes(router.encode())
            registry.append(dict(name=router, file=path.name, sha256=evaluate.sha(path)))
        evaluate.save(checkpoints / "routers.json", {"routers": registry})
        return assets, checkpoints

    def router_arguments(self, assets, task, run):
        source = self.work / (run + ".jsonl")
        source.write_text(json.dumps(dict(id="sample", task=task, problem="Example prompt",
                                         verifier={"answer": "1"})) + "\n")
        return ["prepare", "--assets", str(assets), "--task", task,
                "--input-jsonl", str(source), "--study", str(self.work / run),
                "--small", str(self.work / "small"), "--large", str(self.work / "large")]

    def test_router_checkpoint_and_threshold_selection(self):
        assets, checkpoints = self.router_fixture()
        thresholds = evaluate.reference_thresholds(assets)
        for router in evaluate.ROUTERS:
            extra = [] if thresholds[router]["math500"] is not None else ["--threshold", "0.5"]
            self.invoke(self.router_arguments(assets, "math500", router) + ["--router", router] + extra)
            study = self.work / router
            plan = evaluate.read(study / "plan.json")
            cal = evaluate.read(study / "calibration/math500/r2r/result.json")
            self.assertEqual(plan["router_name"], router)
            self.assertEqual(plan["checkpoint_sha256"], evaluate.sha(checkpoints / (router + ".pt")))
            self.assertEqual(cal["threshold"], thresholds[router]["math500"] if not extra else 0.5)
            self.assertEqual(cal["threshold_source"], "registered_reference" if not extra else "explicit")
        arguments = self.router_arguments(assets, "math500", "wrong-checkpoint")
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.invoke(arguments + ["--router", "stratos_standardized", "--threshold", "0.5",
                                     "--checkpoint", str(checkpoints / "stratos_unstandardized.pt")])
        with self.assertRaisesRegex(ValueError, "differs from the router"):
            self.invoke(["report", "--assets", str(assets), "--task", "math500",
                         "--study", str(self.work / "native_three_standardized"),
                         "--router", "stratos_standardized"])

    def test_missing_reference_threshold_requires_explicit_choice(self):
        assets, _ = self.router_fixture()
        for router in ("native_three_standardized", "native_three_unstandardized"):
            args = self.router_arguments(assets, "zebralogic", router)
            with self.assertRaisesRegex(ValueError, "No reference threshold"):
                self.invoke(args + ["--router", router])
            self.invoke(args + ["--router", router, "--threshold", "0.61"])
            cal = evaluate.read(self.work / router / "calibration/zebralogic/r2r/result.json")
            self.assertEqual(cal["threshold"], 0.61)
            self.assertEqual(cal["threshold_source"], "explicit")
        args = self.router_arguments(assets, "zebralogic", "fresh-calibration")
        calibration = self.work / "calibration.jsonl"
        calibration.write_text(json.dumps(dict(id="calibration", task="zebralogic", problem="Calibration prompt")) + "\n")
        self.invoke(args + ["--router", "native_three_standardized", "--recalibrate",
                            "--calibration-jsonl", str(calibration)])
        self.assertFalse((self.work / "fresh-calibration/calibration/zebralogic/r2r/result.json").exists())


if __name__ == "__main__":
    unittest.main()

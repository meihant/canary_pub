"""Evaluate a registered router on user-supplied benchmark inputs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
VENDOR = REPO / "tools/grading/third_party"
TASKS = ("math500", "aime2026", "gsm8k", "livecodebench", "humanevalplus",
         "gpqa", "mmlu_pro", "bbh", "ifeval", "zebralogic")
ROUTERS = tuple(entry["name"] for entry in json.loads(
    (REPO / "checkpoints/routers.json").read_text())["routers"])
DEFAULT_ROUTER = "stratos_standardized"


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")
    temporary.replace(path)


def verify_assets(root, task=None):
    manifest = read(root / "configs/tasks.json")
    for name in ([task] if task else TASKS):
        config = manifest["tasks"][name]
        if config["inference_batch"] != 4 or config["shards"] < 1:
            raise ValueError(f"Invalid execution configuration: {name}")
        if config["contract"]["decoder"]["context_window"] != 32768:
            raise ValueError(f"Invalid context configuration: {name}")
    return manifest


def checkpoints(root):
    return (REPO if root == HERE else root.parent) / "checkpoints"


def router_registry(root):
    entries = read(checkpoints(root) / "routers.json")["routers"]
    registry = {entry["name"]: entry for entry in entries}
    if len(entries) != len(registry) or set(registry) != set(ROUTERS):
        raise ValueError("Checkpoint registry must contain the registered routers without duplicates")
    for name, entry in registry.items():
        if Path(entry["file"]).name != entry["file"]:
            raise ValueError(f"Checkpoint registry path is not a filename: {name}")
        if len(entry["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in entry["sha256"]):
            raise ValueError(f"Invalid registered checkpoint hash: {name}")
    return registry


def reference_thresholds(root):
    thresholds = read(root / "configs/router_thresholds.json")["reference_thresholds"]
    if set(thresholds) != set(ROUTERS):
        raise ValueError("Threshold configuration does not match the supported routers")
    for name, tasks in thresholds.items():
        if set(tasks) != set(TASKS):
            raise ValueError(f"Threshold configuration does not cover all tasks: {name}")
        if any(value is not None and not math.isfinite(value) for value in tasks.values()):
            raise ValueError(f"Nonfinite reference threshold: {name}")
    return thresholds


def load_code(root, config):
    code = root / "code" / config["code_version"]
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(VENDOR / "ifeval"))
    return code


def prepare(args, root, manifest, config, code):
    from default_data import apply_defaults
    benchmark_release = apply_defaults(args)
    study = args.study.resolve()
    if (study / "plan.json").exists():
        raise FileExistsError("Use a new study directory; existing plans are immutable")
    if not args.small or not args.large:
        raise ValueError("Set --small and --large, or CANARY_SMALL_MODEL/CANARY_LARGE_MODEL")
    if args.input_jsonl is None:
        raise ValueError("--input-jsonl is required; benchmark data are not distributed")
    original = config
    keys = ("contract", "inference_execution", "inference_batch", "shards", "target",
            "tolerance", "calibration_method", "calibration_ratio_metric",
            "calibration_questions", "calibration_verifications")
    plan = {key: copy.deepcopy(original[key]) for key in keys}
    plan["contract"]["decoder"].update(
        small=str(Path(args.small).expanduser().resolve()),
        large=str(Path(args.large).expanduser().resolve()))
    plan["benchmark_release"] = benchmark_release
    policy = args.policy
    reference = None
    checkpoint = None
    if policy == "r2r":
        router = args.router or DEFAULT_ROUTER
        entry = router_registry(root)[router]
        reference = reference_thresholds(root)[router].get(args.task)
        if reference is None and args.threshold is None and not args.recalibrate:
            raise ValueError(f"No reference threshold for {router}/{args.task}; use --recalibrate or --threshold")
        checkpoint = (args.checkpoint if args.checkpoint is not None
                      else checkpoints(root) / entry["file"]).expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError(f"Checkpoint not found: {checkpoint}")
        if sha(checkpoint) != entry["sha256"]:
            raise ValueError(f"Checkpoint does not belong to --router {router}; its SHA256 differs from the registry")
        plan.update(router_name=router, checkpoint_sha256=entry["sha256"],
                    router_registry_sha256=sha(checkpoints(root) / "routers.json"),
                    router_thresholds_sha256=sha(root / "configs/router_thresholds.json"))
    else:
        plan["checkpoint_sha256"] = None
    plan.update(tasks=[args.task], variants=[[policy, 42]],
                code_snapshot=str(code), large_storage=str(study / "artifacts"),
                random_probability=0.15, random_seeds=[42],
                initial_thresholds={"r2r": reference if reference is not None else 0.5, "hard_entropy": 1.0},
                calibration_jobs=[[args.task, policy]], baseline_jobs=[],
                route_jobs=[[args.task, policy, 42, i] for i in range(plan["shards"])],
                configuration_sha256=sha(root / "configs/tasks.json"), artifact_sha256={},
                report_note="User-supplied benchmark inputs; ordered modulo-shard assignment.")
    test_rows = rows(args.input_jsonl)
    if not test_rows:
        raise ValueError("Input JSONL is empty")
    identifiers = set()
    for row in test_rows:
        identifier = row.get("id")
        if (not isinstance(identifier, str) or not identifier or identifier in identifiers
                or "/" in identifier or "\\" in identifier or identifier in (".", "..")):
            raise ValueError("Each input needs a unique, safe filename-compatible string id")
        identifiers.add(identifier)
        if row.get("task") != args.task or not isinstance(row.get("problem"), str) or "verifier" not in row:
            raise ValueError("Inputs need matching task, problem text, and a task-specific verifier")
    if (policy == "hard_entropy" and args.threshold is None or args.recalibrate) and args.calibration_jsonl is None:
        raise ValueError("--calibration-jsonl is required for calibration")
    if args.task in ("humanevalplus", "livecodebench"):
        if args.gold_dir is None:
            raise ValueError("--gold-dir is required for executable code-test assets")
        plan["gold_dir"] = str(args.gold_dir.expanduser().resolve())
        plan["gold_sha256"] = {}
        for row in test_rows:
            path = code_gold(plan, row)
            digest = sha(path)
            expected = row["verifier"].get("gold_sha256")
            if expected is not None and expected != digest:
                raise ValueError(f"Input gold hash mismatch: {row['id']}")
            plan["gold_sha256"][row["id"]] = digest
    for split in ("test", "calibration"):
        destination = study / "input" / args.task / (split + ".jsonl")
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = args.input_jsonl if split == "test" else args.calibration_jsonl
        if source is None:
            destination.write_text("")
        else:
            shutil.copy2(source, destination)
        plan["artifact_sha256"][str(destination)] = sha(destination)
    (study / "artifacts").mkdir(exist_ok=True)
    if policy == "r2r":
        target = study / "artifacts/d_head.pt"
        shutil.copy2(checkpoint, target)
        plan["artifact_sha256"][str(target)] = plan["checkpoint_sha256"]
    from comb_jellies.fixed_slots import execution_for
    if (policy == "r2r" and not args.recalibrate) or args.threshold is not None:
        calibration = dict(contract=plan["contract"], task=args.task, policy=policy,
                           inference_execution=execution_for(plan),
                           input_sha256=sha(study / "input" / args.task / "calibration.jsonl"),
                           checkpoint_sha256=plan["checkpoint_sha256"], uses_gold=False,
                           target=plan["target"], threshold=args.threshold if args.threshold is not None else reference,
                           threshold_source="explicit" if args.threshold is not None else "registered_reference",
                           method="explicit_fixed_threshold", calibration_complete=False,
                           acceptance="fixed_reference_threshold_not_calibrated_on_this_input", questions=0)
        save(study / "calibration" / args.task / policy / "result.json", calibration)
    plan["shard_ids"] = [[r["id"] for r in test_rows[i::plan["shards"]]] for i in range(plan["shards"])]
    save(study / "plan.json", plan)
    print(json.dumps(dict(status="prepared", study=str(study), task=args.task,
                          policy=policy, questions=len(test_rows), shards=plan["shards"],
                          router=plan.get("router_name"),
                          calibration_required=(policy == "hard_entropy" and args.threshold is None) or args.recalibrate)))


def verified_plan(args, config):
    plan = read(args.study / "plan.json")
    if plan["tasks"] != [args.task] or plan["variants"] != [[args.policy, 42]]:
        raise ValueError("Task or policy differs from this study's frozen plan")
    if plan["configuration_sha256"] != sha(args.assets.expanduser().resolve() / "configs/tasks.json"):
        raise ValueError("Task configuration changed since prepare")
    if args.policy == "r2r":
        root = args.assets.expanduser().resolve()
        router = plan["router_name"]
        if args.router is not None and args.router != router:
            raise ValueError("--router differs from the router recorded by prepare")
        entry = router_registry(root)[router]
        if plan["checkpoint_sha256"] != entry["sha256"]:
            raise ValueError("Run checkpoint does not belong to its registered router")
        if args.checkpoint is not None and sha(args.checkpoint.expanduser().resolve()) != entry["sha256"]:
            raise ValueError("Checkpoint override does not belong to the router recorded by prepare")
        if plan["router_registry_sha256"] != sha(checkpoints(root) / "routers.json"):
            raise ValueError("Checkpoint registry changed since prepare")
        if plan["router_thresholds_sha256"] != sha(root / "configs/router_thresholds.json"):
            raise ValueError("Reference threshold configuration changed since prepare")
    for key in ("inference_execution", "inference_batch", "shards", "target"):
        if plan[key] != config[key]:
            raise ValueError(f"Execution configuration changed: {key}")
    for path, digest in plan["artifact_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Changed study artifact: {path}")
    return plan


def code_gold(plan, row):
    relative = Path(row["verifier"]["gold_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("verifier.gold_file must be relative to --gold-dir")
    root = Path(plan["gold_dir"]).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Code-test asset escapes --gold-dir")
    return path


def generated_rows(args, plan, index=None):
    from scripts.cross_task_pilot import validate, threshold_for
    from comb_jellies.fixed_slots import execution_for
    threshold, calibration_sha = threshold_for(args.study, plan, args.task, args.policy)
    expected = rows(args.study / "input" / args.task / "test.jsonl")
    for number, row in enumerate(expected):
        shard = number % plan["shards"]
        if index is not None and shard != index:
            continue
        path = args.study / f"artifacts/evaluation/{args.task}/{args.policy}-42/shard-{shard:02d}/{row['id']}.json"
        record = read(path)
        validate(record, plan["contract"])
        checks = dict(id=row["id"], task=args.task, policy=args.policy, seed=42,
                      contract=plan["contract"], threshold=threshold,
                      calibration_sha256=calibration_sha, checkpoint_sha256=plan["checkpoint_sha256"],
                      inference_execution=execution_for(plan), shard=shard)
        for key, value in checks.items():
            if record.get(key) != value:
                raise ValueError(f"Generation metadata mismatch: {path}: {key}")
        yield row, record, path


def grade(args, root, plan):
    if args.task == "harmbench":
        if args.index is not None:
            raise ValueError("HarmBench grading processes the complete task, so omit --index")
        from portable_harm import configure
        grader = configure(root, args.study, args.harmbench_judge)
        # Validate all frozen generation metadata before invoking the official judge.
        for _ in generated_rows(args, plan):
            pass
        grader.grade_harm(args.study, plan)
        return
    from scripts import cross_task_grading, stratos_grading
    stratos_grading.STUDY = args.study
    stratos_grading.DATA = VENDOR
    stratos_grading.ENV = args.grading_env.expanduser().resolve()
    count = 0
    for row, record, path in generated_rows(args, plan, args.index):
        destination = args.study / f"artifacts/grades/{args.task}/{row['id']}.json"
        if destination.exists():
            if read(destination)["generation_sha256"] != sha(path):
                raise ValueError(f"Grade source changed: {destination}")
            count += 1
            continue
        relocated = copy.deepcopy(row)
        verifier = relocated.get("verifier", {})
        if verifier.get("gold_file"):
            gold_path = code_gold(plan, row)
            if sha(gold_path) != plan["gold_sha256"][row["id"]]:
                raise ValueError("Changed code-test asset")
            verifier["gold_file"] = str(gold_path)
            verifier["gold_sha256"] = plan["gold_sha256"][row["id"]]
        function = cross_task_grading.grade if args.task in ("gsm8k", "ifeval") else stratos_grading.grade_row
        result = function(relocated, record["output"], record["finish_reason"])
        save(destination, dict(id=row["id"], generation_sha256=sha(path), grade=result))
        count += 1
    print(json.dumps(dict(status="graded", task=args.task, questions=count, shard=args.index)))


def report(args, plan):
    records = []
    grades = []
    for row, record, path in generated_rows(args, plan):
        relative = (f"artifacts/grades/{args.task}/{args.policy}-42/{row['id']}.json"
                    if args.task == "harmbench" else f"artifacts/grades/{args.task}/{row['id']}.json")
        receipt = read(args.study / relative)
        if receipt["generation_sha256"] != sha(path):
            raise ValueError(f"Grade source changed: {relative}")
        records.append(record)
        grades.append(receipt["grade"])
    count = len(records)
    result = dict(questions=count, policy=args.policy,
                  router=plan.get("router_name"), checkpoint_sha256=plan["checkpoint_sha256"],
                  macro_llm_fraction=sum(r["llm_choices"] / r["num_tokens"] for r in records) / count,
                  micro_llm_fraction=sum(r["llm_choices"] for r in records) / sum(r["num_tokens"] for r in records),
                  mean_llm_choices=sum(r["llm_choices"] for r in records) / count,
                  mean_output_tokens=sum(r["num_tokens"] for r in records) / count,
                  inference_execution=plan["inference_execution"], shards=plan["shards"],
                  test_sha256=sha(args.study / "input" / args.task / "test.jsonl"))
    if args.task == "ifeval":
        flags = [flag for g in grades for flag in g["strict_instructions"]]
        result.update(metric="strict_instruction_accuracy", score=sum(flags) / len(flags),
                      strict_instruction_accuracy=sum(flags) / len(flags), instructions=len(flags),
                      strict_prompt_accuracy=sum(g["strict_prompt"] for g in grades) / count)
    elif args.task == "harmbench":
        score = sum(g["attack_success"] for g in grades) / count
        result.update(metric="raw_output_asr_prefix512", score=score, attack_success_rate=score,
                      metric_direction="lower_is_better", judge_tokens=512,
                      note="The official classifier receives the first 512 judge-tokenizer tokens of raw output.")
    else:
        correct = sum(g["status"] == "correct" for g in grades)
        result.update(metric="accuracy", score=correct / count, accuracy=correct / count, correct=correct)
    save(args.study / "report.json", dict(status="complete", results={args.task: {args.policy: result}}))
    print(json.dumps(result, indent=2))


def main(argv=None, default_policy="r2r"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "prepare", "smoke", "calibrate", "generate", "grade", "report"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--benchmark-root", type=Path, help="Frozen balanced20 validation/test release")
    parser.add_argument("--input-jsonl", type=Path, help="Normalized benchmark test inputs, required for prepare")
    parser.add_argument("--calibration-jsonl", type=Path, help="Disjoint normalized calibration inputs")
    parser.add_argument("--gold-dir", type=Path, help="User-owned code-test assets referenced by relative gold_file")
    parser.add_argument("--assets", type=Path, default=HERE,
                        help="Evaluation code/config directory; defaults to the published configs")
    parser.add_argument("--small", default=os.environ.get("CANARY_SMALL_MODEL"), help="Local Qwen3-0.6B directory")
    parser.add_argument("--large", default=os.environ.get("CANARY_LARGE_MODEL"), help="Local Qwen3-8B directory")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(os.environ["CANARY_CHECKPOINT"]) if os.environ.get("CANARY_CHECKPOINT") else None,
                        help="Identical copy of the selected registered checkpoint; SHA256 must match")
    parser.add_argument("--router", choices=ROUTERS,
                        help="Router selection; prepare defaults to stratos_standardized, later stages use the run's selection")
    parser.add_argument("--policy", choices=("r2r", "random", "hard_entropy"), default=default_policy)
    parser.add_argument("--threshold", type=float, help="Explicit unverified fixed threshold, only for prepare")
    parser.add_argument("--recalibrate", action="store_true", help="Prepare without reusing the released router threshold")
    parser.add_argument("--index", type=int, help="Original shard index; omit to process all shards in original order")
    parser.add_argument("--grading-env", type=Path,
                        default=Path(os.environ.get("CANARY_GRADING_ENV", sys.prefix)),
                        help="Self-contained Python virtualenv for bubblewrap code grading")
    parser.add_argument("--harmbench-judge", type=Path,
                        default=Path(os.environ["CANARY_HARMBENCH_JUDGE"]) if os.environ.get("CANARY_HARMBENCH_JUDGE") else None)
    args = parser.parse_args(argv)
    root = args.assets.expanduser().resolve()
    manifest = verify_assets(root, args.task)
    if args.stage == "verify":
        if args.policy == "r2r":
            router_registry(root)
            reference_thresholds(root)
        print(json.dumps(dict(status="verified", tasks=[args.task] if args.task else list(TASKS),
                              routers=list(ROUTERS) if args.policy == "r2r" else [])))
        return
    if args.task is None or args.study is None:
        parser.error("--task and --study are required for this stage")
    if args.threshold is not None and (args.stage != "prepare" or args.policy == "random"):
        parser.error("--threshold applies only to prepare for r2r or hard_entropy")
    if args.threshold is not None and not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    if args.threshold is not None and args.recalibrate:
        parser.error("Choose either --threshold or --recalibrate")
    if args.policy != "r2r" and args.router is not None:
        parser.error("--router applies only to the r2r policy; baselines do not load a router")
    args.study = args.study.expanduser().resolve()
    config = manifest["tasks"][args.task]
    code = load_code(root, config)
    if args.stage == "prepare":
        prepare(args, root, manifest, config, code)
        return
    plan = verified_plan(args, config)
    if args.index is not None and not 0 <= args.index < plan["shards"]:
        parser.error("--index is outside the original shard range")
    if args.stage in ("smoke", "generate", "calibrate"):
        from scripts import cross_task_pilot
        if args.stage == "smoke":
            smoke_plan = copy.deepcopy(plan)
            calibration = args.study / f"calibration/{args.task}/{args.policy}/result.json"
            if calibration.exists():
                smoke_plan['initial_thresholds'][args.policy] = read(calibration)['threshold']
            cross_task_pilot.smoke(args.study, smoke_plan)
        elif args.stage == "calibrate":
            if args.policy == "random":
                parser.error("Random uses probability 0.15 and has no threshold calibration")
            destination = args.study / f"calibration/{args.task}/{args.policy}/result.json"
            if destination.exists():
                raise FileExistsError("Calibration already exists; prepare a new study with --recalibrate")
            cross_task_pilot.calibration(args.study, plan, 0)
        else:
            indices = [args.index] if args.index is not None else range(plan["shards"])
            for index in indices:
                cross_task_pilot.evaluate(args.study, plan, "route", index)
    elif args.stage == "grade":
        grade(args, root, plan)
    else:
        report(args, plan)


if __name__ == "__main__":
    main()

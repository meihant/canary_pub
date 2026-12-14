"""Verify frozen Canary data, load a router checkpoint and score vLLM outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tools.canary.data import read_jsonl, sha256 as sha
from tools.grading.tasks import grade as grade_row

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "train/configs"
DATA = json.loads((CONFIG / "benchmark_default.json").read_text())


def load_checkpoint(path, device="cpu"):
    """Load a Canary head on demand so scoring needs no model runtime."""
    import torch
    from tools.canary.checkpoint import (
        CanaryHead,
        FEATURE,
        ENTROPY_FEATURE,
        FORMAT,
    )

    data = torch.load(path, map_location="cpu", weights_only=True)
    expected = ENTROPY_FEATURE if data["config"].get("include_entropy") else FEATURE
    if data["format"] != FORMAT or data["feature_version"] != expected:
        raise ValueError("Incompatible disagreement checkpoint feature contract")
    model = CanaryHead(**data["config"])
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval(), data["metadata"]


def inputs(a):
    """Verify both complete splits before applying any requested test limit."""
    root = a.benchmark_root or os.environ.get("CANARY_BENCHMARK_ROOT")
    local = CONFIG / "benchmark_default.local.json"
    if root is None and local.is_file():
        root = json.loads(local.read_text())["root"]
    if root is None:
        raise ValueError("Set CANARY_BENCHMARK_ROOT to the frozen balanced20 release")
    root = Path(root).expanduser().resolve()
    manifest = root / "release.json"
    if sha(manifest) != DATA["release_sha256"]:
        raise ValueError("Default benchmark release hash mismatch")
    release = json.loads(manifest.read_text())
    task = a.dataset
    if task not in DATA["counts"] or release["counts"][task] != DATA["counts"][task]:
        raise ValueError(f"Unexpected benchmark task or counts for {task}")

    def split(name):
        key = f"tasks/{task}/{name}.jsonl"
        if sha(root / key) != release["files"][key]:
            raise ValueError("Default benchmark input hash mismatch: " + key)
        rows = list(read_jsonl(root / key))
        if (
            len(rows) != DATA["counts"][task][name]
            or len({r["id"] for r in rows}) != len(rows)
            or any(r["task"] != task for r in rows)
        ):
            raise ValueError(f"Unexpected {name} membership for {task}")
        return rows

    validation, test = split("validation"), split("test")
    a.input_jsonl = root / f"tasks/{task}/test.jsonl"
    a.gold_dir = a.gold_dir or root.parent / "gold"
    rows = test[: a.limit]
    count = getattr(a, "num_shards", 1)
    index = getattr(a, "shard_index", 0)
    if not 0 <= index < count <= len(rows):
        raise ValueError("Invalid or empty test shard")
    return validation, rows[index::count]


def code_gold(gold_dir, row):
    relative = Path(row["verifier"]["gold_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("verifier.gold_file must be relative to --gold-dir")
    root = Path(gold_dir).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Code-test asset escapes --gold-dir")
    return path


def _grade_one(args):
    row, text, reason, study, env, gold_dir = args
    if row.get("verifier", {}).get("gold_file"):
        gold = code_gold(gold_dir, row)
        if sha(gold) != row["verifier"]["gold_sha256"]:
            raise ValueError("Code-test asset hash mismatch")
        row = dict(row, verifier=dict(row["verifier"], gold_file=str(gold)))
    result = grade_row(row, text, reason, study, env)
    result.pop("gold", None)
    return result


def grade(a, test, records):
    """Grade in input order and publish only a complete grade file."""
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import ExitStack

    study = a.output.resolve().parent
    env = a.grading_env.expanduser().resolve()
    work = []
    for row, record in zip(test, records, strict=True):
        if row["id"] != record["id"]:
            raise ValueError("Mismatched example ID")
        work.append((row, record["output"], record["finish_reason"], study, env, a.gold_dir))
    workers = getattr(a, "grading_workers", 1)
    with ExitStack() as stack:
        mapper = map
        if workers > 1:
            mapper = stack.enter_context(ProcessPoolExecutor(max_workers=workers)).map
        grades = list(mapper(_grade_one, work))
    destination = Path(str(a.output) + ".grades.jsonl")
    tmp = destination.with_suffix(".jsonl.tmp")
    with tmp.open("w") as out:
        for row, result in zip(test, grades, strict=True):
            print(json.dumps({"id": row["id"], "grade": result}), file=out)
    tmp.replace(destination)
    if a.dataset == "ifeval":
        flags = [flag for g in grades for flag in g["strict_instructions"]]
        return {
            "metric": "strict_instruction_accuracy",
            "score": sum(flags) / len(flags),
            "strict_instruction_accuracy": sum(flags) / len(flags),
            "strict_prompt_accuracy": sum(g["strict_prompt"] for g in grades)
            / len(grades),
        }
    details = {}
    if a.dataset == "gsm8k":
        from collections import Counter
        from tools.grading.gsm8k import POLICY
        details["grading_policy"] = POLICY
        details["unknown_reasons"] = dict(Counter(
            g.get("reason", "unspecified") for g in grades if g["status"] == "unknown"
        ))
        details["correct_truncated"] = sum(
            g["finish_reason"] == "length" and g["status"] == "correct" for g in grades
        )
    correct = sum(g["status"] == "correct" for g in grades)
    return {
        **details,
        "metric": "accuracy",
        "correct": correct,
        "unknown": sum(g["status"] == "unknown" for g in grades),
        "score": correct / len(grades),
        "accuracy": correct / len(grades),
    }

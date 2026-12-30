"""Prepare deterministic, task-specific timing prompts, separate from warmup and test."""

from pathlib import Path
import sys

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != directory]
    sys.path.insert(0, str(directory.parent))

import argparse
import json
from tools.canary.data import read_jsonl, sha256
from tools.canary.release_io import atomic_json, object_sha

SOURCES = {
    "gsm8k": "GSM8K train",
    "bbh": "BBH demonstration questions",
    "humanevalplus": "MBPP validation",
    "gpqa": "GPQA main excluding Diamond",
}


def key(text):
    return "".join(text.casefold().split())


def select(task, candidates, excluded):
    blocked = {key(row["problem"]) for row in excluded}
    unique = {}
    for row in candidates:
        prompt = row["problem"]
        normalized = key(prompt)
        if normalized in blocked:
            continue
        rid = object_sha([task, "timing_dev", normalized])
        unique[rid] = dict(id=rid, problem=prompt, task=task, split="validation")
    if not unique:
        raise ValueError(f"No held-out timing prompts for {task}")
    return [unique[rid] for rid in sorted(unique)[:200]]


def prepare(work):
    from tools.canary import inference_data as source
    from tools.canary.benchmarks import write_rows

    source.prepare(work)
    dest = work / "timing_dev"
    dest.mkdir(parents=True, exist_ok=True)
    src = work / "sources/inference"
    config = json.loads((source.CONFIG / "benchmark_sources.json").read_text())
    builders = {
        "gsm8k": lambda: source.gsm8k(src),
        "bbh": lambda: source.bbh(src, config),
        "gpqa": lambda: source.gpqa(src),
        "humanevalplus": lambda: source.humanevalplus(src, config, work / "gold"),
    }
    meta = dict(sources=SOURCES, files={}, counts={})
    for task, builder in builders.items():
        base = work / "development/tasks" / task
        excluded = [
            r for split in ("test", "validation") for r in read_jsonl(base / f"{split}.jsonl")
        ]
        rows = select(task, builder()[0], excluded)
        path = dest / f"{task}.jsonl"
        write_rows(path, rows)
        meta["counts"][task] = len(rows)
        meta["files"][task] = sha256(path)
    atomic_json(dest / "manifest.json", meta)
    print("Timing counts", meta["counts"])


def timing_inputs(a, validation, test):
    task = a.dataset
    directory = a.input_jsonl.parents[3] / "timing_dev"
    meta = json.loads((directory / "manifest.json").read_text())
    path = directory / f"{task}.jsonl"
    rows = list(read_jsonl(path))
    prompts = {key(row["problem"]) for row in rows}
    if (
        not 0 < len(rows) <= 200
        or len(rows) != meta["counts"][task]
        or len(prompts) != len(rows)
        or len({r["id"] for r in rows}) != len(rows)
        or sha256(path) != meta["files"][task]
        or meta["sources"][task] != SOURCES[task]
        or any(r["task"] != task or r["split"] != "validation" for r in rows)
        or any(key(r["problem"]) in prompts for r in [*validation, *test])
    ):
        raise ValueError(f"Invalid timing set for {task}")
    a.input_jsonl = path
    a.validation_info = dict(validation_source=SOURCES[task])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    prepare(parser.parse_args().work)

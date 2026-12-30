"""Plan, resume and report the Fox sweep without importing the GPU runtime."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.pop(0)  # Keep baseline/random.py out of standard library imports.

import csv
import hashlib
import json
import math
from statistics import mean, stdev

FLAGS = (
    "incremental_penalty",
    "incremental_blocks",
    "reuse_packed_history",
    "compact_steps",
    "overlap_sampling",
)
PURE = ("slm", "llm")
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "32"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(file, split, method, point):
    try:
        if not file.is_file():
            return None
        row = json.loads(Path(str(file) + ".summary.json").read_text())
        rate = row["output_tokens_per_second"]
        if not file.stat().st_size or not math.isfinite(rate) or rate <= 0:
            return None
        task = file.parents[3].name
        if row["router"] != method or row["dataset"] != task:
            return None
        if row.get("split", "test") != split or row["context_window"] != 32768:
            return None
        if (
            row["max_cudagraph_capture_size"] != capture_size
            or row["max_num_seqs"] != MAX_NUM_SEQS
            or row["max_num_batched_tokens"] != 32768
            or row["num_shards"] != 1
        ):
            return None
        if method in PURE:
            if row["incremental_penalty"] is not True or point != "fixed":
                return None
        elif method in grids:
            spec = row["engine"]["speculative_config"]
            if (
                spec["method"] != method
                or spec["num_speculative_tokens"] != int(point[1:])
                or row["verified_draft_tokens"] <= 0
            ):
                return None
        elif (
            row["threshold"] != float(point)
            or row["queued_flush_positions"] != 256
            or row["queued_wait_rounds"] != 4
            or not all(row[k] is True for k in FLAGS)
        ):
            return None
        if split == "validation":
            meta = json.loads((bench.parent / "timing_dev/manifest.json").read_text())
            if (
                row["questions"] != meta["counts"][task]
                or row["questions"] <= 0
                or row["validation_source"] != meta["sources"][task]
                or row["validation_sha256"] != meta["files"][task]
            ):
                return None
        else:
            release = json.loads((bench / "release.json").read_text())
            if (
                not row["grading_complete"]
                or not 0 <= row["score"] <= 1
                or row["questions"] != release["counts"][task]["test"]
                or row["test_sha256"] != release["files"][f"tasks/{task}/test.jsonl"]
            ):
                return None
        if row["output_sha256"] != digest(file):
            return None
        return row
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def runs(folder, split, method, point):
    count = nv if split == "validation" else n
    rows = []
    for i in range(1, count + 1):
        file = folder / split / point / f"run{i}.jsonl"
        item = read(file, split, method, point)
        if item is not None:
            rows.append(item)
    return rows


def best(folder, method):
    rates = {}
    for k in grids[method]:
        rows = runs(folder, "validation", method, "k" + k)
        if len(rows) != nv:
            return None
        rates[k] = mean(r["output_tokens_per_second"] for r in rows)
    return "k" + max(rates, key=lambda k: (rates[k], -int(k)))


def stat(rows, key, factor=1):
    if len(rows) != n or any(r.get(key) is None for r in rows):
        return "NA"
    values = [r[key] * factor for r in rows]
    avg = f"{mean(values):.4f}"
    return avg if n == 1 else f"{avg} ± {stdev(values):.4f}"


def process(mode):
    report = [
        [
            "Pair",
            "Dataset",
            "Method",
            "Threshold",
            "Draft tokens",
            "Runs",
            "Score (%)",
            "Tokens/s",
            "Speedup",
            "Seconds",
            "LLM ratio",
        ]
    ]
    tuning = [
        [
            "Pair",
            "Dataset",
            "Method",
            "Draft tokens",
            "Source",
            "Questions",
            "Runs",
            "Mean tokens/s",
            "Selected",
        ]
    ]
    for pair, methods in zip(pairs[::2], pairs[1::2]):
        if not methods.strip():
            continue
        for task in datasets.split():
            base = root / pair / task
            llm = runs(base / "llm", "test", "llm", "fixed")
            rate = mean(r["output_tokens_per_second"] for r in llm) if len(llm) == n else None
            for method in dict.fromkeys(methods.split()):
                folder = base / method
                points = ["fixed"] if method in PURE else thresholds.split()
                tune = method in grids and len(grids[method]) > 1
                if method in grids and not tune:
                    points = ["k" + grids[method][0]]
                elif tune:
                    point = best(folder, method)
                    points = [point] if point else []
                    if mode == "plan" and not point:
                        print(pair, task, method, "tune")
                    if mode == "report":
                        if not point:
                            report.append(
                                [pair, task, method, "", "pending", f"0/{n}"] + ["NA"] * 5
                            )
                        for k in grids[method]:
                            val = runs(folder, "validation", method, "k" + k)
                            avg = (
                                mean(r["output_tokens_per_second"] for r in val)
                                if len(val) == nv
                                else "NA"
                            )
                            tuning.append(
                                [
                                    pair,
                                    task,
                                    method,
                                    k,
                                    val[0]["validation_source"] if val else "",
                                    val[0]["questions"] if val else "",
                                    f"{len(val)}/{nv}",
                                    avg,
                                    point == "k" + k,
                                ]
                            )
                for point in points:
                    rows = runs(folder, "test", method, point)
                    if mode == "plan":
                        if len(rows) < n:
                            print(pair, task, method, "tune" if tune else point)
                        continue
                    report.append(
                        [
                            pair,
                            task,
                            method,
                            point if point != "fixed" and method not in grids else "",
                            point[1:] if method in grids else "",
                            f"{len(rows)}/{n}",
                            stat(rows, "score", 100),
                            stat(rows, "output_tokens_per_second"),
                            stat(rows, "output_tokens_per_second", 1 / rate) if rate else "NA",
                            stat(rows, "seconds"),
                            stat(rows, "large_token_ratio") if method not in grids else "NA",
                        ]
                    )
    if mode == "report":
        for name, table in (("summary.csv", report), ("validation.csv", tuning)):
            table[0].append("max_num_seqs")
            for row in table[1:]:
                row.append(MAX_NUM_SEQS)
            with (root / name).open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(table)
        for line in report:
            print(*line, sep="\t")
        print(root / "summary.csv", root / "validation.csv")


if __name__ == "__main__":
    cut = sys.argv.index("--")
    root, bench, n, nv, capture_size, datasets, thresholds, eagle, suffix, *pairs = sys.argv[1:cut]
    mode, *args = sys.argv[cut + 1 :]
    n, nv, capture_size = int(n), int(nv), int(capture_size)
    root, bench = Path(root), Path(bench)
    grids = {"eagle3": eagle.split(), "suffix": suffix.split()}
    if (
        min(n, nv) < 1
        or not thresholds.split()
        or not all(0 < float(t) < 1 for t in thresholds.split())
    ):
        sys.exit("Invalid repeats or thresholds")
    for grid in grids.values():
        if not grid or any(int(k) < 1 for k in grid):
            sys.exit("Invalid draft lengths")
    if mode == "check":
        path, split, method, point = args
        sys.exit(0 if read(Path(path), split, method, point) else 1)
    if mode == "best":
        chosen = best(Path(args[0]), args[1])
        if not chosen:
            sys.exit("Validation incomplete")
        print(chosen)
    elif mode in ("plan", "report"):
        process(mode)
    else:
        sys.exit("Unknown sweep action")

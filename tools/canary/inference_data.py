"""Reproduce the four inference tasks without the other training benchmarks."""

import csv
import hashlib
import io
import json
import random
import re
import tempfile
import zipfile
from pathlib import Path

from tools.canary.benchmarks import existing, fetch, humaneval_rows, record, write_rows
from tools.canary.data import read_jsonl, sha256
from tools.canary.release_io import atomic_json, object_sha

CONFIG = Path(__file__).resolve().parents[2] / "train/configs"


def download(path, url, digest):
    fetch(url, path)
    if sha256(path) != digest:
        raise ValueError(f"Unexpected source checksum: {path}")
    return path


def gsm8k(source):
    revision = "3101c7d5072418e28b9008a6636bde82a006892c"
    url = f"https://raw.githubusercontent.com/openai/grade-school-math/{revision}/grade_school_math/data"
    suffix = "\nPlease put your final numerical answer on a separate line in the format: #### <answer>."

    def rows(split, digest):
        path = download(source / f"{split}.jsonl", f"{url}/{split}.jsonl", digest)
        for i, row in enumerate(read_jsonl(path)):
            yield dict(
                id=f"gsm8k-{split}-{i:05d}", task="gsm8k", domain="math",
                problem=row["question"] + suffix, verifier={"answer": row["answer"]},
                source=dict(dataset="openai/grade-school-math", split=split, index=i),
                raw_question_sha256=hashlib.sha256(row["question"].encode()).hexdigest(),
            )

    train = rows("train", "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465")
    test = rows("test", "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14")
    return existing("gsm8k", train), existing("gsm8k", test)


def bbh(source, config):
    spec = config["github"]["bbh"]
    url = f"https://codeload.github.com/{spec['repository']}/zip/{spec['revision']}"
    path = download(source / "bbh.zip", url, "f5c7b0b58c65b9a28fa04b36c301e2db0c6997d7ba90cb89f4569680cd0fe530")
    suffix = "\nGive only the short final answer after the marker Answer:."
    demos, tests = [], []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".json") or Path(name).parent.name != "bbh":
                continue
            category = Path(name).stem
            for i, row in enumerate(json.loads(archive.read(name))["examples"]):
                tests.append(record("bbh", f"{category}-{i}", row["input"], row["input"] + suffix,
                                    {"answer": row["target"]}, category=category))
            prompts = Path(name).parents[1] / "cot-prompts" / f"{category}.txt"
            text = archive.read(str(prompts)).decode()
            for i, question in enumerate(re.findall(r"(?:^|\n)Q: (.*?)\nA:", text, re.S)):
                key = f"demo-{category}-{i}"
                demos.append(dict(id=key, source_id=key, task="bbh", problem=question + suffix,
                                  verifier={}, raw_problem=question, category=category))
    return existing("bbh", demos), tests


def gpqa(source):
    revision = "56686c06f5e19865c153de0fdb11be3890014df7"
    url = f"https://raw.githubusercontent.com/idavidrein/gpqa/{revision}/dataset.zip"
    path = download(source / "gpqa.zip", url, "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc")

    def rows(variant):
        with zipfile.ZipFile(path) as archive:
            # The dataset authors publish the archive password in their README.
            raw = archive.read(f"dataset/gpqa_{variant}.csv", pwd=b"deserted-untie-orchid")
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            normalized = "".join(row["Question"].casefold().split())
            digest = hashlib.sha256(normalized.encode()).hexdigest()
            key = digest[:24]
            choices = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in (1, 2, 3)]
            order = list(range(4))
            random.Random("gpqa42:" + key).shuffle(order)
            options = "\n".join(f"{letter}) {choices[i]}" for letter, i in zip("ABCD", order))
            prompt = (row["Question"] + "\n\n" + options +
                      "\n\nReason through the question, then put your final choice on a separate line as Answer: A, B, C, or D.")
            yield dict(id=key, source_id=key, task="gpqa", domain="science", problem=prompt,
                       verifier={"answer": "ABCD"[order.index(0)]}, question_sha256=digest)

    diamond = list(rows("diamond"))
    heldout = {row["id"] for row in diamond}
    dev = (row for row in rows("main") if row["id"] not in heldout)
    return existing("gpqa", dev), existing("gpqa", diamond)


def humanevalplus(source, config, gold):
    import pyarrow.parquet as pq

    archive = download(source / "humanevalplus.jsonl.gz", config["urls"]["humanevalplus.jsonl.gz"],
                       "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101")
    spec = config["hub"]["mbpp"]
    url = (f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}"
           "/full/validation-00000-of-00001.parquet")
    mbpp = download(source / "mbpp.parquet", url, "3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80")
    dev = []
    for row in pq.read_table(mbpp).to_pylist():
        prompt = row["text"] + "\nReturn the complete Python implementation in a single code block."
        verifier = dict(reference_code=row["code"], test_list=row["test_list"], test_setup_code=row["test_setup_code"])
        dev.append(record("humanevalplus", row["task_id"], row["text"], prompt, verifier))
    return dev, humaneval_rows(archive, gold)


def freeze(task, validation, tests, ids, rule, dest):
    """Preserve the exact release order, formatting, IDs and split membership."""
    by_id = {row["heldout_id"]: row for row in validation}
    selected = []
    for key in ids:
        row = by_id[key]
        row.update(source_dataset=rule["source_dataset"], source_split=rule["source_split"],
                   source_id=key, id=f"{task}:{key}", domain=rule["domain"])
        selected.append(row)
    for split, rows in (("validation", selected), ("test", list(tests))):
        for row in rows:
            row["split"] = split
            row["selection_id"] = row["id"]
            row["id"] = object_sha([task, row["heldout_id"], row.get("source_dataset", "test")])[:24]
        write_rows(dest / "tasks" / task / f"{split}.jsonl", rows)


def verify(root, release):
    missing = False
    for task in ("gsm8k", "bbh", "humanevalplus", "gpqa"):
        for split in ("validation", "test"):
            key = f"tasks/{task}/{split}.jsonl"
            path = root / "development" / key
            if not path.exists():
                missing = True
            elif sha256(path) != release["files"][key]:
                raise ValueError(f"File differs from balanced20_v1: {path}")
            elif task == "humanevalplus" and split == "test":
                for row in read_jsonl(path):
                    verifier = row["verifier"]
                    gold = root / "gold" / verifier["gold_file"]
                    if not gold.exists():
                        missing = True
                    elif sha256(gold) != verifier["gold_sha256"]:
                        raise ValueError(f"Incorrect HumanEval+ tests: {gold}")
    return not missing


def prepare(work):
    """Publish verified task files only, leaving existing frozen runs intact."""
    manifest = CONFIG / "balanced20_v1.json"
    expected = json.loads((CONFIG / "benchmark_default.json").read_text())["release_sha256"]
    target = work / "development/release.json"
    if sha256(manifest) != expected or (target.exists() and sha256(target) != expected):
        raise ValueError("Unexpected balanced20_v1 manifest")
    release = json.loads(manifest.read_text())
    if not verify(work, release):
        source = work / "sources/inference"
        config = json.loads((CONFIG / "benchmark_sources.json").read_text())
        policy = json.loads((CONFIG / "development.json").read_text())["benchmarks"]
        selection = json.loads((CONFIG / "inference_validation_ids.json").read_text())
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp)
            builders = {
                "gsm8k": lambda: gsm8k(source),
                "bbh": lambda: bbh(source, config),
                "gpqa": lambda: gpqa(source),
                "humanevalplus": lambda: humanevalplus(source, config, stage / "gold"),
            }
            for task, build in builders.items():
                print(f"Preparing {task}", flush=True)
                data = build()
                freeze(task, *data, selection[task], policy[task], stage / "development")
            if not verify(stage, release):
                raise ValueError("Incomplete benchmark reconstruction")
            for path in stage.rglob("*"):
                dest = work / path.relative_to(stage)
                if path.is_file() and not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(dest)
    if not target.exists():
        atomic_json(target, release)
    print(f"Verified four balanced20_v1 tasks in {target.parent}")

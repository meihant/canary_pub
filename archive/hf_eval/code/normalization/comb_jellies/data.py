"""Read the published OT114 pairs, retaining verifier inputs but no responses."""
from __future__ import annotations
from portable_paths import portable_text

import gzip
import hashlib
import json
from pathlib import Path

REPO_ID = "CombJellies/comb_jellies"
PREFIX = "ot114_qwen3_0.6b_wrong_8b_correct"
LOCAL_EXPORT = Path(portable_text("__CANARY_WORK__/mht/corpora/canary_local/upload")) / PREFIX


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_export(destination, revision="main", domain="all"):
    from huggingface_hub import HfApi, snapshot_download
    # This publication is in a model-type Hub repo, despite holding data.
    resolved = HfApi().repo_info(REPO_ID, repo_type="model", revision=revision).sha
    domains = ("math", "code") if domain == "all" else (domain,)
    snapshot_download(REPO_ID, repo_type="model", revision=resolved, local_dir=destination,
                      allow_patterns=[f"{PREFIX}/README.md", f"{PREFIX}/manifest.json"] +
                      [f"{PREFIX}/pairs/{d}/*.jsonl.gz" for d in domains])
    return Path(destination) / PREFIX, resolved


def validate_row(row):
    if row.get('task', 'ot114') not in ('ot114', 'gsm8k'):
        raise ValueError('Unknown routing task')
    if row.get('task') == 'gsm8k' and row.get('domain') != 'math':
        raise ValueError('GSM8K requires math domain')
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise ValueError("Missing question ID")
    if row.get("domain") not in ("math", "code") or not isinstance(row.get("problem"), str):
        raise ValueError("Expected an OT114 math/code problem")
    verifier = row.get("verifier", {})
    if row["domain"] == "math":
        valid = verifier.get("kind") == "exact_scalar" and isinstance(verifier.get("gold"), str) and bool(verifier["gold"])
    else:
        tests = verifier.get("tests")
        valid = (verifier.get("kind") == "stdio_tests" and isinstance(tests, list) and bool(tests)
                 and all(isinstance(t, dict) and isinstance(t.get("input"), str)
                         and isinstance(t.get("output"), str) for t in tests))
    if not valid:
        raise ValueError("Missing gold/tests: use pairs/*/*.jsonl.gz, not questions.jsonl")


def prepare_export(source, output, *, domain="all", validation_fraction=0.1,
                   limit=None, revision=None):
    source, output = Path(source), Path(output)
    if domain not in ("all", "math", "code") or not 0 <= validation_fraction < 1:
        raise ValueError("Invalid domain or validation_fraction")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["repo_id"] != REPO_ID or manifest["folder"] != PREFIX:
        raise ValueError("Unexpected source manifest")
    domains = ("math", "code") if domain == "all" else (domain,)
    files = sorted(name for name in manifest["files"]
                   if any(name.startswith(f"pairs/{d}/") for d in domains) and name.endswith(".jsonl.gz"))
    if not files:
        raise ValueError("No pair shards in manifest")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("train.jsonl", "validation.jsonl", "manifest.json")):
        raise FileExistsError("Prepared dataset exists; choose a new output directory")
    counts, seen, checked = {"train": 0, "validation": 0, "math": 0, "code": 0}, set(), {}
    with (output / "train.jsonl").open("w") as train, (output / "validation.jsonl").open("w") as val:
        for relative in files:
            path = source / relative
            digest = sha256(path)
            if digest != manifest["files"][relative]["sha256"]:
                raise ValueError(f"Checksum mismatch: {relative}")
            checked[relative] = digest
            for pair in read_jsonl(path):
                validate_row(pair)
                if pair.get("small_grade", {}).get("status") != "incorrect" or pair.get("large_grade", {}).get("status") != "correct":
                    raise ValueError("Pair does not satisfy published selection")
                if pair["id"] in seen:
                    raise ValueError("Duplicate question ID")
                seen.add(pair["id"])
                row = {k: pair[k] for k in ("id", "problem", "domain", "verifier")}
                row["source"] = pair.get("source")
                fraction = int(hashlib.sha256(pair["id"].encode()).hexdigest()[:16], 16) / 2**64
                split = "validation" if fraction < validation_fraction else "train"
                (val if split == "validation" else train).write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[split] += 1
                counts[row["domain"]] += 1
                if limit is not None and len(seen) >= limit:
                    break
            if limit is not None and len(seen) >= limit:
                break
    if not seen:
        raise ValueError("Empty dataset")
    result = {"repo_id": REPO_ID, "repo_type": "model", "folder": PREFIX,
              "revision": revision, "source_manifest_sha256": sha256(manifest_path),
              "source_shards": checked, "counts": counts,
              "validation_fraction": validation_fraction,
              "train_sha256": sha256(output / "train.jsonl"),
              "validation_sha256": sha256(output / "validation.jsonl")}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

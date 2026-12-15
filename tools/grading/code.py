"""Run official code graders inside the original isolated bubblewrap worker."""

import ast
import json
from pathlib import Path
import re
import resource
import shutil
import subprocess
import tempfile

from tools.canary.data import sha256 as sha

DATA = Path(__file__).resolve().parent / "third_party"


def solution(final, prompt=None, entry_point=None):
    blocks = re.findall(r"```(?:python(?:3)?|py)?[ \t]*\n(.*?)```", final, re.S | re.I)
    if len(blocks) > 1:
        if not entry_point:
            return None
        blocks = [
            x
            for x in blocks
            if re.search(r"\bdef\s+" + re.escape(entry_point) + r"\s*\(", x)
        ]
        if len(blocks) != 1:
            return None
    code = blocks[0] if blocks else final
    if not code.strip():
        return None
    if entry_point:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            tree = None
        if tree is None or not any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == entry_point
            for n in tree.body
        ):
            code = prompt + code
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    return code


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (1200, 1205))
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024**2, 256 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def code_grade(task, code, gold, study, env):
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap is required")
    scratch = study / "artifacts/code_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        inp = root / "job"
        out = root / "out"
        inp.mkdir()
        out.mkdir()
        (inp / "input.json").write_text(
            json.dumps(dict(task=task, code=code, gold=gold))
        )
        cmd = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/env/bin:/usr/bin:/bin",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
        ]
        for p in ("/usr", "/lib", "/lib64"):
            if Path(p).exists():
                cmd += ["--ro-bind", p, p]
        cmd += [
            "--symlink",
            "usr/bin",
            "/bin",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/dev/shm",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(env),
            "/env",
            "--ro-bind",
            str(inp),
            "/job",
            "--bind",
            str(out),
            "/out",
            "--ro-bind",
            str(DATA / "evalplus"),
            "/vendor/evalplus",
            "--ro-bind",
            str(DATA / "lcb_official"),
            "/vendor/lcb_official",
            "--ro-bind",
            str(Path(__file__).with_name("code_worker.py")),
            "/runner.py",
            "--chdir",
            "/tmp",
            "/env/bin/python",
            "-I",
            "-B",
            "/runner.py",
        ]
        try:
            with (
                (root / "stdout").open("w") as stdout,
                (root / "stderr").open("w") as stderr,
            ):
                result = subprocess.run(
                    cmd, stdout=stdout, stderr=stderr, timeout=1800, preexec_fn=limits
                )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                "Outer code-grader timeout; preserve generation and retry, do not label incorrect"
            )
        if result.returncode or not (out / "result.json").exists():
            raise RuntimeError(
                "Official grader failed: " + (root / "stderr").read_text()[-3000:]
            )
        return json.loads((out / "result.json").read_text())


def grade(row, final, study, env):
    v = row["verifier"]
    if row["task"] == "livecodebench" and "```" in final:
        # Match the last fenced block convention of the pinned LCB extractor.
        # Do not fall back to an earlier draft if the last block is incomplete.
        lines = final.splitlines()
        fences = [i for i, line in enumerate(lines) if line.lstrip().startswith("```")]
        if len(fences) < 2 or len(fences) % 2 or lines[fences[-1]].strip() != "```":
            return dict(status="incorrect", reason="missing_or_invalid_final_code")
        final = "\n".join(lines[fences[-2] + 1 : fences[-1]])
    code = solution(final, v.get("prompt"), v.get("entry_point"))
    if code is None:
        return dict(status="incorrect", reason="missing_or_invalid_final_code")
    if sha(v["gold_file"]) != v["gold_sha256"]:
        raise ValueError("Code-test asset hash mismatch")
    gold = json.loads(Path(v["gold_file"]).read_text())
    if gold.get("format") == "canary_parquet_gold_v1":
        import pyarrow.parquet as pq

        source = (Path(v["gold_file"]).parent / gold["parquet"]).resolve()
        if sha(source) != gold["parquet_sha256"]:
            raise ValueError("LCB source Parquet changed")
        cursor = 0
        found = None
        for batch in pq.ParquetFile(source).iter_batches(
            batch_size=1, use_threads=False
        ):
            if cursor == gold["row_index"]:
                found = batch.to_pylist()[0]
                break
            cursor += 1
        if (
            found is None
            or str(found["question_id"]) != gold["question_id"]
            or found["platform"] != gold["platform"]
        ):
            raise ValueError("LCB source row mismatch")
        gold = {k: (str(v) if hasattr(v, "isoformat") else v) for k, v in found.items()}
    return code_grade(row["task"], code, gold, study, env)

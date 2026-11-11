"""Use the OT114 publication's strict final-answer and verifier semantics."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from scripts.ot114_common import final_answer, grade_math


class OT114Grader:
    def __init__(self, code_scratch=None):
        self.code_scratch = Path(code_scratch) if code_scratch else None
        if self.code_scratch:
            self.code_scratch.mkdir(parents=True, exist_ok=True)

    def __call__(self, row, text, finish_reason):
        if row.get('task') == 'gsm8k':
            from scripts.screen_gsm8k import grade
            return grade(text, '#### ' + row['verifier']['gold'], finish_reason)
        final, reason = final_answer(text, finish_reason)
        if reason:
            return {"status": "unknown", "reason": reason}
        if row["domain"] == "math":
            try:
                return grade_math(final, row["verifier"]["gold"])
            except ImportError:
                raise RuntimeError("Math grading requires math-verify and sympy") from None
            except Exception as exc:
                return {"status": "unknown", "reason": "math_verifier_error", "error": type(exc).__name__}
        return self.grade_code(final, row["verifier"]["tests"])

    def grade_code(self, final, tests):
        blocks = re.findall(r"```(?:python(?:3)?|py)?[ \t]*\n(.*?)```", final, re.S | re.I)
        if len(blocks) != 1:
            return {"status": "unknown", "reason": "no_single_python_code_block"}
        for index, case in enumerate(tests):
            actual, error = self.execute(blocks[0], case["input"])
            if error:
                return {"status": "unknown", "reason": error, "tests_passed": index}
            if actual.split() != case["output"].split():
                return {"status": "incorrect", "reason": "test_output_mismatch", "tests_passed": index}
        return {"status": "correct", "reason": "all_supplied_tests_passed", "tests_passed": len(tests)}

    def execute(self, code, inp):
        # Reuse the existing publication sandbox and resource limits. Never
        # execute generated programs directly in the training process.
        from scripts.ot114_codecheck import limits, sandbox_command
        with tempfile.TemporaryDirectory(dir=self.code_scratch) as directory:
            path = Path(directory)
            (path / "main.py").write_text(code)
            with (path / "stdout").open("w+b") as out, (path / "stderr").open("w+b") as err:
                try:
                    result = subprocess.run(sandbox_command(path), input=inp.encode(), stdout=out,
                                            stderr=err, timeout=10, preexec_fn=limits)
                except subprocess.TimeoutExpired:
                    return None, "execution_timeout"
                err.seek(0)
                error = err.read(4096).decode(errors="replace")
                if "bwrap:" in error:
                    raise RuntimeError("Code sandbox failed: " + error)
                if result.returncode:
                    return None, "runtime_error_or_resource_limit"
                out.seek(0)
                try:
                    return out.read().decode("utf-8"), None
                except UnicodeDecodeError:
                    return None, "non_utf8_output"

    def preflight(self, domains):
        if "math" in domains:
            if grade_math(r"\boxed{2}", "2")["status"] != "correct":
                raise RuntimeError("Math grader preflight failed")
        if "code" in domains:
            out, error = self.execute("print(input())", "sandbox-ok\n")
            if error or out != "sandbox-ok\n":
                raise RuntimeError("Code grader preflight failed")

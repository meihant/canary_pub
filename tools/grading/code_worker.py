"""Invoke pinned upstream code graders inside the isolated benchmark sandbox."""

import base64
import io
import json
import pickle
from pathlib import Path
import sys
import zlib


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Executable pickle references are not allowed")


def main():
    sys.path[:0] = ["/vendor/evalplus", "/vendor/lcb_official"]
    job = json.loads(Path("/job/input.json").read_text())
    raw = job["gold"]
    code = job["code"]
    if job["task"] == "humanevalplus":
        from evalplus.gen.util import trusted_exec
        from evalplus.eval import untrusted_check, PASS

        result = {}
        for split in ("base", "plus"):
            inputs = raw[split + "_input"]
            expected, timing = trusted_exec(
                raw["prompt"] + raw["canonical_solution"],
                inputs,
                raw["entry_point"],
                record_time=True,
            )
            status, details = untrusted_check(
                "humaneval",
                code,
                inputs,
                raw["entry_point"],
                expected,
                raw["atol"],
                timing,
                fast_check=True,
            )
            result[split] = dict(
                status=status, passed=status == PASS, tests=len(inputs)
            )
        result["status"] = (
            "correct"
            if all(result[s]["passed"] for s in ("base", "plus"))
            else "incorrect"
        )
    elif job["task"] == "livecodebench":
        from lcb_runner.evaluation.testing_util import run_test

        public = json.loads(raw["public_test_cases"])
        try:
            private = json.loads(raw["private_test_cases"])
        except json.JSONDecodeError:
            packed = zlib.decompress(base64.b64decode(raw["private_test_cases"]))
            decoded = DataOnlyUnpickler(io.BytesIO(packed)).load()
            assert isinstance(decoded, str)
            private = json.loads(decoded)
        cases = public + private
        spec = dict(
            input_output=json.dumps(
                dict(
                    inputs=[c["input"] for c in cases],
                    outputs=[c["output"] for c in cases],
                    fn_name=json.loads(raw["metadata"]).get("func_name"),
                )
            )
        )
        values, meta = run_test(spec, test=code, debug=False, timeout=6)
        result = dict(
            status="correct"
            if len(values) == len(cases) and all(v is True or v == 1 for v in values)
            else "incorrect",
            tests=len(cases),
            passed=sum(v is True or v == 1 for v in values),
            official_metadata=str(meta)[:2000],
        )
    else:
        raise ValueError(job["task"])
    Path("/out/result.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

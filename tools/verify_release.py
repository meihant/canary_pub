"""Verify release checksums, Python syntax, and English code documentation."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize


ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PRIVATE_PATH = re.compile(r"/(?:cluster|home/[^/\s]+|Users/[^/\s]+)/")
SECRET = re.compile(
    r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
    r"|hf_[A-Za-z0-9]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-file-manifest", action="store_true")
    args = parser.parse_args()
    errors = []
    for name in ("checkpoints/stratos_standardized.pt", "checkpoints/normalization.pt"):
        path = ROOT / name
        if not path.is_file():
            errors.append("Missing artifact: " + name)
    registry = ROOT / "checkpoints/routers.json"
    if not registry.is_file():
        errors.append("Missing checkpoint registry")
    else:
        routers = json.loads(registry.read_text())["routers"]
        expected_names = {"stratos_standardized", "stratos_unstandardized",
                          "native_three_standardized", "native_three_unstandardized"}
        names = {item["name"] for item in routers}
        if not expected_names.issubset(names) or len(names) != len(routers):
            errors.append("Checkpoint registry must include the original variants without duplicate names")
        for item in routers:
            path = registry.parent / item["file"]
            if Path(item["file"]).name != item["file"] or not path.is_file() or sha256(path) != item["sha256"]:
                errors.append("Checkpoint registry checksum mismatch: " + item["name"])

    python_files = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".venv", ".cache", "outputs", "work"} for part in rel.parts):
            continue
        if path.is_symlink():
            errors.append("Release must be self-contained, found symlink: " + str(rel))
            continue
        if not path.is_file() or path.suffix not in {".py", ".md", ".json", ".txt", ".yaml", ".yml", ".sh", ".csv"}:
            continue
        text = path.read_text(encoding="utf-8")
        if SECRET.search(text):
            errors.append("Possible credential material in: " + str(rel))
        if PRIVATE_PATH.search(text):
            errors.append("Machine-specific path in: " + str(rel))
        if path.suffix == ".md" and CJK.search(text):
            errors.append("Non-English documentation in: " + str(rel))
        if path.suffix != ".py":
            continue
        try:
            tree = ast.parse(text, filename=str(rel))
            python_files += 1
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type == tokenize.COMMENT and CJK.search(token.string):
                    errors.append("Non-English comment: %s:%s" % (rel, token.start[0]))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node)
                    if doc and CJK.search(doc):
                        errors.append("Non-English docstring: " + str(rel))
        except (SyntaxError, tokenize.TokenError) as error:
            errors.append("Invalid Python %s: %s" % (rel, error))

    checked_files = 0
    if not args.skip_file_manifest:
        manifest = ROOT / "RELEASE_MANIFEST.json"
        if not manifest.is_file():
            errors.append("Missing RELEASE_MANIFEST.json")
        else:
            for item in json.loads(manifest.read_text())["files"]:
                path = ROOT / item["path"]
                if not path.is_file() or sha256(path) != item["sha256"]:
                    errors.append("Release checksum mismatch: " + item["path"])
                checked_files += 1
    print(json.dumps({"status": "failed" if errors else "passed", "python_files": python_files,
                      "checked_manifest_files": checked_files, "errors": errors}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Portable file operations for the frozen streaming trainer."""
import hashlib
import json
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n')
    temporary.replace(path)


def torch_save(path, data):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.replace(path)


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify(study):
    from tools.canary.data import sha256
    study = Path(study)
    plan = json.loads((study / 'plan.json').read_text())
    for relative, digest in plan.get('artifact_sha256', {}).items():
        if sha256(study / relative) != digest:
            raise ValueError('Prepared input changed: ' + relative)
    code = Path(__file__).resolve().parents[2]
    for relative, digest in plan.get('code_sha256', {}).items():
        if sha256(code / relative) != digest:
            raise ValueError('Prepared run code changed; use its pinned Git checkout: ' + relative)
    return plan

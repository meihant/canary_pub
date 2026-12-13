"""Resolve and verify the repository's frozen default benchmark release."""
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    """Compute a file SHA256 without trusting a supplied manifest."""
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def apply_defaults(args):
    """Bind omitted evaluator inputs to the frozen validation/test release."""
    if args.input_jsonl is not None:
        return None
    config=Path(__file__).resolve().parent.parent/'train/configs'
    path=getattr(args,'benchmark_root',None) or os.environ.get('CANARY_BENCHMARK_ROOT')
    if path is None and (config/'benchmark_default.local.json').exists():
        path=json.loads((config/'benchmark_default.local.json').read_text())['root']
    if path is None:
        raise ValueError('Set CANARY_BENCHMARK_ROOT to the frozen balanced20 release')
    root=Path(path).expanduser().resolve()
    default=json.loads((config/'benchmark_default.json').read_text())
    if digest(root/'release.json')!=default['release_sha256']:
        raise ValueError('Default benchmark release hash mismatch')
    release=json.loads((root/'release.json').read_text())
    if args.task not in release['counts']:
        raise ValueError('Task excluded from default benchmark release: '+args.task)
    for split in ('test','validation'):
        key=f'tasks/{args.task}/{split}.jsonl'
        if digest(root/key)!=release['files'][key]:
            raise ValueError('Default benchmark input hash mismatch: '+key)
    args.input_jsonl=root/f'tasks/{args.task}/test.jsonl'
    if args.calibration_jsonl is None:
        args.calibration_jsonl=root/f'tasks/{args.task}/validation.jsonl'
    if args.gold_dir is None:
        args.gold_dir=root.parent/'gold'
    # Old thresholds were calibrated on a different split.
    if args.policy in ('r2r','hard_entropy') and args.threshold is None:
        args.recalibrate=True
    return dict(version=release['version'],release_sha256=default['release_sha256'])

"""Pin and download the Stratos corpus and official benchmark assets."""
import argparse
import json
import os
from pathlib import Path
import shutil
import urllib.request

from scripts.extract_dolci_five_domains import ROOT, WORK, save, read, sha

NAME = 'canary_local'
STUDY = ROOT / 'results' / NAME
DATA = WORK / 'datasets' / NAME


def fetch(url, path):
    path = Path(path)
    if path.exists(): return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'router-research'}), timeout=180) as src, tmp.open('wb') as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    tmp.replace(path)
    return path


def hf(repo, patterns, tag, revision=None):
    from huggingface_hub import HfApi, snapshot_download
    dest = DATA / tag
    pin = dest / 'source.json'
    if pin.exists(): info = read(pin)
    else:
        api = HfApi()
        meta = api.dataset_info(repo, revision=revision)
        info = dict(repository=repo, revision=meta.sha, patterns=patterns)
        save(pin, info)
    snapshot_download(repo_id=repo, repo_type='dataset', revision=info['revision'],
                      allow_patterns=patterns, local_dir=dest, max_workers=2)
    save(dest / 'files.json', {str(p.relative_to(dest)): sha(p) for p in dest.rglob('*')
                             if p.is_file() and '.cache' not in p.parts and p.name != 'files.json'})
    print(json.dumps(dict(event='downloaded', tag=tag, revision=info['revision'])), flush=True)


def github(repo, patterns, tag):
    import fnmatch
    dest = DATA / tag
    pin = dest / 'source.json'
    if not pin.exists():
        with urllib.request.urlopen(f'https://api.github.com/repos/{repo}/commits/HEAD', timeout=60) as r:
            rev = json.load(r)['sha']
        save(pin, dict(repository=repo, revision=rev))
    rev = read(pin)['revision']
    with urllib.request.urlopen(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1', timeout=60) as r:
        files = json.load(r)['tree']
    for row in files:
        if row['type'] == 'blob' and any(fnmatch.fnmatch(row['path'], p) for p in patterns):
            fetch(f'https://raw.githubusercontent.com/{repo}/{rev}/{row["path"]}', dest / row['path'])
    save(dest / 'files.json', {str(p.relative_to(dest)): sha(p) for p in dest.rglob('*') if p.is_file() and p.name != 'files.json'})


def download(group):
    if group in ('train', 'all'):
        hf('bespokelabs/Bespoke-Stratos-35k', ['*.parquet', '*.json', 'README.md'], 'stratos')
    if group in ('eval', 'all'):
        hf('TIGER-Lab/MMLU-Pro', ['data/*.parquet', 'README.md'], 'mmlu_pro')
        hf('google-research-datasets/mbpp', ['full/*.parquet', 'README.md'], 'mbpp')
        hf('livecodebench/code_generation_lite', ['release_v6/*.parquet'], 'livecodebench_v6',
           revision='28efd4d97f479657d49989f83e30b9d51481ad9e')
        github('suzgunmirac/BIG-Bench-Hard', ['bbh/*.json', 'cot-prompts/*.txt', 'LICENSE'], 'bbh')
        github('evalplus/evalplus', ['evalplus/*.py', 'evalplus/**/*.py', 'pyproject.toml', 'setup.py', 'LICENSE'], 'evalplus')
        github('LiveCodeBench/LiveCodeBench', ['lcb_runner/evaluation/*.py', 'lcb_runner/utils/*.py', 'lcb_runner/benchmarks/code_generation.py', 'lcb_runner/prompts/code_generation.py', 'pyproject.toml', 'LICENSE'], 'lcb_official')
        fetch('https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz', DATA / 'humanevalplus/HumanEvalPlus.jsonl.gz')
    save(STUDY / ('assets_' + group + '.json'), dict(status='complete', directory=str(DATA)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('group', choices=['train', 'eval', 'all'])
    download(p.parse_args().group)

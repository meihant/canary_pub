"""Download pinned inputs and rebuild native-three length/dedup/decontamination data."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))
from comb_jellies.data import read_jsonl, sha256
from scripts.release_io import atomic_json, object_sha


def download(args):
    """Download resumable pinned model and dataset snapshots, recording file hashes."""
    from huggingface_hub import HfApi, snapshot_download, hf_hub_download
    sources = json.loads(args.sources.read_text())['sources']
    config = json.loads(args.config.read_text())
    assets = [(s['key'],s['repository'],s['revision'],'dataset',s['files']) for s in sources]
    for key in ('slm','llm'):
        repo = config[key]
        revision = config.get(key+'_revision') or HfApi().model_info(repo).sha
        assets.append((key,repo,revision,'model',['*.json','*.safetensors','*.model','*.jinja']))
    receipt = args.work/'downloads.json'
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    for key,repo,revision,kind,patterns in assets:
        # Once resolved, never silently move a model's revision on a retry.
        if key in previous:
            if previous[key]['repository']!=repo: raise ValueError('Use separate work roots for each pair')
            revision = previous[key]['revision']
        destination = (args.work/'models'/key if kind=='model' else (args.source_root or args.work/'sources')/key)
        previous[key] = dict(repository=repo,revision=revision,kind=kind,path=str(destination.resolve()),status='downloading')
        atomic_json(receipt,previous)
        # Exercise real authentication and pinned retrieval before bulk transfer.
        probe = patterns[0] if kind=='dataset' else 'config.json'
        hf_hub_download(repo,probe,repo_type=kind,revision=revision,local_dir=destination)
        snapshot_download(repo,repo_type=kind,revision=revision,local_dir=destination,
                          allow_patterns=patterns,max_workers=args.workers)
        files = {str(p.relative_to(destination)):sha256(p) for p in sorted(destination.rglob('*'))
                 if p.is_file() and '.cache' not in p.parts}
        if not files: raise ValueError('Empty download: '+repo)
        previous[key].update(status='complete',files=files)
        atomic_json(receipt,previous)
        print(json.dumps(dict(event='download_complete',asset=key,revision=revision,files=len(files))),flush=True)
    local = dict(config)
    for key in ('slm','llm'): local[key] = previous[key]['path']
    atomic_json(args.work/'model_config.json',local)


def build(args):
    """Normalize native traces, filter full lengths, deduplicate, then exclude test overlap."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from scripts.model_pair import encode
    from scripts.native_corpus import raw_pair, normalize_native_response, question_group_id
    from scripts.heldout import HeldoutMatcher
    config = json.loads((args.work/'model_config.json').read_text())
    downloads = json.loads((args.work/'downloads.json').read_text())
    sources = json.loads(args.sources.read_text())['sources']
    inventory = json.loads(args.heldout_manifest.read_text())
    if inventory['questions_sha256'] != sha256(args.heldout): raise ValueError('Test question inventory mismatch')
    test_rows = list(read_jsonl(args.heldout))
    observed = Counter(row['benchmark'] for row in test_rows)
    if dict(observed)!=inventory['counts']: raise ValueError('Incomplete test pools')
    matcher = HeldoutMatcher(test_rows)
    tokenizer = AutoTokenizer.from_pretrained(config['slm'],local_files_only=True)
    output = args.work/'corpus'
    if (output/'manifest.json').exists(): raise FileExistsError('Corpus already exists; use a new work directory')
    output.mkdir(parents=True,exist_ok=True)
    seen = set();counts = Counter();source_counts = Counter()
    with (output/'train.jsonl.partial').open('w') as sink, (output/'audit.jsonl.partial').open('w') as audit:
        for source in sources:
            asset = downloads[source['key']]
            if asset['status']!='complete' or asset['revision']!=source['revision']: raise ValueError('Source is not pinned/complete')
            for relative in source['files']:
                path = Path(asset['path'])/relative
                if sha256(path)!=asset['files'][relative]: raise ValueError('Source checksum changed')
                row_number = 0
                for batch in pq.ParquetFile(path).iter_batches(batch_size=32,use_threads=False):
                    for raw in batch.to_pylist():
                        locator = [source['repository'],source['revision'],relative,row_number]
                        row_number += 1;counts['scanned'] += 1
                        try:
                            question,response = raw_pair(source['key'],raw)
                            normalized = normalize_native_response(response)
                        except ValueError:
                            counts['non_native'] += 1
                            continue
                        messages = [dict(role='user',content=question),dict(role='assistant',content=normalized['assistant'])]
                        ids,positions,encoding = encode(tokenizer,messages,config['family'],config['context_window'])
                        gid = question_group_id(question)
                        reason = None
                        if encoding['original_tokens']<128: reason='length_short'
                        elif encoding['truncated']: reason='length_long'
                        elif gid in seen: reason='duplicate_question'
                        else:
                            seen.add(gid)
                            if matcher.match(question): reason='test_overlap'
                        if reason:
                            counts[reason] += 1
                            audit.write(json.dumps(dict(id=object_sha(locator),reason=reason))+'\n')
                            continue
                        row = dict(id=object_sha(locator),group_id=gid,source_key=source['key'],
                            source_dataset=source['repository'],source_revision=source['revision'],
                            source_file=relative,source_row=row_number-1,domain='other',messages=messages,
                            full_sequence_tokens=encoding['original_tokens'])
                        sink.write(json.dumps(row)+'\n')
                        counts['retained'] += 1;source_counts[source['key']] += 1
                print(json.dumps(dict(event='source_preprocessed',source=source['key'],file=relative,counts=counts)),flush=True)
    if set(source_counts)!={'stratos','nvidia','mixture'}: raise ValueError('One or more native sources are empty')
    for name in ('train','audit'): (output/f'{name}.jsonl.partial').replace(output/f'{name}.jsonl')
    atomic_json(output/'manifest.json',dict(status='complete',train_sha256=sha256(output/'train.jsonl'),
        source_keys=list(source_counts),sources=sources,source_counts=source_counts,counts=counts,
        tokenizer_sha256=downloads['slm']['files'],family=config['family'],
        test_decontamination=dict(rule='nonempty word5gram Jaccard >=0.8; representatives only',
            questions_sha256=sha256(args.heldout),inventory_sha256=sha256(args.heldout_manifest)),
        order=['native_format','full_length_128_to_context','exact_question_dedup','test_decontamination'],
        development_excluded=False))


def select_development(args):
    """Select balanced calibration questions and remove them from supplied test pools."""
    import re
    policy = json.loads(args.policy.read_text())
    def identity(question):
        """Normalize whitespace and case for exact question exclusion."""
        return re.sub(r'\s+', ' ', question).strip().casefold()
    pools = {key: [] for key in policy['benchmarks']}
    seen = {key: set() for key in pools}
    questions = {key: set() for key in pools}
    for row in read_jsonl(args.candidates):
        task = row['benchmark']
        if task not in pools:
            continue
        rule = policy['benchmarks'][task]
        if any(row.get(k) != rule[k] for k in ('source_dataset', 'source_split')):
            raise ValueError('Wrong development source: ' + task)
        key = str(row['id'])
        question = identity(row['question'])
        if not question or key in seen[task] or question in questions[task]:
            raise ValueError('Empty or duplicate calibration question: ' + task)
        seen[task].add(key); questions[task].add(question)
        pools[task].append(row)
    selected = []
    for task, rows in pools.items():
        if len(rows) < policy['per_benchmark']:
            raise ValueError('Insufficient calibration candidates: ' + task)
        # Source-based ranking keeps the shared MBPP calibration identical.
        rows.sort(key=lambda r: object_sha([policy['seed'], r['source_dataset'], r['source_split'], str(r['id'])]))
        for row in rows[:policy['per_benchmark']]:
            selected.append(dict(row, source_id=row['id'], id=task+':'+str(row['id']),
                                 domain=policy['benchmarks'][task]['domain']))
    excluded_questions = {identity(row['question']) for row in selected}
    excluded_ids = {(r['source_dataset'], str(r['source_id'])) for r in selected}
    tests = []
    removed = Counter()
    for row in read_jsonl(args.heldout):
        task = row['benchmark']
        if task not in pools:
            removed[task] += 1
            continue
        if row['split'] != 'test':
            raise ValueError('Expected test question inventory')
        if identity(row['question']) in excluded_questions or (task, str(row['heldout_id'])) in excluded_ids:
            removed[task] += 1
            continue
        tests.append(row)
    if set(r['benchmark'] for r in tests) != set(pools):
        raise ValueError('Missing test benchmarks after selection')
    output = args.work/'development'
    if output.exists():
        raise FileExistsError('Development selection is immutable; use a new work directory')
    output.mkdir(parents=True)
    for name, rows in [('development_questions', selected), ('test_questions', tests)]:
        (output/(name+'.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=True)+'\n' for r in rows))
    atomic_json(output/'test_inventory.json', dict(questions_sha256=sha256(output/'test_questions.jsonl'),
                counts=dict(Counter(r['benchmark'] for r in tests))))
    atomic_json(output/'manifest.json', dict(policy=policy, policy_sha256=sha256(args.policy),
        candidates_sha256=sha256(args.candidates), original_tests_sha256=sha256(args.heldout),
        selected_sha256=sha256(output/'development_questions.jsonl'),
        selected_counts=dict(Counter(r['benchmark'] for r in selected)),
        unique_questions=len(excluded_questions), removed_test_variants=dict(removed)))


def main():
    """Expose downloads, corpus rebuilding and model-specific encoding."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['download','build','encode','development'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--candidates',type=Path)
    p.add_argument('--policy',type=Path,default=HERE/'configs/development.json')
    p.add_argument('--sources',type=Path,default=HERE/'configs/sources.json')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--source-root',type=Path,help='Optional shared pinned dataset directory')
    p.add_argument('--heldout',type=Path);p.add_argument('--heldout-manifest',type=Path)
    p.add_argument('--development',type=Path);p.add_argument('--study',type=Path)
    a=p.parse_args()
    if not a.work.is_absolute(): p.error('--work must be an absolute path on your work/scratch volume')
    if HERE.parent in a.work.resolve().parents or a.work.resolve()==HERE.parent:
        p.error('Keep models/data/caches outside the code checkout')
    cache=a.work.parent/'cache'
    os.environ.setdefault('HF_HOME',str(cache/'huggingface'))
    os.environ.setdefault('HF_XET_CACHE',str(cache/'huggingface/xet'))
    os.environ.setdefault('XDG_CACHE_HOME',str(cache))
    temporary=a.work.parent/'tmp';temporary.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TMPDIR',str(temporary))
    if a.stage=='development':
        if not a.candidates or not a.heldout: p.error('--candidates and --heldout required')
        select_development(a)
    elif a.stage=='download':
        if not a.config: p.error('--config required')
        download(a)
    elif a.stage=='build':
        if not a.heldout or not a.heldout_manifest: p.error('--heldout and --heldout-manifest required')
        build(a)
    else:
        if not a.development or not a.study: p.error('--development and --study required')
        sys.path.insert(0, str(HERE))
        import train
        a.config=a.work/'model_config.json';a.corpus=a.work/'corpus/train.jsonl'
        a.corpus_manifest=a.work/'corpus/manifest.json';a.slm=a.llm=None
        train.prepare(a)


if __name__=='__main__': main()

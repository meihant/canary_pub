"""Restore pinned benchmark assets and freeze the shared balanced20 evaluation release."""
import argparse
import ast
from collections import Counter
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import urllib.request

HERE = Path(__file__).resolve().parents[2] / 'train'
sys.path.insert(0, str(HERE.parent))
from train import preprocessing
from tools.canary.release_io import atomic_json, object_sha
from tools.canary.data import read_jsonl, sha256


def write_rows(path, rows):
    """Write normalized records to a work-volume JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=True, default=str)+'\n' for r in rows))


def fetch(url, path):
    """Download an immutable URL atomically, reusing a completed local file."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'canary-benchmark-reproduction'})
    temporary = path.with_suffix(path.suffix+'.partial')
    with urllib.request.urlopen(request, timeout=180) as src, temporary.open('wb') as dst:
        shutil.copyfileobj(src, dst)
    temporary.replace(path)


def download(args, config):
    """Restore hash-checked historical pools and pinned upstream full test releases."""
    from huggingface_hub import snapshot_download, hf_hub_download
    source = args.work/'sources'
    for key, spec in config['local_snapshots'].items():
        dest = source/'historical'/(key+'.jsonl')
        if not dest.exists():
            original = args.historical_root/spec['path']
            if sha256(original) != spec['sha256']:
                raise ValueError('Historical snapshot hash mismatch: '+key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, dest)
        if sha256(dest) != spec['sha256']:
            raise ValueError('Copied historical snapshot changed: '+key)
    for key, spec in config['hub'].items():
        snapshot_download(spec['repository'], repo_type='dataset', revision=spec['revision'],
                          allow_patterns=spec['patterns'], local_dir=source/key, max_workers=2)
        print('Downloaded '+key, flush=True)
    for key, spec in config['github'].items():
        tree = source/key/'tree.json'
        fetch('https://api.github.com/repos/'+spec['repository']+'/git/trees/'+spec['revision']+'?recursive=1', tree)
        for row in json.loads(tree.read_text())['tree']:
            if row['type']=='blob' and any(fnmatch.fnmatch(row['path'], p) for p in spec['patterns']):
                fetch('https://raw.githubusercontent.com/'+spec['repository']+'/'+spec['revision']+'/'+row['path'], source/key/row['path'])
    for name, url in config['urls'].items():
        fetch(url, source/name)
    gold=config['zebra_gold']
    gold_file=hf_hub_download(gold['repository'],gold['file'],repo_type='dataset',revision=gold['revision'],local_dir=source/'zebra_gold')
    shutil.copyfile(gold_file,source/'zebra-gold.parquet')
    atomic_json(args.work/'zebra_gold_source.json',dict(repository=gold['repository'],revision=gold['revision'],sha256=sha256(source/'zebra-gold.parquet')))
    files = {str(p.relative_to(source)):sha256(p) for p in sorted(source.rglob('*'))
             if p.is_file() and '.cache' not in p.parts}
    atomic_json(args.work/'sources.json', dict(config=config, config_sha256=sha256(args.sources), files=files))


def record(task, key, question, problem=None, verifier=None, **extra):
    """Create a stable question identity with a complete evaluation prompt."""
    return dict(id=object_sha([task,str(key)])[:24], source_id=str(key), heldout_id=str(key),
                benchmark=task, task=task, split='test', question=question,
                raw_problem=question, problem=problem or question, verifier=verifier or {}, **extra)


def existing(task, rows):
    """Normalize preserved prompts without discarding evaluator metadata."""
    for row in rows:
        yield dict(row, benchmark=task, task=task, split='test',
                   heldout_id=str(row.get('source_id',row['id'])),
                   question=row.get('raw_problem',row['problem']))


def humaneval_rows(archive, gold_root, smoke=False):
    """Materialize the local EvalPlus tests and return their hash-bound prompts."""
    with gzip.open(archive,'rt') as stream:
        for i,row in enumerate(map(json.loads,stream)):
            if smoke and i>=2: break
            key=row['task_id'];gold=gold_root/'humanevalplus'/(key.replace('/','-')+'.json');atomic_json(gold,row)
            prompt='Complete the following Python function according to its specification. Return the complete implementation in a single Python code block, including any required imports.\n\n```python\n'+row['prompt']+'\n```'
            yield record('humanevalplus',key,row['prompt'],prompt,
                                dict(gold_file=str(gold.relative_to(gold_root)),gold_sha256=sha256(gold),entry_point=row['entry_point'],prompt=row['prompt']))


def assemble(args, config):
    """Build full evaluable test records and historical calibration candidates."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(2); pa.set_io_thread_count(2)
    source = args.work/'sources'
    receipt = json.loads((args.work/'sources.json').read_text())
    if receipt['config_sha256'] != sha256(args.sources):
        raise ValueError('Source configuration changed')
    for name, digest in receipt['files'].items():
        if sha256(source/name) != digest:
            raise ValueError('Source artifact changed: '+name)
    if not args.smoke:
        smoke=json.loads((args.work/'assemble_smoke.json').read_text())
        if smoke['code_sha256']!=sha256(Path(__file__)) or smoke['sources_sha256']!=sha256(args.work/'sources.json'):
            raise ValueError('Run assemble --smoke with the current code and sources first')
    def parquet_rows(path, columns=None):
        """Read bounded batches; smoke uses two real rows from each source shard."""
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2 if args.smoke else 16,use_threads=False,columns=columns):
            yield from batch.to_pylist()
            if args.smoke:
                break
    policy = json.loads(args.policy.read_text())
    tests = []; candidates = []
    def historical(key):
        """Read a pinned historical JSONL snapshot."""
        return list(read_jsonl(source/'historical'/(key+'.jsonl')))
    for task in ('aime2026','gsm8k','gpqa'):
        tests.extend(existing(task, historical(task+'_test')))
    for row in historical('math500_test'):
        tests.append(record('math500',row['unique_id'],row['problem'],
                            row['problem']+'\nPut your final answer in \\boxed{...}.',
                            dict(answer=row['answer']),subject=row['subject'],level=row['level']))
    for row in historical('ifeval_test'):
        tests.append(record('ifeval',row['key'],row['prompt'],verifier=row))
    for path in sorted((source/'mmlu_pro/data').glob('*.parquet')):
        for row in parquet_rows(path):
            options=[x for x in row['options'] if x!='N/A']
            prompt=row['question']+'\n\n'+'\n'.join(f'{chr(65+i)}) {v}' for i,v in enumerate(options))+'\n\nGive your final choice on a separate line as Answer: X (a single option letter).'
            item=record('mmlu_pro',row['question_id'],row['question'],prompt,dict(answer=row['answer']),category=row['category'])
            if path.name.startswith('validation-'):
                candidates.append(dict(item, source_dataset='mmlu_pro',source_split='validation'))
            elif path.name.startswith('test-'):
                tests.append(item)
    for path in sorted((source/'bbh/bbh').glob('*.json')):
        for i,row in enumerate(json.loads(path.read_text())['examples']):
            tests.append(record('bbh',f'{path.stem}-{i}',row['input'],row['input']+'\nGive only the short final answer after the marker Answer:.',dict(answer=row['target']),category=path.stem))
    for path in sorted((source/'livecodebench/release_v6').glob('*.parquet')):
        for row_number,row in enumerate(parquet_rows(path, ['platform','question_id','question_content','starter_code','difficulty'])):
            key=row['platform']+'-'+str(row['question_id'])
            gold=args.work/'gold/livecodebench'/(key+'.json')
            atomic_json(gold,dict(format='canary_parquet_gold_v1',parquet=str(Path('../../sources/livecodebench/release_v6')/path.name),
                                 parquet_sha256=receipt['files'][str(path.relative_to(source))],row_index=row_number,platform=row['platform'],question_id=str(row['question_id'])))
            prompt=row['question_content']
            if row['starter_code']:
                prompt+='\nImplement the following interface:\n```python\n'+row['starter_code']+'\n```'
            else:
                prompt+='\nWrite a complete Python program that reads standard input and prints the required output.'
            prompt+='\nReturn your solution in a single code block.'
            tests.append(record('livecodebench',key,row['question_content'],prompt,
                                dict(gold_file=str(gold.relative_to(args.work/'gold')),gold_sha256=sha256(gold)),category=row['difficulty']))
    tests.extend(humaneval_rows(source/'humanevalplus.jsonl.gz', args.work/'gold', args.smoke))
    template=None
    for node in ast.parse((source/'zebra_template.py').read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ZEBRA_GRID' for t in node.targets):
            template=ast.literal_eval(node.value)
    if template is None:
        raise ValueError('Missing ZebraLogic prompt template')
    zebra={}
    gold_receipt=json.loads((args.work/'zebra_gold_source.json').read_text())
    if sha256(source/'zebra-gold.parquet')!=gold_receipt['sha256']: raise ValueError('Zebra gold hash mismatch')
    zebra_gold={r['id']:r['solution'] for r in pq.read_table(source/'zebra-gold.parquet',use_threads=False).to_pylist()}
    for path in sorted((source/'zebralogic/grid_mode').glob('*.parquet')):
        for row in pq.read_table(path,use_threads=False).to_pylist():
            solution=zebra_gold[row['id']]
            if any(v=='___' for values in solution['rows'] for v in values): raise ValueError('Zebra gold contains placeholders')
            columns=solution['header'];n=len(solution['rows'])
            skeleton=dict(reasoning='Your reasoning here',solution={f'House {i+1}':{k:'___' for k in columns[1:]} for i in range(n)})
            prompt=template.replace('{puzzle}',row['puzzle']).replace('{json_template}',json.dumps(skeleton,indent=2))
            item=record('zebralogic',row['id'],row['puzzle'],prompt,
                        dict(id=row['id'],header=columns,num_houses=n,solution=solution,gold_sha256=gold_receipt['sha256']),category=row['size'])
            tests.append(item);zebra[row['id']]=item
    mbpp={row['text']:row for path in sorted((source/'mbpp/full').glob('validation-*.parquet')) for row in pq.read_table(path,use_threads=False).to_pylist()}
    for task,rule in policy['benchmarks'].items():
        if task=='mmlu_pro':
            continue
        if task=='aime2026':
            pool=[record(task,r['problem_idx'],r['problem'],r['problem']+'\nPut your final answer in \\boxed{...}.',dict(answer=str(r['answer']))) for r in historical('aime2025')]
        elif task in ('livecodebench','humanevalplus'):
            pool=[]
            for r in historical('mbpp_cal'):
                raw=mbpp[r['raw_problem']]
                pool.append(record(task,raw['task_id'],raw['text'],r['problem'],
                                   dict(reference_code=raw['code'],test_list=raw['test_list'],test_setup_code=raw.get('test_setup_code',''))))
        elif task=='zebralogic':
            pool=[dict(zebra[r['id']]) for r in historical('zebralogic_cal')]
        else:
            pool=list(existing(task,historical(task+'_cal')))
        for row in pool:
            # Use a common source identity when sharing MBPP across code benchmarks.
            candidates.append(dict(row,id=str(row.get('source_id',row['id'])),source_dataset=rule['source_dataset'],source_split=rule['source_split']))
    counts=dict(Counter(r['benchmark'] for r in tests))
    if not args.smoke and counts != config['expected_test_counts']:
        raise ValueError(('Incomplete full test pools',counts))
    if args.smoke:
        if set(counts)!=set(config['expected_test_counts']) or not all(counts.values()):
            raise ValueError('Smoke missed a benchmark')
        atomic_json(args.work/'assemble_smoke.json',dict(status='passed',code_sha256=sha256(Path(__file__)),
            sources_sha256=sha256(args.work/'sources.json'),counts=counts))
        print('PASS: real-source assembly smoke for all ten benchmark formats',flush=True)
        return
    write_rows(args.work/'calibration_candidates.jsonl', candidates)
    write_rows(args.work/'full_test_questions.jsonl', tests)
    print(json.dumps(dict(stage='assembled',test_counts=counts,candidate_counts=dict(Counter(r['benchmark'] for r in candidates)))),flush=True)


def freeze(args, config):
    """Select the release and materialize hash-bound evaluator-ready task splits."""
    args.candidates=args.work/'calibration_candidates.jsonl'
    args.heldout=args.work/'full_test_questions.jsonl'
    preprocessing.select_development(args)
    dest=args.work/'development'
    validation=list(read_jsonl(dest/'development_questions.jsonl'))
    tests=list(read_jsonl(dest/'test_questions.jsonl'))
    artifacts={}; counts={}
    for task in config['expected_test_counts']:
        counts[task]={}
        for split,rows in [('validation',validation),('test',tests)]:
            selected=[dict(r,split=split) for r in rows if r['benchmark']==task]
            for row in selected:
                # Filenames must be safe even when the upstream task ID contains '/'.
                row['selection_id']=row['id']
                row['id']=object_sha([task,row['heldout_id'],row['source_dataset'] if split=='validation' else 'test'])[:24]
            path=dest/'tasks'/task/(split+'.jsonl');write_rows(path,selected)
            artifacts[str(path.relative_to(dest))]=sha256(path)
            counts[task][split]=len(selected)
        v=list(read_jsonl(dest/'tasks'/task/'validation.jsonl'));t=list(read_jsonl(dest/'tasks'/task/'test.jsonl'))
        normalized=lambda r:re.sub(r'\s+',' ',r['question']).strip().casefold()
        if {normalized(r) for r in v}&{normalized(r) for r in t}:
            raise ValueError('Validation/test question overlap: '+task)
    for name in ['development_questions.jsonl','test_questions.jsonl','test_inventory.json','manifest.json']:
        artifacts[name]=sha256(dest/name)
    atomic_json(dest/'release.json',dict(version='balanced20_v1',seed=42,status='complete',
        counts=counts,validation_records=len(validation),test_records=len(tests),
        sources_sha256=sha256(args.work/'sources.json'),zebra_gold_source=json.loads((args.work/'zebra_gold_source.json').read_text()),policy_sha256=sha256(args.policy),
        files=artifacts,code_sha256={p.name:sha256(p) for p in [Path(__file__),HERE/'preprocessing.py']}))
    print(json.dumps(dict(stage='frozen',root=str(dest),counts=counts)),flush=True)


def main():
    """Run one reproducible release stage using a work-only storage root."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['download','assemble','freeze'])
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--historical-root',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--sources',type=Path,default=HERE/'configs/benchmark_sources.json')
    parser.add_argument('--policy',type=Path,default=HERE/'configs/development.json')
    args=parser.parse_args();args.work=args.work.resolve()
    if HERE.parent==args.work or HERE.parent in args.work.parents:
        parser.error('Benchmark data must be outside the checkout')
    original_token=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'token'
    if not os.environ.get('HF_TOKEN') and original_token.is_file(): os.environ['HF_TOKEN']=original_token.read_text().strip()
    for key,suffix in [('HF_HOME','hf'),('HF_XET_CACHE','xet'),('XDG_CACHE_HOME','xdg'),('TMPDIR','tmp')]:
        path=args.work/'cache'/suffix;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    config=json.loads(args.sources.read_text())
    if args.stage=='download' and args.historical_root is None:
        parser.error('--historical-root required to restore historical calibration snapshots')
    globals()[args.stage](args,config)


if __name__=='__main__':
    main()

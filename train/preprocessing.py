"""Download pinned inputs and rebuild native-three length/dedup/decontamination data."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
# Direct script execution puts train.py ahead of the train namespace package.
if sys.path and Path(sys.path[0]).resolve() == HERE:
    sys.path.pop(0)
sys.path.insert(0,str(HERE.parent))
from tools.canary.data import read_jsonl, sha256
from tools.canary.release_io import atomic_json, object_sha


def resolve_benchmark_root(path=None):
    """Resolve the frozen benchmark release from CLI, environment or local registry."""
    if path is not None:
        return Path(path).resolve()
    value = os.environ.get('CANARY_BENCHMARK_ROOT')
    if value:
        return Path(value).resolve()
    registry = HERE/'configs/benchmark_default.local.json'
    if registry.exists():
        return Path(json.loads(registry.read_text())['root']).resolve()
    raise ValueError('Set CANARY_BENCHMARK_ROOT to the frozen balanced20 release')


def verify_benchmark_release(root):
    """Reject incomplete or changed frozen validation/test artifacts."""
    release = json.loads((root/'release.json').read_text())
    default = HERE/'configs/benchmark_default.json'
    if default.exists() and sha256(root/'release.json') != json.loads(default.read_text())['release_sha256']:
        raise ValueError('Benchmark release differs from the default frozen split')
    if release['status'] != 'complete' or release['validation_records'] != 200:
        raise ValueError('Incomplete balanced20 release')
    for name, digest in release['files'].items():
        if sha256(root/name) != digest:
            raise ValueError('Frozen benchmark artifact changed: '+name)
    return release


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
        if key in previous and previous[key].get('status') == 'complete':
            saved = previous[key]
            directory = Path(saved['path'])
            if saved.get('files') and all((directory/name).is_file() and sha256(directory/name)==digest
                                          for name,digest in saved['files'].items()):
                print(json.dumps(dict(event='download_verified',asset=key,revision=revision)),flush=True)
                continue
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
    from tools.canary.model_pair import encode
    from tools.canary.native_corpus import raw_pair, normalize_training_response, question_group_id
    from tools.canary.heldout import ProtectedMatcher
    config = json.loads((args.work/'model_config.json').read_text())
    downloads = json.loads((args.work/'downloads.json').read_text())
    sources = json.loads(args.sources.read_text())['sources']
    root = resolve_benchmark_root(args.benchmark_root)
    release = verify_benchmark_release(root)
    protected = []
    for split, filename in [('test','test_questions.jsonl'),('validation','development_questions.jsonl')]:
        for row in read_jsonl(root/filename):
            for variant, question in [('question',row['question']),('prompt',row.get('problem',row['question']))]:
                protected.append(dict(benchmark=row['benchmark'],split=split,heldout_id=str(row['heldout_id']),
                                      question_variant=variant,question=question))
    matcher = ProtectedMatcher(protected)
    tokenizer = AutoTokenizer.from_pretrained(config['slm'],local_files_only=True)
    output = args.work/'corpus'
    if (output/'manifest.json').exists(): raise FileExistsError('Corpus already exists; use a new work directory')
    output.mkdir(parents=True,exist_ok=True)
    seen = set();counts = Counter();source_counts = Counter();format_counts = Counter();format_rejections = Counter()
    format_policy = args.response_format_policy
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
                            normalized = normalize_training_response(response, format_policy)
                        except ValueError as error:
                            counts['format_rejected'] += 1
                            reason = str(error)
                            format_rejections[reason] += 1
                            audit.write(json.dumps(dict(id=object_sha(locator),source=locator,
                                reason='format_rejected',format_reason=reason,matches=[]))+'\n')
                            continue
                        format_counts[normalized['format_reason']] += 1
                        messages = [dict(role='user',content=question),dict(role='assistant',content=normalized['assistant'])]
                        ids,positions,encoding = encode(tokenizer,messages,config['family'],config['context_window'])
                        gid = question_group_id(question)
                        reason = None; matches = []
                        if encoding['original_tokens']>=config['context_window']: reason='length_long'
                        elif gid in seen: reason='duplicate_question'
                        else:
                            seen.add(gid)
                            matches = matcher.match(question)
                            if matches: reason='validation_or_test_overlap'
                        if reason:
                            counts[reason] += 1
                            audit.write(json.dumps(dict(id=object_sha(locator),reason=reason,matches=matches))+'\n')
                            continue
                        row = dict(id=object_sha(locator),group_id=gid,source_key=source['key'],
                            source_dataset=source['repository'],source_revision=source['revision'],
                            source_file=relative,source_row=row_number-1,domain='other',messages=messages,
                            full_sequence_tokens=encoding['original_tokens'],
                            response_format=dict(policy=format_policy,category=normalized['format_category'],reason=normalized['format_reason']))
                        sink.write(json.dumps(row)+'\n')
                        counts['retained'] += 1;source_counts[source['key']] += 1
                print(json.dumps(dict(event='source_preprocessed',source=source['key'],file=relative,counts=counts)),flush=True)
    if set(source_counts)!={'stratos','nvidia','mixture'}: raise ValueError('One or more native sources are empty')
    for name in ('train','audit'): (output/f'{name}.jsonl.partial').replace(output/f'{name}.jsonl')
    atomic_json(output/'manifest.json',dict(status='complete',train_sha256=sha256(output/'train.jsonl'),
        source_keys=list(source_counts),sources=sources,source_counts=source_counts,counts=counts,
        response_format=dict(policy=format_policy,target='<think>reasoning</think>final',accepted_before_other_filters=dict(format_counts),rejections=dict(format_rejections)),
        tokenizer_sha256=downloads['slm']['files'],family=config['family'],
        length_filter=dict(minimum_tokens=None,maximum_tokens_exclusive=config['context_window']),
        test_decontamination=dict(rule='normalized exact OR nonempty word5gram Jaccard >=0.8; validation AND test; representatives only',
            benchmark_release_sha256=sha256(root/'release.json'),
            test_questions_sha256=release['files']['test_questions.jsonl'],
            validation_questions_sha256=release['files']['development_questions.jsonl']),
        order=['response_format','full_length_lt_context_no_minimum','exact_question_dedup','test_decontamination'],
        development_excluded=True))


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
    duplicate_questions = Counter()
    for row in sorted(read_jsonl(args.candidates), key=lambda r:(r['benchmark'],str(r['id']))):
        task = row['benchmark']
        if task not in pools:
            continue
        rule = policy['benchmarks'][task]
        if any(row.get(k) != rule[k] for k in ('source_dataset', 'source_split')):
            raise ValueError('Wrong development source: ' + task)
        key = str(row['id'])
        question = identity(row['question'])
        if not question or key in seen[task]:
            raise ValueError('Empty question or duplicate calibration ID: ' + task)
        seen[task].add(key)
        if question in questions[task]:
            duplicate_questions[task] += 1
            continue
        questions[task].add(question)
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
    excluded_ids = {(r['source_dataset'], str(r['source_id'])) for r in selected
                    if r['source_dataset'] in ('ifeval', 'zebralogic')}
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
        unique_questions=len(excluded_questions), duplicate_candidate_questions=dict(duplicate_questions), removed_test_variants=dict(removed)))


def generate_development(args):
    """Generate once per SLM binding, or verify and bind an existing shared cache."""
    import fcntl
    import torch
    from transformers import AutoTokenizer
    from tools.canary.model_pair import load_model
    from tools.canary.native_corpus import question_group_id
    from tools.canary.development_prefix import generation_record, encode_prefix
    from tools.canary.validation_cache import cache_binding,model_files,record_path,read_response,write_response,finish,link_work,import_response
    root=resolve_benchmark_root(args.benchmark_root)
    verify_benchmark_release(root)
    config_path=args.config or args.work/'model_config.json'
    config=json.loads(config_path.read_text())
    questions=list(read_jsonl(root/'development_questions.jsonl'))
    if args.smoke:questions=questions[:2]
    binding=cache_binding(config,model_files(config['slm']),sha256(root/'release.json'))
    cache_root=args.response_cache_root or args.work.parent/'validation_cache'
    output=cache_root/object_sha(binding)
    output.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(config['slm'],local_files_only=True)
    source_config_hash=None
    if args.import_responses_from:
        source_config_path=args.import_responses_from/'model_config.json'
        source_config=json.loads(source_config_path.read_text())
        if cache_binding(source_config,model_files(source_config['slm']),binding['release_sha256'])!=binding:
            raise ValueError('Imported SLM/config does not match cache binding')
        source_config_hash=sha256(source_config_path)
    model=None;completed=[]
    with (output/'generation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=output/('smoke_passed.json' if args.smoke else 'passed.json')
        if args.cached_only and not receipt.exists():raise FileNotFoundError('Shared validation cache not complete')
        if not args.smoke and not (output/'smoke_passed.json').exists():
            raise ValueError('Run development-responses --smoke first')
        for question in questions:
            destination=record_path(output,question)
            if destination.exists():
                completed.append(read_response(destination,binding,question,len(tokenizer)));continue
            if args.cached_only or receipt.exists():raise ValueError('Frozen validation response missing')
            if args.import_responses_from:
                imported=import_response(args.import_responses_from,question,binding,tokenizer,source_config_hash)
                if imported is not None:
                    row,provenance=imported
                    write_response(destination,binding,question,row,provenance)
                    completed.append(row)
                    print(json.dumps(dict(event='development_response_imported',id=row['id'],source=provenance['path'])),flush=True)
                    continue
            prompt=question['problem']
            messages=[dict(role='user',content=prompt)]
            rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=tokenizer(rendered,add_special_tokens=False,return_tensors='pt').to(args.device)
            limit=config['context_window']-inputs['input_ids'].shape[1]-8
            if limit<=0:raise ValueError('Validation prompt exceeds context')
            if model is None:
                model=load_model(config['slm'],config.get('slm_revision'),args.device)
                torch.manual_seed(42)
            with torch.inference_mode():
                generated=model.generate(**inputs,do_sample=False,repetition_penalty=1.1,max_new_tokens=limit)
            new=generated[0,inputs['input_ids'].shape[1]:]
            eos=model.generation_config.eos_token_id
            eos=[eos] if isinstance(eos,int) else eos or []
            generation=generation_record(inputs['input_ids'][0].tolist(),new.tolist(),eos,limit)
            encode_prefix(generation,config['context_window'],len(tokenizer))
            prefix=rendered.rsplit('<|im_start|>assistant\n',1)[1] if config['family']=='qwen3' else ''
            answer=prefix+tokenizer.decode(new,skip_special_tokens=True)
            if not answer.strip():raise ValueError('Empty validation response')
            row=dict(id=destination.stem,benchmark=question['benchmark'],group_id=question_group_id(prompt),
                     domain=question['domain'],messages=messages+[dict(role='assistant',content=answer)],
                     question_id=question['id'],benchmark_release_sha256=binding['release_sha256'],generation=generation)
            write_response(destination,binding,question,row,
                provenance=dict(kind='generated',preprocessing_sha256=sha256(Path(__file__)),code_commit=os.environ.get('CANARY_CODE_COMMIT')))
            completed.append(row)
            print(json.dumps(dict(event='development_response',id=row['id'],completed=len(completed),
                stop_reason=generation['stop_reason'],generated_tokens=len(new))),flush=True)
        result=finish(output,binding,questions,completed,args.smoke)
        link_work(args.work,output)
        print(json.dumps(dict(event='shared_development_ready',path=str(output),cached_only=args.cached_only,
                              records=result['records'],stop_reasons=result['stop_reasons'])),flush=True)


def main():
    """Expose downloads, corpus rebuilding and model-specific encoding."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['download','build','encode','development','inference-data','benchmarks-download','benchmarks-assemble','benchmarks-freeze','development-responses'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--benchmark-root',type=Path)
    p.add_argument('--candidates',type=Path)
    p.add_argument('--policy',type=Path,default=HERE/'configs/development.json')
    p.add_argument('--sources',type=Path,default=HERE/'configs/sources.json')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--response-format-policy',choices=['native_only','native_or_structural'],default='native_or_structural',help='Normalize native tags and explicit structural boundaries; native_only reproduces the old filter')
    p.add_argument('--historical-root',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--response-cache-root',type=Path)
    p.add_argument('--import-responses-from',type=Path,help='Import verified canonical responses from a prior exact-token run')
    p.add_argument('--cached-only',action='store_true',help='Verify shared responses without generating or loading a model')
    p.add_argument('--benchmark-sources',type=Path,default=HERE/'configs/benchmark_sources.json')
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
    if a.stage == "inference-data":
        from tools.canary.inference_data import prepare
        prepare(a.work)
    elif a.stage.startswith('benchmarks-'):
        from tools.canary import benchmarks
        a.sources=a.benchmark_sources
        if a.stage=='benchmarks-download' and a.historical_root is None: p.error('--historical-root required')
        getattr(benchmarks,a.stage.split('-',1)[1])(a,json.loads(a.sources.read_text()))
    elif a.stage=='development-responses':
        generate_development(a)
    elif a.stage=='development':
        if not a.candidates or not a.heldout: p.error('--candidates and --heldout required')
        select_development(a)
    elif a.stage=='download':
        if not a.config: p.error('--config required')
        download(a)
    elif a.stage=='build':
        build(a)
    else:
        if not a.development or not a.study: p.error('--development and --study required')
        from train import train
        a.config=a.work/'model_config.json';a.corpus=a.work/'corpus/train.jsonl'
        a.corpus_manifest=a.work/'corpus/manifest.json';a.slm=a.llm=None
        train.prepare(a)


if __name__=='__main__': main()

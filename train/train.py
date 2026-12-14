"""Portable native-three relative-margin preparation, extraction and head training."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tools.canary.data import read_jsonl, sha256
from tools.canary.release_io import atomic_json, object_sha, torch_save, verify


def model_pin(identifier, revision):
    """Resolve remote revisions or hash all local model/tokenizer artifacts."""
    path = Path(identifier)
    if path.is_dir():
        files = sorted(p for p in path.rglob('*') if p.is_file() and p.suffix in ('.json','.safetensors','.model','.jinja'))
        if not any(p.suffix == '.safetensors' for p in files):
            raise ValueError('Missing model weights: ' + identifier)
        return dict(path=str(path.resolve()), revision=None,
                    files={str(p.relative_to(path)):sha256(p) for p in files})
    from huggingface_hub import model_info
    commit = model_info(identifier, revision=revision or 'main').sha
    return dict(path=identifier, revision=commit)


def check_pair(small, large):
    """Require identical token meanings before comparing candidate probabilities."""
    if small.get_vocab() != large.get_vocab():
        raise ValueError('SLM and LLM token IDs differ; cross-tokenizer routing is unsupported')
    for name in ('bos_token_id', 'eos_token_id', 'pad_token_id'):
        if getattr(small,name) != getattr(large,name):
            raise ValueError('SLM/LLM special token mismatch: ' + name)


def prepare(args):
    """Retokenize an audited three-source message corpus using the selected SLM."""
    from transformers import AutoConfig, AutoTokenizer
    from tools.canary.model_pair import encode
    study = args.study.resolve()
    if (study/'plan.json').exists():
        raise FileExistsError('Prepared studies are immutable; use a new directory')
    plan = json.loads(args.config.read_text())
    if plan.get('include_entropy') or plan.get('continuation') or plan.get('projection_dim') is None:
        raise ValueError('Expected the Native Margin Three recipe. See archive/ for earlier variants.')
    train_only=getattr(args,'train_only',False)
    plan['train_only']=train_only
    for key in ('slm','llm'):
        if getattr(args,key): plan[key] = getattr(args,key)
    if not train_only and plan.get('development_counts'):
        counts = Counter(r.get('benchmark') for r in read_jsonl(args.development))
        if dict(counts) != plan['development_counts']:
            raise ValueError('Development must contain exactly 20 records for each configured benchmark')
    keys=('slm',) if train_only else ('slm','llm')
    pins = {key:model_pin(plan[key],plan.get(key+'_revision')) for key in keys}
    tokenizers = [AutoTokenizer.from_pretrained(pins[k]['path'], revision=pins[k]['revision']) for k in keys]
    if not train_only:check_pair(*tokenizers)
    config = AutoConfig.from_pretrained(pins['slm']['path'],revision=pins['slm']['revision'])
    text_config = getattr(config,'text_config',config)
    plan.update(model_pins=pins,hidden_dim=text_config.hidden_size,feature_dim=2*text_config.hidden_size+plan['top_k'])
    plan.setdefault('slm_feature_cache',str(study.parent.parent/'slm_feature_cache'))
    plan['contract'] = dict(decoder={k:pins.get(v) for k,v in [('small','slm'),('large','llm')]},
        feature_version='small_last_hidden_top100_logits_candidate_embedding_v1',
        label='margin=1-p_teacher(slm_argmax)/p_teacher(llm_argmax); raw logits, FP32 ratio',
        prefix='native '+plan['family']+' conversation; preserve supplied assistant reasoning',
        context_window=plan['context_window'])
    try:
        commit = subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip()
    except subprocess.CalledProcessError:
        commit = os.environ.get("CANARY_CODE_COMMIT")
    plan['code_commit'] = commit
    plan['code_sha256'] = {
        str(p.relative_to(HERE.parent)): sha256(p)
        for folder in (HERE, HERE.parent / 'tools/canary', HERE.parent / 'tools/slurm')
        for p in sorted(folder.rglob('*.py'))
    }
    plan['source_sha256'] = {str(p.resolve()):sha256(p) for p in (args.corpus,args.development,args.corpus_manifest) if p is not None}
    manifest = json.loads(args.corpus_manifest.read_text())
    if manifest['train_sha256'] != sha256(args.corpus):
        raise ValueError('Corpus manifest does not match train JSONL')
    if set(manifest['source_keys']) != {'stratos','nvidia','mixture'}:
        raise ValueError('Expected native three-source corpus')
    if plan.get('benchmark_release_sha256'):
        expected=plan['benchmark_release_sha256']
        if not manifest.get('development_excluded') or manifest.get('test_decontamination',{}).get('benchmark_release_sha256')!=expected:
            raise ValueError('Training corpus must exclude the frozen validation AND test release')
        if not train_only and any(r.get('benchmark_release_sha256')!=expected for r in read_jsonl(args.development)):
            raise ValueError('Development responses belong to a different benchmark release')
    if not manifest.get('test_decontamination') or not manifest.get('sources'):
        raise ValueError('Corpus manifest must document source revisions and test decontamination')
    (study/'input').mkdir(parents=True,exist_ok=True)
    sources = set()
    stats = {}
    splits=[('train',args.corpus)] if train_only else [('train',args.corpus),('validation',args.development)]
    for split,path in splits:
        handles = [(study/f'input/extract-{split}-{i:03d}.jsonl').open('w')
                   for i in range(plan['extraction_shards'] if split=='train' else 1)]
        count = states = skipped = 0
        stop_reasons = Counter()
        seen = set()
        groups = set()
        try:
            with (study/f'input/{split}.jsonl').open('w') as index:
                for raw in read_jsonl(path):
                    if split=='train': sources.add(raw['source_key'])
                    if split=='validation' and 'generation' in raw:
                        from tools.canary.development_prefix import encode_prefix
                        ids,pos,encoding = encode_prefix(raw['generation'],plan['context_window'],len(tokenizers[0]))
                    else:
                        ids,pos,encoding = encode(tokenizers[0],raw['messages'],plan['family'],plan['context_window'])
                    # Do not silently truncate long native reasoning traces.
                    if encoding['truncated'] or not pos:
                        skipped += 1
                        continue
                    if split=='validation':
                        from tools.canary.native_sampling import sample_positions
                        pos = sample_positions(pos,raw['id'],512,plan['seed'])
                    row = dict(id=object_sha([split,raw['id']]),group_id=raw['group_id'],
                               domain=raw['domain'],split=split,response_tokens=len(pos))
                    if split=='validation':row['stop_reason']=raw.get('generation',{}).get('stop_reason','provided')
                    if row['id'] in seen: raise ValueError('Duplicate record identity')
                    seen.add(row['id'])
                    groups.add(row['group_id'])
                    if split=='validation' and row['domain'] not in plan['metric_groups']:
                        raise ValueError('Unknown development domain: '+row['domain'])
                    index.write(json.dumps(row)+'\n')
                    handles[count%len(handles)].write(json.dumps(dict(record=row,input_ids=ids,positions=pos))+'\n')
                    count += 1
                    states += len(pos)
                    if split=='validation' and 'generation' in raw:
                        stop_reasons[encoding['stop_reason']] += 1
        finally:
            for handle in handles: handle.close()
        if not count: raise ValueError('Empty split: '+split)
        if split=='validation' and count!=plan.get('expected_development_records',count):
            raise ValueError('Development membership must contain exactly '+str(plan['expected_development_records'])+' encodable records')
        stats[split] = dict(records=count,states=states,skipped=skipped,stop_reasons=dict(stop_reasons))
        if split=='train': training_groups=groups
        else: stats['development_overlap_groups']=len(groups & training_groups)
    if sources != {'stratos','nvidia','mixture'}: raise ValueError('Missing source population')
    plan['artifact_sha256'] = {str(p.relative_to(study)):sha256(p) for p in sorted((study/'input').glob('*.jsonl'))}
    atomic_json(study/'plan.json',plan)
    atomic_json(study/'data_summary.json',stats)


def extract(args, session=None):
    """Extract fresh model-pair-bound features and continuous teacher labels."""
    import torch
    from tools.canary.model_pair import load_model, extract_states
    from train.train_margin import load_record, validate_record
    session = {} if session is None else session
    if session.get('study') != str(args.study):
        session.clear(); session.update(study=str(args.study), plan=verify(args.study))
    plan = session['plan']
    mode = getattr(args, 'mode', 'combined')
    if mode not in ('combined','slm','teacher'): raise ValueError('Invalid extraction mode')
    if args.shard<0 or args.shard >= (plan['extraction_shards'] if args.split=='train' else 1):
        raise ValueError('Invalid shard')
    # Persistent workers validate and load each required model only once.
    models = session.setdefault('models', {})
    for key,device in [('slm',args.slm_device),('llm',args.llm_device)]:
        if (mode=='slm' and key=='llm') or (mode=='teacher' and key=='slm'):continue
        if key not in models:
            pin=plan['model_pins'][key]
            for name,digest in pin.get('files',{}).items():
                if sha256(Path(pin['path'])/name)!=digest:raise ValueError('Model artifact changed')
            models[key]=load_model(pin['path'],pin['revision'],device)
    import transformers
    from tools.canary.slm_cache import model_identity,get_features
    identity=model_identity(plan,dict(torch=str(torch.__version__),transformers=str(transformers.__version__),cuda=torch.version.cuda))
    import time
    started=time.monotonic()
    cache_hits=cache_misses=0
    count = states = 0
    for full in read_jsonl(args.study/f'input/extract-{args.split}-{args.shard:03d}.jsonl'):
        row = full['record']
        path = args.study/f'artifacts/labels/{args.split}/{row["id"]}.pt'
        if path.exists() and mode!='slm':
            data = load_record(args.study,plan,row)
        else:
            def compute_small():
                if mode=='teacher':raise ValueError('Missing shared SLM features; finish producer first')
                return extract_states(models['slm'],full['input_ids'],full['positions'],plan['extraction_chunk'],plan['top_k'])
            small,hit=get_features(plan['slm_feature_cache'],identity,full['input_ids'],full['positions'],plan['feature_dim'],
                compute_small)
            cache_hits+=int(hit);cache_misses+=int(not hit)
            if mode=='slm':
                count+=1;states+=len(full['positions']);continue
            large = extract_states(models['llm'],full['input_ids'],full['positions'],plan['extraction_chunk'],plan['top_k'],small['candidates'])
            data = dict(id=row['id'],group_id=row['group_id'],source_row_sha256=object_sha(row),
                contract=plan['contract'],features=small['features'],margin=large['margin'],
                disagree=small['candidates']!=large['candidates'],small_candidates=small['candidates'],large_candidates=large['candidates'])
            validate_record(data,plan['feature_dim'])
            if not torch.isfinite(data['features']).all(): raise FloatingPointError('Nonfinite features')
            # Keep the large feature tensor only once; teacher labels stay pair-local.
            stored={key:value for key,value in data.items() if key!='features'}
            stored['slm_features']=small['reference']
            torch_save(path,stored)
        count += 1
        states += len(data['margin'])
    done = f'shard-{args.shard:02d}' if args.split=='train' else 'validation'
    directory='slm_extraction' if mode=='slm' else 'extraction'
    atomic_json(args.study/f'{directory}/{done}.json',dict(status='complete',records=count,states=states,mode=mode,seconds=time.monotonic()-started,slm_cache_hits=cache_hits,slm_cache_misses=cache_misses))


def search(args):
    """Fit the configured LR grid and select only by held-out validation soft BCE."""
    from train import train_margin
    plan=verify(args.study)
    if plan.get('matched_final_epoch') is not None:
        raise ValueError('Search requires validation selection, not a fixed deployment epoch')
    workers=getattr(args,'search_workers',1)
    if workers==1:
        for index in range(len(plan['learning_rates'])):train_margin.fit(args.study,plan,index)
    else:
        from concurrent.futures import ThreadPoolExecutor
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
        if workers!=2 or len(visible)<2:raise ValueError('Two visible GPUs required for parallel LR search')
        def lane(device):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[device])
            for index in range(device,len(plan['learning_rates']),workers):
                subprocess.run([sys.executable,'-P',str(HERE/'train.py'),'train','--study',str(args.study),'--index',str(index)],env=env,check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(lane,range(workers)))
    train_margin.select(args.study,plan)
    selected=json.loads((args.study/'training_complete.json').read_text())
    atomic_json(args.study/'hyperparameter_search.json',dict(status='complete',
        learning_rates=plan['learning_rates'],epochs=plan['training_epochs'],seed=plan['seed'],
        metric='minimum validation state-mean soft BCE',selected=selected['selected'],
        candidates=selected['candidates'],test_used=False,validation_merged_into_train=False,
        plan_sha256=sha256(args.study/'plan.json')))


def final_train(args):
    """Refit the selected configuration from the fixed seed on training data only."""
    from train import train_margin
    plan=verify(args.study)
    result=json.loads((args.study/'hyperparameter_search.json').read_text())
    if result['status']!='complete' or result['plan_sha256']!=sha256(args.study/'plan.json'):
        raise ValueError('Missing or stale hyperparameter search')
    best=result['selected']
    final=args.study/'final_refit'
    final.mkdir(exist_ok=True)
    (final/'artifacts').mkdir(exist_ok=True)
    for relative in ('input','artifacts/labels','artifacts/normalization.pt','normalization.json'):
        destination=final/relative
        if not destination.exists():destination.symlink_to((args.study/relative).resolve())
    final_plan=dict(plan,learning_rates=[best['learning_rate']],training_epochs=[best['epoch']],
                    matched_final_learning_rate=best['learning_rate'],matched_final_epoch=best['epoch'])
    if (final/'plan.json').exists():
        if json.loads((final/'plan.json').read_text())!=final_plan:raise ValueError('Final refit plan changed')
    else:atomic_json(final/'plan.json',final_plan)
    train_margin.fit(final,final_plan,0)
    train_margin.select(final,final_plan)
    completion=json.loads((final/'training_complete.json').read_text())
    atomic_json(args.study/'final_training_complete.json',dict(status='complete',
        learning_rate=best['learning_rate'],epochs=best['epoch'],seed=plan['seed'],
        search_sha256=sha256(args.study/'hyperparameter_search.json'),
        final_plan_sha256=sha256(final/'plan.json'),
        deployment_checkpoint=completion['deployment_checkpoint'],
        deployment_checkpoint_sha256=completion['deployment_checkpoint_sha256'],
        validation_merged_into_train=False,test_used=False))


def main():
    """Dispatch portable stages with explicit inputs and model configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','extract','normalize','train','select','search','final'])
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--slm');parser.add_argument('--llm')
    parser.add_argument('--corpus',type=Path);parser.add_argument('--development',type=Path)
    parser.add_argument('--corpus-manifest',type=Path)
    parser.add_argument('--split',choices=['train','validation'],default='train')
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--train-only',action='store_true',help='Prepare shared SLM training inputs without loading a teacher or waiting for validation responses')
    parser.add_argument('--mode',choices=['combined','slm','teacher'],default='combined')
    parser.add_argument('--search-workers',type=int,default=1)
    parser.add_argument('--slm-device',default='cuda:0');parser.add_argument('--llm-device',default='cuda:1')
    args = parser.parse_args()
    if args.stage=='prepare':
        for name in (('config','corpus','corpus_manifest') if args.train_only else ('config','corpus','development','corpus_manifest')):
            if getattr(args,name) is None: parser.error('--'+name.replace('_','-')+' is required for prepare')
        prepare(args)
    elif args.stage=='extract': extract(args)
    elif args.stage=='search': search(args)
    elif args.stage=='final': final_train(args)
    else:
        from train import train_margin
        plan = verify(args.study)
        if args.stage=='normalize': train_margin.normalize(args.study,plan)
        elif args.stage=='train': train_margin.fit(args.study,plan,args.index)
        else: train_margin.select(args.study,plan)


if __name__=='__main__': main()

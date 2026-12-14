"""Prepare data, extract features and train the Native Margin Three router.

The soft target is 1 - p_teacher(SLM top-1) / p_teacher(LLM top-1).
Hard disagreement is recorded only for diagnostics.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
# Direct script execution puts train.py ahead of the train namespace package.
if sys.path and Path(sys.path[0]).resolve() == HERE:
    sys.path.pop(0)
sys.path.insert(0, str(HERE.parent))
from tools.canary.data import read_jsonl, sha256
from tools.canary.release_io import atomic_json, object_sha, torch_save, verify


DOMAINS=['math','code','instruction_following']
SOFT_LABEL = 'margin = 1 - p_teacher(small_argmax) / p_teacher(large_argmax); same raw unpenalized prefix; continuous [0,1]'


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


def validate_record(data, width=None):
    import torch
    x, margin, hard = data['features'], data['margin'], data['disagree']
    if x.dtype != torch.float16 or margin.dtype != torch.float32 or hard.dtype != torch.bool:
        raise ValueError('Expected features FP16, margin FP32, and separate hard disagreement bool')
    if margin.ndim != 1 or hard.shape != margin.shape or x.ndim != 2 or len(x) != len(margin):
        raise ValueError('Feature, soft target, and hard reference shapes differ')
    if width is not None and x.shape[1] != width:
        raise ValueError('Feature width differs from plan')
    if not torch.isfinite(margin).all() or not ((margin >= 0) & (margin <= 1)).all():
        raise ValueError('Soft margin target must be finite and in [0,1]')
    if not torch.isfinite(x).all():
        raise ValueError('Features must be finite')
    if 'small_candidates' in data and not torch.equal(hard, data['small_candidates'] != data['large_candidates']):
        raise ValueError('Hard disagreement differs from candidates')
    return data


def margin_metrics(logits, margins, hard_disagreement, budget=.15):
    """Soft losses plus explicitly separate binary-reference diagnostics."""
    import numpy as np
    from tools.canary.diagnostics import probability, summarize
    z = np.asarray(logits, dtype=np.float64)
    target = np.asarray(margins, dtype=np.float64)
    hard = np.asarray(hard_disagreement)
    if z.ndim != 1 or not len(z) or target.shape != z.shape or hard.shape != z.shape:
        raise ValueError('Expected equally sized nonempty one-dimensional arrays')
    if hard.dtype != np.bool_:
        raise ValueError('Hard disagreement reference must remain boolean, never margin.astype(bool)')
    if not np.isfinite(z).all() or not np.isfinite(target).all() or not ((target >= 0) & (target <= 1)).all():
        raise ValueError('Invalid logits or soft targets')
    pred = probability(z)
    bce = float((np.logaddexp(0, z) - target*z).mean())
    hard_metrics = summarize(z, hard, budget)
    return dict(states=len(z), soft_bce=bce, soft_mse=float(((pred-target)**2).mean()),
                soft_mae=float(np.abs(pred-target).mean()), target_mean=float(target.mean()),
                prediction_mean=float(pred.mean()), target_budget=budget,
                budget_threshold=hard_metrics['budget_threshold'],
                budget_threshold_method='prediction-only top-budget quantile; nearest feasible count, ties unsplit',
                hard_disagreement_reference=hard_metrics,
                hard_reference_note='Binary argmax disagreement labels only; these classification metrics do not score continuous margin targets.')


def checkpoint_schedule(plan, states):
    """Count actual buffered batches, including each buffer's partial batch."""
    epochs=plan['training_epochs']
    assert epochs and epochs==sorted(set(epochs))
    assert all(isinstance(e,int) and e>0 for e in epochs)
    capacity=plan['shuffle_buffer_states'];batch=plan['optimization_batch']
    assert states>0 and capacity>0 and batch>0
    full,tail=divmod(states,capacity)
    per_epoch=full*((capacity+batch-1)//batch)+(tail+batch-1)//batch
    return {epoch*per_epoch:epoch for epoch in epochs}


def rows_for(study,split):
    return list(read_jsonl(study/f'input/{split}.jsonl'))


def load_record(study,plan,row):
    import torch
    data=torch.load(study/f'artifacts/labels/{row["split"]}/{row["id"]}.pt',map_location='cpu',weights_only=True)
    digest=object_sha(row)
    assert data['source_row_sha256']==digest and data['contract']==plan['contract']
    if 'slm_features' in data:
        from tools.canary.slm_cache import read_reference
        shared=read_reference(data['slm_features'])
        if not torch.equal(shared['candidates'],data['small_candidates']):raise ValueError('SLM candidate reference mismatch')
        data['features']=shared['features']
    assert data['features'].shape==(row['response_tokens'],plan['feature_dim'])
    return validate_record(data, plan['feature_dim'])


def feature_buffers(study,plan,rows,epoch,buffer_states=None):
    """Each epoch visits every state once; shuffle questions and then buffered states."""
    import torch
    order=list(rows);random.Random(plan['seed']+epoch).shuffle(order)
    capacity=buffer_states or plan['shuffle_buffer_states']
    x=torch.empty((capacity,plan['feature_dim']),dtype=torch.float16)
    y=torch.empty(capacity,dtype=torch.float32);filled=0
    for row in order:
        data=validate_record(load_record(study,plan,row),plan['feature_dim']);offset=0;n=len(data['margin'])
        while offset<n:
            width=min(capacity-filled,n-offset)
            x[filled:filled+width].copy_(data['features'][offset:offset+width])
            y[filled:filled+width].copy_(data['margin'][offset:offset+width])
            offset+=width;filled+=width
            if filled==capacity:
                yield x,y
                x=torch.empty((capacity,plan['feature_dim']),dtype=torch.float16)
                y=torch.empty(capacity,dtype=torch.float32);filled=0
        del data
    if filled:yield x[:filled],y[:filled]


def epoch_boundary_resume(plan, states, step, seen):
    per_epoch=next(iter(checkpoint_schedule(dict(plan,training_epochs=[1]),states)))
    epoch,remainder=divmod(step,per_epoch)
    if remainder or seen != epoch*states:
        raise ValueError('Fast continuation requires an exact epoch boundary')
    return epoch


def batches(study,plan,rows,*,start_epoch=0,states=None):
    import torch
    epoch=start_epoch;generator=torch.Generator().manual_seed(plan['seed'])
    if start_epoch:
        if states is None:raise ValueError('Need exact epoch state count')
        full,tail=divmod(states,plan['shuffle_buffer_states'])
        # Restore the identical randperm stream without reading historical
        # feature files or materializing historical optimizer batches.
        for _ in range(start_epoch):
            for _ in range(full):torch.randperm(plan['shuffle_buffer_states'],generator=generator)
            if tail:torch.randperm(tail,generator=generator)
    while True:
        # One pending buffer overlaps disk reads with optimizer work.
        iterator=iter(feature_buffers(study,plan,rows,epoch))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(next,iterator,None)
            while (buffer:=future.result()) is not None:
                future=pool.submit(next,iterator,None)
                x,y=buffer;order=torch.randperm(len(y),generator=generator)
                for ids in order.split(plan['optimization_batch']):
                    yield x[ids],y[ids],epoch
        epoch+=1


def normalize(study,plan):
    """Fit feature statistics using every training state and no validation states."""
    import torch
    path=study/'artifacts/normalization.pt'
    if path.exists():return
    for i in range(plan['extraction_shards']):
        assert json.loads((study/f'extraction/shard-{i:02d}.json').read_text())['status']=='complete'
    sums=torch.zeros(plan['feature_dim'],device='cuda',dtype=torch.float64);squares=torch.zeros_like(sums)
    n=0;positive=0;started=time.monotonic()
    for i,row in enumerate(rows_for(study,'train')):
        data=load_record(study,plan,row)
        with torch.inference_mode():
            for chunk in data['features'].split(8192):
                x=chunk.cuda().float()
                sums+=x.sum(0,dtype=torch.float64);squares+=(x*x).sum(0,dtype=torch.float64)
        n+=len(data['disagree']);positive+=int(data['disagree'].sum())
        if i%500==0:print(json.dumps(dict(event='normalize',responses=i+1,states=n,seconds=time.monotonic()-started)),flush=True)
    mean=sums/n;std=(squares/n-mean.square()).clamp_min(1e-12).sqrt()
    torch_save(path,dict(mean=mean.float().cpu(),std=std.float().cpu(),states=n,disagreements=positive,
                        scope='all training states, no validation states',contract=plan['contract']))
    atomic_json(study/'normalization.json',dict(states=n,disagreements=positive,seconds=time.monotonic()-started,sha256=sha256(path)))


def validation(study,plan,model):
    import numpy as np
    import torch
    rows=rows_for(study,'validation');n=sum(r['response_tokens'] for r in rows)
    domains=plan.get('metric_groups',DOMAINS)
    logits=np.empty(n,dtype=np.float32);soft=np.empty(n,dtype=np.float32)
    truth=np.empty(n,dtype=bool);domain=np.empty(n,dtype=np.int32);offset=0
    stop=np.empty(n,dtype=np.int32);stop_names=('eos','length','provided')
    response_counts=Counter(row.get('stop_reason','provided') for row in rows)
    device=next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for row in rows:
            data=validate_record(load_record(study,plan,row),plan['feature_dim']);width=len(data['margin'])
            if width != row['response_tokens']:
                raise ValueError('Validation state count differs from frozen input')
            for start in range(0,width,8192):
                chunk=data['features'][start:start+8192]
                logits[offset+start:offset+start+len(chunk)]=model(chunk.to(device)).cpu().numpy()
            soft[offset:offset+width]=data['margin'].numpy()
            truth[offset:offset+width]=data['disagree'].numpy()
            stop[offset:offset+width]=stop_names.index(row.get('stop_reason','provided'))
            domain[offset:offset+width]=domains.index(row['domain']);offset+=width
    if offset != n:
        raise ValueError('Validation coverage differs from frozen state count')
    per_domain={d:margin_metrics(logits[domain==i],soft[domain==i],truth[domain==i],.15) for i,d in enumerate(domains) if (domain==i).any()}
    aggregate=margin_metrics(logits,soft,truth,.15)
    aggregate['by_stop_reason']={name:dict(responses=response_counts[name],
        **margin_metrics(logits[stop==i],soft[stop==i],truth[stop==i],.15))
        for i,name in enumerate(stop_names) if (stop==i).any()}
    aggregate['length_response_fraction']=response_counts['length']/len(rows)
    model.train()
    return per_domain,aggregate,n,float(truth.mean())


def fit(study,plan,index):
    """Train or resume one learning rate and save the requested checkpoints."""
    import torch
    import torch.nn.functional as F
    from tools.canary.checkpoint import CanaryHead, save
    torch.set_num_threads(8);torch.manual_seed(plan['seed'])
    lr=plan['learning_rates'][index]
    done=study/f'training/lr-{lr:.0e}{plan.get("completion_tag", "")}.json'
    if done.exists():return
    norm=torch.load(study/'artifacts/normalization.pt',map_location='cpu',weights_only=True)
    assert norm['contract']==plan['contract']
    schedule=checkpoint_schedule(plan,norm['states'])
    atomic_json(study/f'training/schedule-lr-{lr:.0e}.json',dict(train_states=norm['states'],
        checkpoints=[dict(step=s,epoch=e) for s,e in schedule.items()]))
    model = CanaryHead(
        hidden_dim=plan['hidden_dim'], top_k=plan['top_k'],
        projection_dim=plan['projection_dim'], widths=plan['widths'],
    ).cuda()
    model.mean.copy_(norm['mean']);model.std.copy_(norm['std'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=plan['weight_decay'])
    resume=study/f'artifacts/checkpoints/lr-{lr:.0e}/resume.pt'
    state=torch.load(resume,map_location='cpu',weights_only=True) if resume.exists() else None
    fast_resume=bool(state is not None and plan.get('resume_at_epoch_boundary'))
    start_epoch=epoch_boundary_resume(plan,norm['states'],state['step'],state['seen']) if fast_resume else 0
    if fast_resume:
        print(json.dumps(dict(event='resume_epoch_boundary',epoch=start_epoch,step=state['step'],
            states_seen=state['seen'],historical_feature_reads_skipped=True)),flush=True)
    rows=rows_for(study,'train');iterator=batches(study,plan,rows,start_epoch=start_epoch,states=norm['states'])
    batch_x,batch_y,batch_epoch=next(iterator)
    micro=1024;best=0
    while True:
        model.zero_grad(set_to_none=True)
        try:
            F.binary_cross_entropy_with_logits(model(batch_x[:micro].cuda()),batch_y[:micro].cuda()).backward()
            torch.cuda.synchronize();best=micro
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True);torch.cuda.empty_cache();break
        if micro==len(batch_y):break
        micro=min(len(batch_y),micro*2)
    if not best:raise RuntimeError('No optimizer microbatch fits')
    micro=best;model.zero_grad(set_to_none=True)
    candidates=[];seen=0;start_step=0;started=time.monotonic()
    if state is not None:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        candidates=state['candidates'];seen=state['seen'];start_step=state['step']
    # Deterministically replay the iterator position when resuming; never change
    # question split, normalization, or the sampled optimizer stream.
    loop_start=start_step+1 if fast_resume else 1
    for step in range(loop_start,max(schedule)+1):
        if step>loop_start:batch_x,batch_y,batch_epoch=next(iterator)
        if step<=start_step:continue
        optimizer.zero_grad(set_to_none=True);loss_sum=0.
        for start in range(0,len(batch_y),micro):
            loss=F.binary_cross_entropy_with_logits(model(batch_x[start:start+micro].cuda()),
                batch_y[start:start+micro].cuda(),reduction='sum')/len(batch_y)
            loss.backward();loss_sum+=float(loss.detach())
        if not math.isfinite(loss_sum): raise FloatingPointError('Nonfinite loss')
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();seen+=len(batch_y)
        if step==loop_start or step%100==0:
            atomic_json(study/f'training/progress-lr-{lr:.0e}.json',dict(step=step,loss=loss_sum,
                states_seen=seen,effective_epochs=seen/norm['states'],seconds=time.monotonic()-started,
                resumed_from_step=start_step))
        if step in schedule:
            completed_epoch=schedule[step]
            if completed_epoch is not None:
                assert seen==completed_epoch*norm['states'], (step,seen,completed_epoch,norm['states'])
                assert batch_epoch==completed_epoch-1
            if plan.get('evaluate_checkpoints', True):
                per_domain,aggregate,nval,val_fraction=validation(study,plan,model)
                score=-aggregate['soft_bce']
            else:
                per_domain,aggregate,nval,val_fraction={},dict(budget_threshold=None),0,None
                score=None
            item=dict(step=step,batch_loss=loss_sum,states_seen=seen,effective_epochs=seen/norm['states'],
                      optimizer_batch=plan['optimization_batch'],microbatch=micro)
            meta=dict(contract=plan['contract'],step=step,epoch=completed_epoch,learning_rate=lr,train_from_scratch=True,
                parent_checkpoint_sha256=None,normalization_fit='train_states_only',gold_prefix_training=True,
                validation=aggregate,per_domain=per_domain,selection_score=score,train_states=norm['states'],
                validation_states=nval,selected_threshold=aggregate['budget_threshold'],thinking_trace_supervision=True,
                validation_disagreement_fraction=val_fraction,training=item,
                state_order='shuffle all question files each epoch, shuffle each bounded buffer; no class resampling',
                training_target='soft_margin', soft_label_semantics=SOFT_LABEL,
                loss='unweighted_binary_cross_entropy_with_logits_soft_margin',
                selection_metric='negative_external_dev_soft_bce', selection_direction='maximize_negative_bce',
                hard_disagreement_role='diagnostic reference only; never used as the loss target or selection objective')
            path=study/f'artifacts/checkpoints/lr-{lr:.0e}/step-{step:05d}.pt'
            if not path.exists():save(path,model,meta)
            candidates.append(dict(**meta,checkpoint=str(path),checkpoint_sha256=sha256(path)))
            atomic_json(study/f'training/candidates-lr-{lr:.0e}.json',dict(candidates=candidates))
            torch_save(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                  candidates=candidates,seen=seen,step=step))
            print(json.dumps(dict(event='expanded_checkpoint',step=step,epoch=completed_epoch,
                                  learning_rate=lr,selection_score=score)),flush=True)
    atomic_json(done,dict(status='complete',candidates=candidates))


def _publish_head(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise FileExistsError('Refusing to replace another trained head: ' + str(destination))
        return
    shutil.copy2(source, destination)


def select(study,plan):
    """Publish the validation winner or the exact epoch requested for final refit."""
    candidates=[]
    for lr in plan['learning_rates']:
        result=json.loads((study/f'training/lr-{lr:.0e}.json').read_text())
        assert result['status']=='complete';candidates+=result['candidates']
    if not candidates or any(r['selection_score'] is None for r in candidates):
        raise ValueError('Every candidate requires held-out soft-BCE evaluation')
    dev_best=max(candidates,key=lambda r:(r['selection_score'],-r['step'],-r['learning_rate']))
    final_epoch=plan.get('matched_final_epoch')
    if final_epoch is None:
        selected=dev_best
        deployment_selection='minimum held-out mean soft BCE'
    else:
        matched=[r for r in candidates if r['epoch']==final_epoch]
        if plan.get('matched_final_learning_rate') is not None:
            matched=[r for r in matched if r['learning_rate']==plan['matched_final_learning_rate']]
        if len(matched)!=1:
            raise ValueError('Matched deployment epoch must identify one checkpoint; specify matched_final_learning_rate when needed')
        selected=matched[0]
        deployment_selection='fixed original matched hyperparameters; development optimum retained separately'
    _publish_head(selected['checkpoint'],study/'artifacts/d_head.pt')
    _publish_head(dev_best['checkpoint'],study/'artifacts/dev_best_head.pt')
    norm=json.loads((study/'normalization.json').read_text())
    atomic_json(study/'training_complete.json',dict(status='complete',selected=selected,dev_best=dev_best,candidates=candidates,
        train_states=norm['states'],validation_states=selected['validation_states'],
        train_disagreement_fraction=norm['disagreements']/norm['states'],
        validation_disagreement_fraction=selected['validation_disagreement_fraction'],
        selection_scope=deployment_selection, matched_final_epoch=final_epoch,
        deployment_checkpoint=str(study/'artifacts/d_head.pt'),
        deployment_checkpoint_sha256=sha256(study/'artifacts/d_head.pt'),
        dev_best_checkpoint=str(study/'artifacts/dev_best_head.pt'),
        dev_best_checkpoint_sha256=sha256(study/'artifacts/dev_best_head.pt'),
        dev_best_selection='minimum external-dev state-mean soft BCE; tie: earlier step then lower learning rate',
        soft_label_semantics=SOFT_LABEL,
        hard_disagreement_role='reference classification diagnostics only; not used for loss or checkpoint choice'))


def search(args):
    """Fit the configured LR grid and select only by held-out validation soft BCE."""
    plan=verify(args.study)
    if plan.get('matched_final_epoch') is not None:
        raise ValueError('Search requires validation selection, not a fixed deployment epoch')
    workers=getattr(args,'search_workers',1)
    if workers==1:
        for index in range(len(plan['learning_rates'])):
            fit(args.study, plan, index)
    else:
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
        if workers!=2 or len(visible)<2:raise ValueError('Two visible GPUs required for parallel LR search')
        def lane(device):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[device])
            for index in range(device,len(plan['learning_rates']),workers):
                subprocess.run([sys.executable,'-P',str(HERE/'train.py'),'train','--study',str(args.study),'--index',str(index)],env=env,check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(lane,range(workers)))
    select(args.study,plan)
    selected=json.loads((args.study/'training_complete.json').read_text())
    atomic_json(args.study/'hyperparameter_search.json',dict(status='complete',
        learning_rates=plan['learning_rates'],epochs=plan['training_epochs'],seed=plan['seed'],
        metric='minimum validation state-mean soft BCE',selected=selected['selected'],
        candidates=selected['candidates'],test_used=False,validation_merged_into_train=False,
        plan_sha256=sha256(args.study/'plan.json')))


def final_train(args):
    """Refit the selected configuration from the fixed seed on training data only."""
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
    fit(final,final_plan,0)
    select(final,final_plan)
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
        plan = verify(args.study)
        if args.stage=='normalize': normalize(args.study,plan)
        elif args.stage=='train': fit(args.study,plan,args.index)
        else: select(args.study,plan)


if __name__=='__main__': main()

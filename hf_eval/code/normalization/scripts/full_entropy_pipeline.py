"""Frozen full-path entropy teacher -> hidden-only p/v -> PUCT -> p evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import copy
import json
import math
from pathlib import Path
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.run_comb_jellies_persistent import atomic_json
from scripts.gsm8k_official_baselines import environment, verify


def emit(**data):
    print(json.dumps(data), flush=True)


def teacher(cursor, threshold, temperature):
    from comb_jellies.entropy_pv import entropy_probability
    def predict(features):
        import torch
        with torch.inference_mode():
            logp = cursor.small_logits.float().log_softmax(-1)
            entropy = float(-(logp.exp() * logp).sum())
        return entropy_probability(entropy, threshold, temperature), 0.
    return predict


def episode(env, row, *, kind, threshold=None, model=None, seed=42, collect=True, grade=True):
    from comb_jellies.search_policy_cursor import SearchPolicyCursor
    from comb_jellies.full_policy_search import FullMCTS, question_seed, sample_policy, search_episode
    started = time.monotonic()
    cursor = SearchPolicyCursor(env, row)
    predictor = teacher(cursor, threshold, .25) if kind == 'entropy' else model.predict
    progress = lambda n,c: emit(event='progress', id=row['id'], kind=kind, tokens=n, llm=c)
    rng_seed = question_seed(row['id'], seed)
    if kind == 'mcts':
        result = search_episode(cursor, FullMCTS(predictor, simulations=8), rng_seed, progress)
    else:
        result = sample_policy(cursor, predictor, rng_seed, collect=collect, grade=grade, progress=progress)
    if not grade:
        return result
    result.update(id=row['id'], kind=kind, seed=seed, num_tokens=len(cursor.tokens),
        output=env.tokenizer.decode(cursor.tokens, skip_special_tokens=True), output_token_ids=list(cursor.tokens),
        seconds=time.monotonic()-started, finish_reason=cursor.finish_reason,
        planning_forward_tokens=asdict(cursor.planning), compute=dict(cursor.compute), agreement_check=False)
    return result


def persist(folder, result, contract):
    import torch
    from comb_jellies.entropy_pv import FEATURE_VERSION
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / result['id']
    samples = result.pop('samples')
    if samples:
        features = torch.tensor([s.pop('features') for s in samples], dtype=torch.float16)
        payload = dict(feature_version=FEATURE_VERSION, id=result['id'], contract=contract,
            features=features, p_target=torch.tensor([s['p_target'] for s in samples]),
            v_target=torch.tensor([s['v_target'] for s in samples]))
        temp = stem.with_suffix('.pt.tmp'); torch.save(payload, temp); temp.replace(stem.with_suffix('.pt'))
    result.update(states=samples, contract=contract)
    atomic_json(stem.with_suffix('.json'), result)
    emit(event='completed', **{k:result[k] for k in ('id','kind','grade','large_count','num_tokens','reward','seconds')})


def parallel(env, rows, function, batch=16):
    scheduled = getattr(getattr(env, 'broker', None), 'parallel', None)
    if scheduled is not None:
        yield from scheduled(rows, function, batch)
        return
    with ThreadPoolExecutor(batch) as pool:
        futures = [pool.submit(function, row) for row in rows]
        for future in as_completed(futures):
            yield future.result()


def calibrate(study, plan, socket):
    dest = study/'calibration.json'
    if dest.exists(): return
    rows = list(read_jsonl(study/'input/validation.jsonl'))
    history_path = study/'calibration_progress.json'
    history = json.loads(history_path.read_text())['history'] if history_path.exists() else []
    env = environment(plan, socket)
    try:
        low, high = -4., math.log(env.small.config.vocab_size)+4.
        # Each fixed-seed trial measures full generated trajectories, without grading.
        for trial in range(plan['calibration_trials']):
            threshold = (low+high)/2
            if trial < len(history):
                item = history[trial]
                if abs(item['threshold']-threshold)>1e-12: raise ValueError('Calibration resume mismatch')
            else:
                values = list(parallel(env, rows, lambda row: episode(env,row,kind='entropy',threshold=threshold,collect=False,grade=False)))
                tokens = sum(v['routing_tokens'] for v in values); llm = sum(v['llm_choices'] for v in values)
                item = dict(trial=trial, threshold=threshold, tokens=tokens, llm=llm, fraction=llm/tokens)
                history.append(item); atomic_json(history_path,dict(history=history,uses_gold=False))
                emit(event='calibration', **item)
            if abs(item['fraction']-.15)<=plan['fraction_tolerance']: break
            if item['fraction']>.15: low=threshold
            else: high=threshold
        best = min(history,key=lambda x:abs(x['fraction']-.15))
        atomic_json(dest,dict(**best,history=history,uses_gold=False,target=.15,temperature=.25,
            within_tolerance=abs(best['fraction']-.15)<=plan['fraction_tolerance'],
            data_sha256=sha256(study/'input/validation.jsonl'),contract=plan['contract']))
    finally:
        env.broker.close()


def collect(study, plan, socket, kind, index):
    from comb_jellies.entropy_pv import load
    folder = study/'artifacts'/kind
    model = load(study/'artifacts/initial.pt','cuda')[0] if kind=='mcts' else None
    cal = json.loads((study/'calibration.json').read_text())
    rows = list(read_jsonl(study/'input'/f'train-{index:02d}.jsonl'))
    rows = [r for r in rows if not (folder/f'{r["id"]}.json').exists()]
    if not rows: return
    env = environment(plan,socket)
    try:
        for result in parallel(env,rows,lambda row:episode(env,row,kind=kind,threshold=cal['threshold'],model=model)):
            persist(folder,result,plan['contract'])
    finally:
        env.broker.close()
        atomic_json(study/'artifacts'/f'{kind}-batching-{index}.json',env.broker.metrics)


def tensors(study, plan, kind):
    import torch
    from comb_jellies.entropy_pv import FEATURE_VERSION
    rows = list(read_jsonl(study/'input/train.jsonl')); chunks=[]; groups=[]
    for group,row in enumerate(rows):
        stem=study/'artifacts'/kind/row['id']
        record=json.loads(stem.with_suffix('.json').read_text())
        item=torch.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True)
        if item['id']!=row['id'] or item['contract']!=plan['contract'] or item['feature_version']!=FEATURE_VERSION:
            raise ValueError('Trajectory contract mismatch')
        if len(item['features'])!=record['num_tokens'] or not (item['v_target']==record['reward']).all():
            raise ValueError('Trajectory target mismatch')
        chunks.append(item);groups.append(torch.full((len(item['features']),),group,dtype=torch.int16))
    return tuple(torch.cat([c[k] for c in chunks]) for k in ('features','p_target','v_target'))+(torch.cat(groups),)


def losses(model, data, indices, micro, backward=False):
    import torch
    import torch.nn.functional as F
    x,p,v=data; sums=torch.zeros(2,device='cuda'); total=len(indices)
    for ids in indices.split(micro):
        logits,value=model.outputs(x[ids].to('cuda').float())
        pl=F.binary_cross_entropy_with_logits(logits,p[ids].to('cuda'))
        vl=F.mse_loss(value,v[ids].to('cuda'))
        weight=len(ids)/total
        if backward: ((pl+vl)*weight).backward()
        sums+=torch.stack((pl.detach(),vl.detach()))*weight
    return {'policy_bce':float(sums[0]),'value_mse':float(sums[1]),'loss':float(sums.sum())}


def fit_steps(model,data,indices,steps,*,validation=None,checkpoints=(),on_checkpoint=None):
    import torch
    # Find largest safe power-of-two microbatch (all states if they fit).
    micro=min(len(indices),1024); best=micro
    while True:
        model.zero_grad(set_to_none=True)
        try:
            losses(model,data,indices[:micro],micro,True)
            torch.cuda.synchronize(); best=micro
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache();break
        if micro==len(indices):break
        micro=min(len(indices),micro*2)
    micro=best; model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    history=[]
    for step in range(1,steps+1):
        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                train=losses(model,data,indices,micro,True)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();break
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
                if micro<=1:raise
                micro=max(1,micro//2)
        if step in checkpoints or step==steps:
            with torch.inference_mode(): val=losses(model,data,validation,micro) if validation is not None else None
            item=dict(step=step,train=train,validation=val,microbatch=micro,global_batch=len(indices))
            history.append(item);emit(event='optimization',**item)
            if on_checkpoint:on_checkpoint(item)
    return history


def fit(study,plan,kind):
    import torch
    from comb_jellies.entropy_pv import HiddenPV,load,save
    from comb_jellies.network import NetworkConfig
    output=study/'artifacts'/('initial.pt' if kind=='entropy' else 'final.pt')
    if output.exists():return
    x,p,v,groups=tensors(study,plan,kind); data=(x,p,v)
    torch.set_num_threads(8);torch.manual_seed(42)
    all_indices=torch.arange(len(x))
    if kind=='entropy':
        # Fixed by-question validation avoids adjacent-state leakage.
        train_ids=torch.where(groups%5!=0)[0];val_ids=torch.where(groups%5==0)[0]
        def fresh(indices):
            torch.manual_seed(42); model=HiddenPV(NetworkConfig(x.shape[1])).cuda()
            model.mean.copy_(x[indices].float().mean(0).cuda())
            model.std.copy_(x[indices].float().std(0,unbiased=False).clamp_min(1e-6).cuda())
            return model
        model=fresh(train_ids)
        history=fit_steps(model,data,train_ids,300,validation=val_ids,checkpoints=(20,100,300),
            on_checkpoint=lambda item:atomic_json(study/'warmup_progress.json',item))
        chosen=min(history,key=lambda item:item['validation']['loss'])['step']
        del model;torch.cuda.empty_cache();model=fresh(all_indices)
        final=fit_steps(model,data,all_indices,chosen)
        metadata=dict(stage='entropy_distillation_and_terminal_value',selected_steps=chosen,
            selection=history,refit=final,train_questions=400,validation_questions=80,
            selection_metric='policy_bce + value_mse; training-only question split')
    else:
        model,initial_meta=load(study/'artifacts/initial.pt','cuda')
        history=fit_steps(model,data,all_indices,20)
        metadata=dict(stage='mcts_joint_pv',steps=20,history=history,
            initial_sha256=sha256(study/'artifacts/initial.pt'),train_questions=400)
    metadata.update(contract=plan['contract'],states=len(x),learning_rate=1e-4,policy_loss_scope='all_states')
    save(output,model,metadata);atomic_json(study/f'{kind}_fit.json',metadata)


def evaluate(study,plan,socket,index):
    from comb_jellies.entropy_pv import load
    kind=('entropy','initial','final')[index//3];seed=(42,43,44)[index%3]
    rows=list(read_jsonl(study/'input/validation.jsonl'))
    folder=study/'artifacts/evaluation'/f'{kind}-{seed}'
    rows=[r for r in rows if not (folder/f'{r["id"]}.json').exists()]
    if not rows:return
    model=load(study/'artifacts'/f'{kind}.pt','cuda')[0] if kind!='entropy' else None
    threshold=json.loads((study/'calibration.json').read_text())['threshold']
    env=environment(plan,socket)
    try:
        for result in parallel(env,rows,lambda row:episode(env,row,kind=kind,threshold=threshold,model=model,seed=seed,collect=False)):
            persist(folder,result,plan['contract'])
    finally:env.broker.close()


def smoke(study,plan,socket):
    import torch
    from comb_jellies.entropy_pv import HiddenPV,save,load
    from comb_jellies.network import NetworkConfig
    smoke_plan=copy.deepcopy(plan);smoke_plan['contract']['decoder']['max_new_tokens']=32
    env=environment(smoke_plan,socket)
    try:
        row=next(read_jsonl(study/'input/train.jsonl'))
        a=episode(env,row,kind='entropy',threshold=1.)
        samples=a['samples']; x=torch.tensor([s['features'] for s in samples]);p=torch.tensor([s['p_target'] for s in samples]);v=torch.tensor([s['v_target'] for s in samples])
        model=HiddenPV(NetworkConfig(x.shape[1])).cuda()
        fit_steps(model,(x,p,v),torch.arange(len(x)),2)
        path=study/'artifacts/smoke.pt'
        if not path.exists():save(path,model,dict(smoke=True))
        model,_=load(path,'cuda');b=episode(env,row,kind='mcts',model=model)
        c=episode(env,row,kind='network',model=model,collect=False)
        assert b['simulations']==8*len(b['actions'])
        assert all(s['v_target']==b['reward'] for s in b['samples'])
        assert x.shape[1]==env.small.config.hidden_size
        assert c['compute']['large_forward_calls']==c['large_count']
        atomic_json(study/'smoke.json',dict(status='passed',hidden_dim=x.shape[1],simulations=b['simulations'],
            tokens=len(b['actions']),contract=smoke_plan['contract'],seconds=a['seconds']+b['seconds']+c['seconds']))
    finally:env.broker.close()


def report(study,plan):
    results={}
    expected={r['id'] for r in read_jsonl(study/'input/validation.jsonl')}
    for kind in ('entropy','initial','final'):
        seeds=[]
        for seed in (42,43,44):
            rows=[json.loads(f.read_text()) for f in (study/'artifacts/evaluation'/f'{kind}-{seed}').glob('*.json')]
            if len(rows)!=40 or {r['id'] for r in rows}!=expected:raise ValueError('Incomplete evaluation')
            for r in rows:
                cost=r['actions'].count(0)
                if r['contract']!=plan['contract'] or r['large_count']!=cost or len(r['actions'])!=r['num_tokens']:
                    raise ValueError('Evaluation contract changed')
                reward=(r['grade']['status']=='correct')-.5*cost/(cost+800)
                if abs(r['reward']-reward)>1e-9:raise ValueError('Incorrect full-path reward')
            seeds.append(dict(seed=seed,accuracy=sum(r['grade']['status']=='correct' for r in rows)/40,
                mean_llm=sum(r['large_count'] for r in rows)/40,mean_tokens=sum(r['num_tokens'] for r in rows)/40,
                llm_fraction=sum(r['large_count'] for r in rows)/sum(r['num_tokens'] for r in rows),
                mean_reward=sum(r['reward'] for r in rows)/40))
        results[kind]=dict(seeds=seeds,mean={k:sum(s[k] for s in seeds)/3 for k in seeds[0] if k!='seed'})
    atomic_json(study/'report.json',dict(status='complete',results=results,contract=plan['contract'],
        evaluation_is_development=True,calibration=json.loads((study/'calibration.json').read_text())))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','calibrate','entropy','fit-initial','mcts','fit-final','evaluate','report'])
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--index',type=int,default=0);parser.add_argument('--grader-socket')
    args=parser.parse_args();plan=verify(args.study)
    if args.stage=='smoke':smoke(args.study,plan,args.grader_socket)
    elif args.stage=='calibrate':calibrate(args.study,plan,args.grader_socket)
    elif args.stage in ('entropy','mcts'):collect(args.study,plan,args.grader_socket,args.stage,args.index)
    elif args.stage.startswith('fit-'):fit(args.study,plan,'entropy' if args.stage=='fit-initial' else 'mcts')
    elif args.stage=='evaluate':evaluate(args.study,plan,args.grader_socket,args.index)
    else:report(args.study,plan)


if __name__=='__main__':main()

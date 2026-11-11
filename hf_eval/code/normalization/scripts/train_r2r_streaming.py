"""Bounded-memory R2R training over all extracted token states."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.gsm8k_official_baselines import verify
from scripts.run_comb_jellies_persistent import atomic_json

DOMAINS=['math','code','instruction_following']


def checkpoint_schedule(plan, states):
    """Count actual buffered batches, including each buffer's partial batch."""
    if 'training_epochs' not in plan:
        return {step: None for step in plan['training_steps']}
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
    digest=hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    assert data['source_row_sha256']==digest and data['contract']==plan['contract']
    assert data['features'].shape==(row['response_tokens'],plan['feature_dim'])
    assert torch.equal(data['disagree'],data['small_candidates']!=data['large_candidates'])
    return data


def feature_buffers(study,plan,rows,epoch,buffer_states=None):
    """Each epoch visits every state once; shuffle questions and then buffered states."""
    import torch
    order=list(rows);random.Random(plan['seed']+epoch).shuffle(order)
    capacity=buffer_states or plan['shuffle_buffer_states']
    x=torch.empty((capacity,plan['feature_dim']),dtype=torch.float16)
    y=torch.empty(capacity,dtype=torch.float32);filled=0
    for row in order:
        data=load_record(study,plan,row);offset=0;n=len(data['disagree'])
        while offset<n:
            width=min(capacity-filled,n-offset)
            x[filled:filled+width].copy_(data['features'][offset:offset+width])
            y[filled:filled+width].copy_(data['disagree'][offset:offset+width])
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
    import torch
    from scripts.entropy_disagreement_study import torch_save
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
    from comb_jellies.disagreement_budget_metrics import summarize
    rows=rows_for(study,'validation');n=sum(r['response_tokens'] for r in rows)
    domains=plan.get('metric_groups',DOMAINS)
    logits=np.empty(n,dtype=np.float32);truth=np.empty(n,dtype=bool);domain=np.empty(n,dtype=np.int32);offset=0
    model.eval()
    with torch.inference_mode():
        for row in rows:
            data=load_record(study,plan,row);width=len(data['disagree'])
            for start in range(0,width,8192):
                chunk=data['features'][start:start+8192]
                logits[offset+start:offset+start+len(chunk)]=model(chunk.cuda()).cpu().numpy()
            truth[offset:offset+width]=data['disagree'].numpy()
            domain[offset:offset+width]=domains.index(row['domain']);offset+=width
    per_domain={d:summarize(logits[domain==i],truth[domain==i],.15) for i,d in enumerate(domains) if (domain==i).any()}
    aggregate=summarize(logits,truth,.15)
    model.train()
    return per_domain,aggregate,n,float(truth.mean())


def fit(study,plan,index):
    import torch
    import torch.nn.functional as F
    from comb_jellies.r2r_disagreement_head import R2RDisagreementHead,save
    from scripts.entropy_disagreement_study import torch_save
    torch.set_num_threads(8);torch.manual_seed(plan['seed'])
    lr=plan['learning_rates'][index];done=study/f'training/lr-{lr:.0e}.json'
    if done.exists():return
    norm=torch.load(study/'artifacts/normalization.pt',map_location='cpu',weights_only=True)
    assert norm['contract']==plan['contract']
    schedule=checkpoint_schedule(plan,norm['states'])
    atomic_json(study/f'training/schedule-lr-{lr:.0e}.json',dict(train_states=norm['states'],
        checkpoints=[dict(step=s,epoch=e) for s,e in schedule.items()]))
    model=R2RDisagreementHead(projection_dim=plan['projection_dim'],widths=plan['widths'],
        include_entropy=plan.get('include_entropy',False)).cuda()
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
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();seen+=len(batch_y)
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
                score=(aggregate['at_budget']['macro_f1'] if plan.get('selection_metric')=='aggregate' else
                       sum(v['at_budget']['macro_f1'] for v in per_domain.values())/len(per_domain))
            else:
                # Final refit includes the former selection holdout. Do not
                # report its training-fit metrics as heldout validation.
                per_domain,aggregate,nval,val_fraction={},dict(budget_threshold=None),0,None
                score=None
            item=dict(step=step,batch_loss=loss_sum,states_seen=seen,effective_epochs=seen/norm['states'],
                      optimizer_batch=plan['optimization_batch'],microbatch=micro)
            meta=dict(contract=plan['contract'],step=step,epoch=completed_epoch,learning_rate=lr,train_from_scratch=not bool(plan.get('continuation')),
                parent_checkpoint_sha256=plan.get('continuation',{}).get('checkpoint_sha256'),normalization_fit='train_states_only',gold_prefix_training=True,
                validation=aggregate,per_domain=per_domain,selection_score=score,train_states=norm['states'],
                validation_states=nval,selected_threshold=aggregate['budget_threshold'],thinking_trace_supervision=True,
                validation_disagreement_fraction=val_fraction,training=item,
                state_order='shuffle all question files each epoch, shuffle each bounded buffer; no class resampling')
            if plan.get('continuation'):meta['continuation']=plan['continuation']
            path=study/f'artifacts/checkpoints/lr-{lr:.0e}/step-{step:05d}.pt'
            if not path.exists():save(path,model,meta)
            candidates.append(dict(**meta,checkpoint=str(path),checkpoint_sha256=sha256(path)))
            atomic_json(study/f'training/candidates-lr-{lr:.0e}.json',dict(candidates=candidates))
            torch_save(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                  candidates=candidates,seen=seen,step=step))
            print(json.dumps(dict(event='expanded_checkpoint',step=step,epoch=completed_epoch,
                                  learning_rate=lr,selection_score=score)),flush=True)
    atomic_json(done,dict(status='complete',candidates=candidates))


def select(study,plan):
    candidates=[]
    for lr in plan['learning_rates']:
        result=json.loads((study/f'training/lr-{lr:.0e}.json').read_text())
        assert result['status']=='complete';candidates+=result['candidates']
    selected=max(candidates,key=lambda r:(r['selection_score'],-r['step']))
    shutil.copy2(selected['checkpoint'],study/'artifacts/d_head.pt')
    norm=json.loads((study/'normalization.json').read_text())
    atomic_json(study/'training_complete.json',dict(status='complete',selected=selected,candidates=candidates,
        train_states=norm['states'],validation_states=selected['validation_states'],
        train_disagreement_fraction=norm['disagreements']/norm['states'],
        validation_disagreement_fraction=selected['validation_disagreement_fraction'],
        selection_scope=plan.get('checkpoint_selection','mean task validation MacroF1 at15percent selection; test answers never used')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['normalize','train','select'])
    p.add_argument('--study',type=Path,required=True);p.add_argument('--index',type=int,default=0)
    a=p.parse_args();plan=verify(a.study)
    if a.stage=='normalize':normalize(a.study,plan)
    elif a.stage=='train':fit(a.study,plan,a.index)
    else:select(a.study,plan)

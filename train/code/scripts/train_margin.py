"""Native-three margin supervision with unchanged features and bounded-memory training.

Loss target: m = 1 - p_teacher(s) / p_teacher(l), where s and l are the raw
SLM/LLM argmax tokens at the same prefix. Hard token disagreement is retained
only as a separate diagnostic label. The pipeline may inject load_record().
"""
from collections import Counter
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.release_io import verify
from scripts.release_io import atomic_json

DOMAINS=['math','code','instruction_following']
SOFT_LABEL = 'margin = 1 - p_teacher(small_argmax) / p_teacher(large_argmax); same raw unpenalized prefix; continuous [0,1]'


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
    from comb_jellies.disagreement_budget_metrics import probability, summarize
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
    if 'slm_features' in data:
        from scripts.slm_cache import read_reference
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
    import torch
    from scripts.release_io import torch_save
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
    import torch
    import torch.nn.functional as F
    from comb_jellies.r2r_disagreement_head import R2RDisagreementHead,save
    from scripts.release_io import torch_save
    torch.set_num_threads(8);torch.manual_seed(plan['seed'])
    lr=plan['learning_rates'][index]
    done=study/f'training/lr-{lr:.0e}{plan.get("completion_tag", "")}.json'
    if done.exists():return
    norm=torch.load(study/'artifacts/normalization.pt',map_location='cpu',weights_only=True)
    assert norm['contract']==plan['contract']
    schedule=checkpoint_schedule(plan,norm['states'])
    atomic_json(study/f'training/schedule-lr-{lr:.0e}.json',dict(train_states=norm['states'],
        checkpoints=[dict(step=s,epoch=e) for s,e in schedule.items()]))
    model=R2RDisagreementHead(hidden_dim=plan['hidden_dim'], top_k=plan['top_k'], projection_dim=plan['projection_dim'],widths=plan['widths'],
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
                state_order='shuffle all question files each epoch, shuffle each bounded buffer; no class resampling',
                training_target='soft_margin', soft_label_semantics=SOFT_LABEL,
                loss='unweighted_binary_cross_entropy_with_logits_soft_margin',
                selection_metric='negative_external_dev_soft_bce', selection_direction='maximize_negative_bce',
                hard_disagreement_role='diagnostic reference only; never used as the loss target or selection objective')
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


def _publish_head(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise FileExistsError('Refusing to replace another trained head: ' + str(destination))
        return
    shutil.copy2(source, destination)


def select(study,plan):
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


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['normalize','train','select'])
    p.add_argument('--study',type=Path,required=True);p.add_argument('--index',type=int,default=0)
    a=p.parse_args();plan=verify(a.study)
    if a.stage=='normalize':normalize(a.study,plan)
    elif a.stage=='train':fit(a.study,plan,a.index)
    else:select(a.study,plan)

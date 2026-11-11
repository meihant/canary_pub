"""Learn disagreement on saved400 paths, then evaluate entropy + predicted disagreement."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time
from comb_jellies.data import read_jsonl,sha256
from scripts.gsm8k_official_baselines import verify,environment
from scripts.full_entropy_pipeline import parallel,persist,emit
from scripts.full_path_budget_rates import next_threshold
from scripts.run_comb_jellies_persistent import atomic_json


def torch_save(path,data):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)


def sources(plan,split,row):
    base=Path(plan['source_study'])/'artifacts'
    folder=base/'entropy' if split=='train' else base/'evaluation/entropy-42'
    return folder/f'{row["id"]}.json',folder/f'{row["id"]}.pt'


def label(study,plan,index,socket,smoke=False):
    import torch
    from comb_jellies.disagreement_head import label_trajectory,FEATURE_VERSION
    split='train' if index<8 else 'development'
    source=study/'input'/f'{split}-{index if index<8 else index-8:02d}.jsonl'
    rows=list(read_jsonl(source));rows=rows[:1] if smoke else rows
    folder=study/'artifacts'/('smoke_labels' if smoke else f'labels/{split}')
    env=environment(plan,socket)
    try:
        for row in rows:
            dest=folder/f'{row["id"]}.pt';summary=folder/f'{row["id"]}.json'
            if dest.exists() and summary.exists():continue
            recfile,featurefile=sources(plan,split,row);rec=json.loads(recfile.read_text());saved=None
            if split=='train':saved=torch.load(featurefile,map_location='cpu',weights_only=True)['features']
            if smoke:
                rec=copy.deepcopy(rec);rec['actions']=rec['actions'][:128];rec['output_token_ids']=rec['output_token_ids'][:128]
                if saved is not None:saved=saved[:128]
            data=label_trajectory(env,row,rec,saved_features=saved,chunk_size=128)
            meta={k:v for k,v in data.items() if k not in ('features','disagree','entropy','small_candidates','large_candidates')}
            meta.update(id=row['id'],split=split,contract=plan['contract'],feature_version=FEATURE_VERSION,
                source_record_sha256=sha256(recfile),disagreements=int(data['disagree'].sum()),
                source_features=str(featurefile) if split=='train' else None)
            if split=='train':data.pop('features')
            data.update(meta);torch_save(dest,data);atomic_json(summary,meta);emit(event='labelled',**{k:meta[k] for k in ('id','split','states','disagreements','replay_selected_token_mismatches')})
    finally:env.broker.close()
    if smoke:atomic_json(study/'smoke.json',dict(status='passed',labels=128,positive_class='different_token'))


def dataset(study,plan,split):
    import torch
    rows=list(read_jsonl(study/'input'/('train.jsonl' if split=='train' else 'validation.jsonl')))
    xs=[];ys=[];groups=[];mismatch=0
    for i,row in enumerate(rows):
        data=torch.load(study/'artifacts/labels'/split/f'{row["id"]}.pt',map_location='cpu',weights_only=True)
        if data['id']!=row['id'] or data['contract']!=plan['contract']:raise ValueError('Label provenance mismatch')
        x=torch.load(data['source_features'],map_location='cpu',weights_only=True)['features'] if split=='train' else data['features']
        if len(x)!=len(data['disagree']):raise ValueError('Label-feature misalignment')
        xs.append(x);ys.append(data['disagree'].float());groups.append(torch.full((len(x),),i,dtype=torch.int16))
        mismatch+=data['replay_selected_token_mismatches']
    return torch.cat(xs),torch.cat(ys),torch.cat(groups),mismatch


def predictions(model,x,micro=8192):
    import torch
    with torch.inference_mode():return torch.cat([model(c.cuda()).cpu() for c in x.split(micro)])


def optimize(model,x,y,indices,steps,validation=None,milestones=(),callback=None):
    import torch
    import torch.nn.functional as F
    from comb_jellies.disagreement_head import metrics,f1_threshold
    n=len(indices);size=min(1024,n);best=0
    while True:
        model.zero_grad(set_to_none=True)
        try:
            ids=indices[:size];F.binary_cross_entropy_with_logits(model(x[ids].cuda()),y[ids].cuda()).backward();torch.cuda.synchronize();best=size
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True);torch.cuda.empty_cache();break
        if size==n:break
        size=min(n,size*2)
    if not best:raise RuntimeError('No classifier training microbatch fits')
    micro=best;model.zero_grad(set_to_none=True);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4);history=[]
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        for ids in indices.split(micro):
            z=model(x[ids].cuda());loss=F.binary_cross_entropy_with_logits(z,y[ids].cuda(),reduction='sum')/n;loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if step in milestones or step==steps:
            z=predictions(model,x);item=dict(step=step,train=metrics(z[indices].numpy(),y[indices].numpy()),microbatch=micro,global_batch=n)
            if validation is not None:
                zv=z[validation].numpy();yv=y[validation].numpy();threshold=f1_threshold(zv,yv)
                item.update(validation=metrics(zv,yv),validation_f1_threshold=threshold,
                    validation_at_selected_f1=metrics(zv,yv,threshold))
            history.append(item);emit(event='d_training',**item)
            if callback:callback(item)
    return history


def train(study,plan):
    import torch
    from comb_jellies.disagreement_head import DisagreementHead,save
    from comb_jellies.network import NetworkConfig
    dest=study/'artifacts/d_head.pt'
    if dest.exists():return
    torch.set_num_threads(8);x,y,g,mismatches=dataset(study,plan,'train')
    train_ids=torch.where(g%5!=0)[0];val_ids=torch.where(g%5==0)[0];all_ids=torch.arange(len(x))
    def fresh(ids):
        torch.manual_seed(42);model=DisagreementHead(NetworkConfig(x.shape[1])).cuda()
        model.mean.copy_(x[ids].float().mean(0).cuda());model.std.copy_(x[ids].float().std(0,unbiased=False).clamp_min(1e-6).cuda());return model
    model=fresh(train_ids)
    history=optimize(model,x,y,train_ids,max(plan['training_steps']),validation=val_ids,milestones=plan['training_steps'],
        callback=lambda item:atomic_json(study/'training_progress.json',item))
    selected=min(history,key=lambda h:h['validation']['bce'])
    del model;torch.cuda.empty_cache();model=fresh(all_ids)
    refit=optimize(model,x,y,all_ids,selected['step'])
    metadata=dict(contract=plan['contract'],positive_class='SLM_token != LLM_token',features='hidden_only',
        natural_class_ratio=True,train_questions=400,internal_fit_questions=320,internal_validation_questions=80,
        states=len(x),replay_mismatches=mismatches,selected_steps=selected['step'],lr=1e-4,
        selected_threshold=selected['validation_f1_threshold'],selection_metric='minimum question-heldout BCE',selection=history,refit=refit)
    save(dest,model,metadata);atomic_json(study/'training_complete.json',metadata)


def classify(study,plan):
    from comb_jellies.disagreement_head import load,metrics
    x,y,g,mismatch=dataset(study,plan,'development');model,meta=load(study/'artifacts/d_head.pt','cuda');z=predictions(model,x)
    result=dict(status='complete',questions=40,states=len(y),checkpoint_sha256=sha256(study/'artifacts/d_head.pt'),
        at_half=metrics(z.numpy(),y.numpy()),at_training_validation_f1=metrics(z.numpy(),y.numpy(),meta['selected_threshold']),
        replay_selected_token_mismatches=mismatch,replay_mismatch_fraction=mismatch/len(y),
        evaluation_scope='heldout40 saved entropy15 seed42 trajectories; full generated paths',
        d_training_used_these_questions=False)
    atomic_json(study/'classifier_report.json',result);print(json.dumps(result,indent=2))


def generate(env,row,head,threshold,weight,seed,grade=True):
    import torch
    from comb_jellies.search_policy_cursor import SearchPolicyCursor
    from comb_jellies.disagreement_head import routing_probability
    from comb_jellies.full_policy_search import sample_policy,question_seed
    cursor=SearchPolicyCursor(env,row);start=time.monotonic()
    def predict(features):
        with torch.inference_mode():
            logp=cursor.small_logits.float().log_softmax(-1);h=float(-(logp.exp()*logp).sum())
        return routing_probability(h,head.predict(features),weight,threshold),0.
    result=sample_policy(cursor,predict,question_seed(row['id'],seed),collect=False,grade=grade,
        progress=lambda n,c:emit(event='hybrid_progress',id=row['id'],tokens=n,llm=c))
    if not grade:return result
    result.update(id=row['id'],kind='entropy_disagreement',seed=seed,num_tokens=len(cursor.tokens),
        output=env.tokenizer.decode(cursor.tokens,skip_special_tokens=True),output_token_ids=list(cursor.tokens),
        seconds=time.monotonic()-start,finish_reason=cursor.finish_reason,planning_forward_tokens=asdict(cursor.planning),
        compute=dict(cursor.compute),agreement_check=False,weight=weight,threshold=threshold)
    return result


def calibrate(study,plan,socket):
    from comb_jellies.disagreement_head import load
    dest=study/'calibration.json'
    if dest.exists():return
    # Classifier evaluation must finish before routing experiments start.
    if not (study/'classifier_report.json').exists():raise ValueError('Classifier evaluation missing')
    model,_=load(study/'artifacts/d_head.pt','cuda');rows=list(read_jsonl(study/'input/validation.jsonl'))
    env=environment(plan,socket);history=[];progress=study/'calibration_progress.json'
    if progress.exists():history=json.loads(progress.read_text())['history']
    try:
        for trial in range(len(history),12):
            threshold=next_threshold(history,.15,plan['entropy_threshold']+.15*plan['weight'])
            results=list(parallel(env,rows,lambda row:generate(env,row,model,threshold,plan['weight'],42,grade=False)))
            llm=sum(r['llm_choices'] for r in results);tokens=sum(r['routing_tokens'] for r in results)
            item=dict(trial=trial,threshold=threshold,llm=llm,tokens=tokens,fraction=llm/tokens)
            history.append(item);atomic_json(progress,dict(history=history,uses_gold=False));emit(event='hybrid_calibration',**item)
            if abs(item['fraction']-.15)<=.005:break
        best=min(history,key=lambda h:abs(h['fraction']-.15))
        atomic_json(dest,dict(**best,history=history,target=.15,weight=plan['weight'],uses_gold=False,
            within_tolerance=abs(best['fraction']-.15)<=.005,checkpoint_sha256=sha256(study/'artifacts/d_head.pt')))
    finally:env.broker.close()


def evaluate(study,plan,index,socket):
    from comb_jellies.disagreement_head import load
    seed=(42,43,44)[index];folder=study/'artifacts/evaluation'/f'hybrid-{seed}'
    rows=[r for r in read_jsonl(study/'input/validation.jsonl') if not (folder/f'{r["id"]}.json').exists()]
    if not rows:return
    cal=json.loads((study/'calibration.json').read_text())
    if cal['checkpoint_sha256']!=sha256(study/'artifacts/d_head.pt'):raise ValueError('Classifier changed')
    model,_=load(study/'artifacts/d_head.pt','cuda');env=environment(plan,socket)
    try:
        for result in parallel(env,rows,lambda row:generate(env,row,model,cal['threshold'],plan['weight'],seed)):
            persist(folder,result,plan['contract'])
    finally:env.broker.close()


def report(study,plan):
    import csv
    from scripts.full_path_budget_rates import validate
    expected={r['id'] for r in read_jsonl(study/'input/validation.jsonl')};results={};table=[]
    for policy in ('random','entropy','hybrid'):
        seeds=[]
        for seed in (42,43,44):
            folder=study/'artifacts/evaluation'/f'{policy}-{seed}';rows=[json.loads(p.read_text()) for p in folder.glob('*.json')]
            if len(rows)!=40 or {r['id'] for r in rows}!=expected:raise ValueError('Incomplete evaluation')
            for r in rows:validate(r,plan['contract'],'entropy_disagreement' if policy=='hybrid' else policy,seed)
            seeds.append(dict(seed=seed,accuracy=sum(r['grade']['status']=='correct' for r in rows)/40,
                mean_llm=sum(r['large_count'] for r in rows)/40,mean_tokens=sum(r['num_tokens'] for r in rows)/40,
                mean_reward=sum(r['reward'] for r in rows)/40))
        mean={k:statistics.mean(s[k] for s in seeds) for k in seeds[0] if k!='seed'}
        mean['actual_llm_fraction']=mean['mean_llm']/mean['mean_tokens'];results[policy]=dict(seeds=seeds,mean=mean)
        table.append(dict(policy=policy,**mean))
    atomic_json(study/'report.json',dict(status='complete',questions=40,target=.15,weight=plan['weight'],results=results,
        classifier=json.loads((study/'classifier_report.json').read_text()),calibration=json.loads((study/'calibration.json').read_text())))
    with (study/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','labels','train','classify','calibrate','evaluate','report'])
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--index',type=int,default=0);parser.add_argument('--grader-socket')
    a=parser.parse_args();plan=verify(a.study)
    if a.stage in ('smoke','labels'):label(a.study,plan,a.index,a.grader_socket,smoke=a.stage=='smoke')
    elif a.stage=='train':train(a.study,plan)
    elif a.stage=='classify':classify(a.study,plan)
    elif a.stage=='calibrate':calibrate(a.study,plan,a.grader_socket)
    elif a.stage=='evaluate':evaluate(a.study,plan,a.index,a.grader_socket)
    else:report(a.study,plan)

"""Full-path probability routing at five budgets on a fixed 40-question dev set."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from comb_jellies.data import read_jsonl,sha256
from scripts.gsm8k_official_baselines import environment,verify
from scripts.full_entropy_pipeline import episode,parallel,persist,emit
from scripts.run_comb_jellies_persistent import atomic_json

RATES=(.05,.10,.15,.20,.40)
SEEDS=(42,43,44)


def name(rate):return f'rate{round(rate*100):02d}'


def spec(index):
    if not 0<=index<30:raise ValueError('Invalid policy index')
    policy='random' if index<15 else 'entropy'
    local=index%15
    return policy,RATES[local//3],SEEDS[local%3]


class ConstantPolicy:
    def __init__(self,llm_fraction):
        if not 0<=llm_fraction<=1:raise ValueError('Invalid probability')
        self.p=1-llm_fraction
    def predict(self,features):return self.p,0.


def next_threshold(history,target,initial):
    if not history:return initial
    lower=[r['threshold'] for r in history if r['fraction']>target]
    upper=[r['threshold'] for r in history if r['fraction']<target]
    if lower and upper:
        # Fraction can be mildly nonmonotone because changing the policy changes
        # the generated answer. Keep the smallest observed crossing interval.
        pairs=[(a,b) for a in lower for b in upper if a<b]
        if pairs:
            a,b=min(pairs,key=lambda p:p[1]-p[0]);return (a+b)/2
        best=min(history,key=lambda r:abs(r['fraction']-target))
        return best['threshold']+(.25/(len(history)+1))*(1 if best['fraction']>target else -1)
    step=min(2.,.25*2**(len(history)-1))
    return history[-1]['threshold']+(step if lower else -step)


def calibrate(study,plan,index,socket):
    rate=RATES[index];folder=study/'calibration'/name(rate);dest=folder/'result.json'
    if dest.exists():return
    rows=list(read_jsonl(study/'input/validation.jsonl'))
    progress=folder/'progress.json'
    history=json.loads(progress.read_text())['history'] if progress.exists() else []
    env=environment(plan,socket);tolerance=min(.005,rate*.05)
    try:
        for trial in range(len(history),plan['calibration_trials']):
            threshold=next_threshold(history,rate,plan['initial_threshold'])
            values=list(parallel(env,rows,lambda row:episode(env,row,kind='entropy',threshold=threshold,collect=False,grade=False)))
            tokens=sum(r['routing_tokens'] for r in values);llm=sum(r['llm_choices'] for r in values)
            record=dict(trial=trial,threshold=threshold,tokens=tokens,llm=llm,fraction=llm/tokens)
            history.append(record);atomic_json(progress,dict(history=history,target=rate,uses_gold=False))
            emit(event='calibration',target=rate,**record)
            if abs(record['fraction']-rate)<=tolerance:break
        best=min(history,key=lambda r:abs(r['fraction']-rate))
        atomic_json(dest,dict(**best,history=history,target=rate,temperature=.25,uses_gold=False,
            within_tolerance=abs(best['fraction']-rate)<=tolerance,tolerance=tolerance,
            data_sha256=sha256(study/'input/validation.jsonl'),contract=plan['contract']))
    finally:env.broker.close()


def evaluate(study,plan,index,socket):
    policy,rate,seed=spec(index);folder=study/'artifacts/evaluation'/name(rate)/f'{policy}-{seed}'
    cal=None
    if policy=='entropy':
        cal=json.loads((study/'calibration'/name(rate)/'result.json').read_text())
        if cal['target']!=rate or cal['contract']!=plan['contract'] or cal['uses_gold'] is not False or cal['data_sha256']!=sha256(study/'input/validation.jsonl'):
            raise ValueError('Calibration provenance mismatch')
    metadata=dict(contract=plan['contract'],policy=policy,target_fraction=rate,seed=seed,
        threshold=cal['threshold'] if cal else None,temperature=.25 if cal else None,
        input_sha256=sha256(study/'input/validation.jsonl'),reused=rate==.15 and policy=='entropy')
    meta=study/'metadata'/name(rate)/f'{policy}-{seed}.json'
    if meta.exists() and json.loads(meta.read_text())!=metadata:raise ValueError('Resume metadata changed')
    atomic_json(meta,metadata)
    rows=list(read_jsonl(study/'input/validation.jsonl'))
    rows=[r for r in rows if not (folder/f'{r["id"]}.json').exists()]
    if not rows:return
    model=ConstantPolicy(rate) if policy=='random' else None
    env=environment(plan,socket)
    try:
        for result in parallel(env,rows,lambda row:episode(env,row,kind=policy,
                threshold=cal['threshold'] if cal else None,model=model,seed=seed,collect=False)):
            result.update(target_llm_fraction=rate,entropy_threshold=cal['threshold'] if cal else None)
            persist(folder,result,plan['contract'])
    finally:
        env.broker.close();atomic_json(study/'telemetry'/name(rate)/f'{policy}-{seed}.json',env.broker.metrics)


def validate(record,contract,policy,seed):
    cost=record['actions'].count(0);tokens=len(record['actions'])
    if (record['contract']!=contract or record['kind']!=policy or record['seed']!=seed
        or record['agreement_check'] is not False or record['num_tokens']!=tokens
        or record['large_count']!=cost or record['reward_large_count']!=cost
        or not 0<tokens<=4096 or record['grade']['policy']!=contract['grading']
        or record['compute']['large_forward_calls']!=cost):raise ValueError('Invalid full-path trajectory')
    reward=(record['grade']['status']=='correct')-.5*cost/(cost+800)
    if abs(record['reward']-reward)>1e-9:raise ValueError('Reward scope mismatch')


def report(study,plan):
    expected={r['id'] for r in read_jsonl(study/'input/validation.jsonl')};results={};csv_rows=[]
    for rate in RATES:
        summaries={}
        for policy in ('random','entropy'):
            seeds=[]
            for seed in SEEDS:
                folder=study/'artifacts/evaluation'/name(rate)/f'{policy}-{seed}'
                rows=[json.loads(p.read_text()) for p in folder.glob('*.json')]
                if len(rows)!=40 or {r['id'] for r in rows}!=expected:raise ValueError('Missing or duplicate evaluations')
                metadata=json.loads((study/'metadata'/name(rate)/f'{policy}-{seed}.json').read_text())
                if metadata['policy']!=policy or metadata['target_fraction']!=rate or metadata['contract']!=plan['contract']:
                    raise ValueError('Evaluation metadata mismatch')
                for row in rows:
                    validate(row,plan['contract'],policy,seed)
                    if not metadata['reused'] and (row['target_llm_fraction']!=rate or row['entropy_threshold']!=metadata['threshold']):
                        raise ValueError('Rate or threshold changed')
                seeds.append(dict(seed=seed,correct=sum(r['grade']['status']=='correct' for r in rows),
                    accuracy=sum(r['grade']['status']=='correct' for r in rows)/40,
                    mean_llm=sum(r['large_count'] for r in rows)/40,
                    mean_tokens=sum(r['num_tokens'] for r in rows)/40,
                    llm_fraction=sum(r['large_count'] for r in rows)/sum(r['num_tokens'] for r in rows),
                    mean_reward=sum(r['reward'] for r in rows)/40))
            mean={k:statistics.mean(s[k] for s in seeds) for k in seeds[0] if k!='seed'}
            summaries[policy]=dict(seeds=seeds,mean=mean,accuracy_sample_std=statistics.stdev(s['accuracy'] for s in seeds))
            csv_rows.append(dict(target_fraction=rate,policy=policy,**mean))
        cal=json.loads((study/'calibration'/name(rate)/'result.json').read_text())
        results[name(rate)]=dict(target_fraction=rate,policies=summaries,entropy_calibration=cal)
    atomic_json(study/'report.json',dict(status='complete',questions=40,seeds=list(SEEDS),contract=plan['contract'],
        results=results,note='Development set; entropy calibration uses only LLM counts, not answer grades. Same questions repeated over seeds, not 120 independent questions.'))
    with (study/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    print(json.dumps(csv_rows,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['calibrate','evaluate','report'])
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--grader-socket');args=parser.parse_args();plan=verify(args.study)
    if args.stage=='calibrate':calibrate(args.study,plan,args.index,args.grader_socket)
    elif args.stage=='evaluate':evaluate(args.study,plan,args.index,args.grader_socket)
    else:report(args.study,plan)

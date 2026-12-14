"""Tune p/v on one immutable, already collected round; never sample new trees."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import uuid

from comb_jellies.data import sha256
from scripts.gsm8k_automated_study import read_plan, validate_candidate, evaluation_rows, summarize, ranking_key
from scripts.run_comb_jellies_persistent import atomic_json


def checked_plan(study):
    plan,base=read_plan(study)
    if sha256(Path(plan['starting_checkpoint']))!=plan['starting_checkpoint_sha256']:
        raise ValueError('Common starting p/v changed')
    if sha256(base/'collection_summary.json')!=plan['collection_summary_sha256']:
        raise ValueError('Frozen collection manifest changed')
    if json.loads((base/'collection_summary.json').read_text())['sampling_checkpoint_sha256']!=plan['starting_checkpoint_sha256']:
        raise ValueError('Replay was not collected with the specified starting model')
    return plan,base


def validate(candidate,base,plan):
    meta=validate_candidate(candidate,base)
    if (meta['parent_sha256']!=plan['starting_checkpoint_sha256']
            or meta['completion_file']!='collection_summary.json'
            or meta['source_episode_sha256']!=plan['source_episode_sha256']
            or meta['metrics']['step_offset']!=0):
        raise ValueError('Candidate does not use identical replay and starting model')
    return meta


def train(study):
    plan,base=checked_plan(study)
    for lr in plan['learning_rates']:
        group=sorted((c for c in plan['candidates'] if c['learning_rate']==lr),key=lambda c:c['steps'])
        missing=[]
        for c in group:
            if Path(c['checkpoint']).exists():validate(c,base,plan)
            elif c['reuse']:raise ValueError('Missing reused checkpoint')
            else:missing.append(c)
        if not missing:continue
        # One optimization trajectory per LR, save each requested milestone.
        # Publish only after the whole invocation passes. Interrupted attempts
        # may be retried from the fixed parent without mixing optimizer states.
        attempt=study/'attempts'/uuid.uuid4().hex;attempt.mkdir(parents=True)
        end=max(c['steps'] for c in missing);saves=sorted(c['steps'] for c in missing if c['steps']<end)
        output=attempt/f'step-{end:03d}.pt'
        command=['torchrun','--standalone','--nproc_per_node=2','--','scripts/refit_comb_jellies.py',
            '--run',str(base),'--checkpoint',plan['starting_checkpoint'],
            '--completion-file','collection_summary.json','--output',str(output),
            '--steps',str(end),'--learning-rate',str(lr),'--policy-scope','disagreement']
        if saves:command+=['--save-steps',*map(str,saves)]
        print(json.dumps({'phase':'replay_sweep_train','lr':lr,'steps':end,'milestones':saves}),flush=True)
        subprocess.run(command,check=True)
        for c in missing:
            temporary={**c,'checkpoint':str(attempt/f"step-{c['steps']:03d}.pt")}
            validate(temporary,base,plan)
        for c in missing:
            source=attempt/f"step-{c['steps']:03d}.pt";target=Path(c['checkpoint'])
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise FileExistsError(target)
            source.with_suffix('.metrics.json').replace(target.with_suffix('.metrics.json'))
            source.replace(target)
        attempt.rmdir()
    for c in plan['candidates']:validate(c,base,plan)
    atomic_json(study/'training_complete.json',{'candidates':len(plan['candidates']),
        'new_candidates':sum(not c['reuse'] for c in plan['candidates']),
        'starting_checkpoint_sha256':plan['starting_checkpoint_sha256'],'new_sampling':False})


def report(study):
    plan,base=checked_plan(study);ranked=[]
    for c in plan['candidates']:
        meta=validate(c,base,plan)
        rows=evaluation_rows(Path(c['evaluation']),Path(c['checkpoint']),base)
        ranked.append({**c,'checkpoint_sha256':sha256(Path(c['checkpoint'])),
            'validation':summarize(rows),'training_before':meta['metrics']['before'],
            'training_after':meta['metrics']['after']})
    ranked.sort(key=ranking_key,reverse=True)
    before=evaluation_rows(Path(plan['starting_evaluation']),Path(plan['starting_checkpoint']),base)
    final=evaluation_rows(Path(ranked[0]['evaluation']),Path(ranked[0]['checkpoint']),base)
    a={r['id']:r['grade']['status']=='correct' for r in before};b={r['id']:r['grade']['status']=='correct' for r in final}
    baseline={'name':'no_additional_update','checkpoint':plan['starting_checkpoint'],
        'checkpoint_sha256':plan['starting_checkpoint_sha256'],'validation':summarize(before),
        'steps':0,'learning_rate':0.}
    recommended=max([baseline,*ranked],key=ranking_key)
    previous=next(c for c in ranked if c['reuse'])
    result={'status':'complete','criterion':plan['selection_criterion'],'best_grid_candidate':ranked[0],
        'recommended_including_no_update':recommended,'before_update':baseline,
        'previous_round2_3e4_50':previous,'ranking':ranked,
        'paired_best_vs_before':{'improved':sum(b[k] and not a[k] for k in a),
            'regressed':sum(a[k] and not b[k] for k in a)},
        'scope':'Same 40 development questions repeatedly used for tuning; no independent-test claim',
        'new_sampling':False,'auto_next_sampling':False}
    atomic_json(study/'report.json',result)
    atomic_json(study/'status.json',{'status':'complete','report':str(study/'report.json')})
    print(json.dumps({k:result[k] for k in ['best_grid_candidate','recommended_including_no_update','paired_best_vs_before']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','report']);p.add_argument('--study',type=Path,required=True)
    args=p.parse_args();globals()[args.stage](args.study.resolve())

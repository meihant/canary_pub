"""Finite LR/step sweep, deterministic selection, frozen next round, final report."""
from portable_paths import portable_text
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

from comb_jellies.data import read_jsonl,sha256
from scripts.run_comb_jellies_persistent import atomic_json


def read_plan(study):
    plan=json.loads((study/'plan.json').read_text())
    base=Path(plan['base_run'])
    if sha256(base/'policy_value.pt')!=plan['base_checkpoint_sha256']:raise ValueError('Base checkpoint changed')
    if sha256(base/'input/train.jsonl')!=plan['train_sha256']:raise ValueError('Training data changed')
    if sha256(base/'input/validation.jsonl')!=plan['validation_sha256']:raise ValueError('Validation data changed')
    for row in plan['candidates']:
        if row['reuse'] and sha256(Path(row['checkpoint']))!=row['checkpoint_sha256']:
            raise ValueError('Reused checkpoint changed')
    return plan,base


def validate_candidate(candidate,base):
    path=Path(candidate['checkpoint']);meta=json.loads(path.with_suffix('.metrics.json').read_text())
    if (meta['learning_rates']!=[candidate['learning_rate']] or meta['policy_loss_scope']!='disagreement'
            or meta['value_loss_scope']!='all' or meta['metrics']['additional_steps']!=candidate['steps']
            or meta['train_sha256']!=sha256(base/'input/train.jsonl')):
        raise ValueError('Candidate configuration/provenance differs')
    if sha256(Path(meta['parent_checkpoint']))!=meta['parent_sha256']:raise ValueError('Candidate parent changed')
    return meta


def train(study):
    plan,base=read_plan(study)
    for lr in plan['learning_rates']:
        candidates=sorted([c for c in plan['candidates'] if c['learning_rate']==lr],key=lambda c:c['steps'])
        for c in candidates:
            if Path(c['checkpoint']).exists():validate_candidate(c,base)
        # Preserve existing 20-step Adam trajectory. Train 5/10 from online,
        # then continue that existing checkpoint to 50. Other rates run 0->50 once.
        has_reused20=any(c['reuse'] and c['steps']==20 for c in candidates)
        segments=[(0,10),(20,50)] if has_reused20 else [(0,50)]
        for start,end in segments:
            output=Path(next(c['checkpoint'] for c in candidates if c['steps']==end))
            if output.exists():continue
            available=[c for c in candidates if start<=c['steps']<end and Path(c['checkpoint']).exists()]
            resumed=max(available,key=lambda c:c['steps']) if available else None
            offset=resumed['steps'] if resumed else 0
            if offset<start:raise ValueError('Missing continuation checkpoint')
            checkpoint=Path(resumed['checkpoint']) if resumed else base/'policy_value.pt'
            saves=[c['steps'] for c in candidates if offset<c['steps']<end]
            command=['torchrun','--standalone','--nproc_per_node=2','--','scripts/refit_comb_jellies.py',
                '--run',str(base),'--output',str(output),'--checkpoint',str(checkpoint),
                '--steps',str(end-offset),'--step-offset',str(offset),'--policy-scope','disagreement',
                '--learning-rate',str(lr),'--save-steps',*map(str,saves)]
            print(json.dumps({'phase':'sweep_train','learning_rate':lr,'from_step':offset,'to_step':end}),flush=True)
            subprocess.run(command,check=True)
        for c in candidates:validate_candidate(c,base)
    atomic_json(study/'training_complete.json',{'candidates':len(plan['candidates']),'new_candidates':sum(not c['reuse'] for c in plan['candidates'])})


def evaluation_rows(folder,checkpoint,base,shards=(0,1)):
    rows=[];contract=json.loads((base/'policy_value.metrics.json').read_text())['contract']
    for rank in shards:
        part=folder/f'shard-{rank:03d}'
        meta=json.loads((part/'metadata.json').read_text())
        if (meta['checkpoint_sha256']!=sha256(checkpoint) or meta['contract']!=contract
                or meta['uses_gold_for_actions'] or meta['data_sha256']!=sha256(base/'input/validation'/f'shard-{rank:03d}.jsonl')):
            raise ValueError('Evaluation provenance differs')
        actual=[r for r in read_jsonl(part/'records.jsonl') if r['policy']=='network']
        expected={r['id'] for r in read_jsonl(base/'input/validation'/f'shard-{rank:03d}.jsonl')}
        if len(actual)!=len(expected) or {r['id'] for r in actual}!=expected:raise ValueError('Incomplete/duplicate evaluation')
        rows.extend(actual)
    return rows


def evaluate_sweep(study,shard,grader_socket):
    import gc
    import torch
    from comb_jellies.evaluation import evaluate
    from comb_jellies.hf_env import DecoderConfig,HFEnvironment
    from comb_jellies.grading_worker import RemoteOT114Grader
    from comb_jellies.decoding import sampling_kwargs
    plan,base=read_plan(study);env=None
    for candidate in plan['candidates']:
        validate_candidate(candidate,base)
        folder=Path(candidate['evaluation']);checkpoint=Path(candidate['checkpoint'])
        try:
            evaluation_rows(folder,checkpoint,base,shards=(shard,))
            continue
        except FileNotFoundError:pass
        except ValueError as error:
            if str(error)!='Incomplete/duplicate evaluation':raise
        if candidate['reuse']:raise ValueError('Reused evaluation is incomplete')
        args=SimpleNamespace(data=base/'input/validation'/f'shard-{shard:03d}.jsonl',
            checkpoint=checkpoint,output=folder/f'shard-{shard:03d}',policies=['network'],
            small=portable_text('__CANARY_MODEL_ROOT__/Qwen3-0.6B'),large=portable_text('__CANARY_MODEL_ROOT__/Qwen3-8B'),
            max_new_tokens=2048,search_horizon=512,context_window=4096,task='gsm8k',
            token_temperature=0.,token_top_p=1.,token_top_k=-1,token_seed=42,
            device='cuda',dtype='bfloat16',cost_k=100.,cost_lambda=.5,inference_batch=16,
            grader_socket=grader_socket,resume=True,limit=None)
        if env is None:
            decoder=DecoderConfig(args.small,args.large,args.max_new_tokens,args.device,args.dtype,**sampling_kwargs(args))
            env=HFEnvironment(decoder,RemoteOT114Grader(grader_socket))
        print(json.dumps({'phase':'candidate_evaluate','candidate':candidate['name'],'shard':shard}),flush=True)
        evaluate(args,environment=env)
        evaluation_rows(folder,checkpoint,base,shards=(shard,))
        gc.collect();torch.cuda.empty_cache()


def summarize(rows):
    n=len(rows)
    return {'questions':n,'correct':sum(r['grade']['status']=='correct' for r in rows),
        'accuracy':sum(r['grade']['status']=='correct' for r in rows)/n,
        'mean_reward':sum(r['reward'] for r in rows)/n,
        'mean_llm_choices_first512':sum(r['reward_large_count'] for r in rows)/n,
        'mean_output_tokens':sum(r['num_tokens'] for r in rows)/n}


def ranking_key(c):
    m=c['validation']
    return (m['mean_reward'],m['accuracy'],-m['mean_llm_choices_first512'],-c['steps'],-c['learning_rate'])


def select(study):
    plan,base=read_plan(study);candidates=[]
    for c in plan['candidates']:
        meta=validate_candidate(c,base)
        rows=evaluation_rows(Path(c['evaluation']),Path(c['checkpoint']),base)
        candidates.append({**c,'checkpoint_sha256':sha256(Path(c['checkpoint'])),
            'validation':summarize(rows),'training_metrics':meta['metrics']['after']})
    ranked=sorted(candidates,key=ranking_key,reverse=True)
    result={'criterion':plan['selection_criterion'],'best':ranked[0],'ranking':ranked,
        'scope':'Best within specified grid on reused 40-question development set, not an independent test estimate'}
    target=study/'selection.json'
    if target.exists() and json.loads(target.read_text())!=result:raise ValueError('Selection changed on resume')
    atomic_json(target,result)
    initial=study/'round2/initial_network.pt';source=Path(ranked[0]['checkpoint'])
    if initial.exists():
        if sha256(initial)!=sha256(source):raise ValueError('Round-two parent differs')
    else:
        temporary=initial.with_suffix('.tmp');shutil.copy2(source,temporary);temporary.replace(initial)
    atomic_json(study/'round2/selected_hyperparameters.json',ranked[0])
    print(json.dumps({'selected':ranked[0]},indent=2))
    return result


def collect(study,code):
    from scripts.collect_comb_jellies_frozen import collect_frozen
    plan,base=read_plan(study)
    selection=json.loads((study/'selection.json').read_text())['best']
    if sha256(study/'round2/initial_network.pt')!=selection['checkpoint_sha256']:raise ValueError('Wrong selected model')
    args=SimpleNamespace(run=study/'round2',data=base/'input/train.jsonl',workers=2,batch_questions=32,
        simulations=8,search_horizon=512,max_new_tokens=2048,inference_batch=16,temperature=1.,
        token_temperature=0.,token_top_p=1.,token_top_k=-1,token_seed=42,context_window=4096,task='gsm8k')
    cache=plan.get('prefix_cache')
    if cache and cache['enabled']:
        if json.loads(Path(cache['smoke_report']).read_text())['status']!='passed':
            raise ValueError('Prefix cache real-model smoke did not pass')
        args.prefix_cache_root=cache['root']
        args.prefix_cache_source=str(base)
    collect_frozen(args,code)


def update(study):
    read_plan(study);best=json.loads((study/'selection.json').read_text())['best'];run=study/'round2'
    output=run/'policy_value.pt'
    if output.exists():
        m=json.loads(output.with_suffix('.metrics.json').read_text())
        if (m['parent_sha256']!=best['checkpoint_sha256'] or m['metrics']['additional_steps']!=best['steps']
                or m['learning_rates']!=[best['learning_rate']] or m['completion_file']!='collection_summary.json'):
            raise ValueError('Completed round-two update differs')
        return
    subprocess.run(['torchrun','--standalone','--nproc_per_node=2','--','scripts/refit_comb_jellies.py',
        '--run',str(run),'--checkpoint',str(run/'initial_network.pt'),'--completion-file','collection_summary.json',
        '--output',str(output),'--steps',str(best['steps']),'--learning-rate',str(best['learning_rate']),
        '--policy-scope','disagreement'],check=True)


def report(study):
    plan,base=read_plan(study);selection=json.loads((study/'selection.json').read_text());best=selection['best']
    final=evaluation_rows(study/'round2/evaluation',study/'round2/policy_value.pt',base)
    before=evaluation_rows(Path(best['evaluation']),Path(best['checkpoint']),base)
    original=evaluation_rows(base/'evaluation',base/'policy_value.pt',base)
    a={r['id']:r['grade']['status']=='correct' for r in before};b={r['id']:r['grade']['status']=='correct' for r in final}
    result={'status':'complete','selected':best,'online_original':summarize(original),
        'selected_before_resampling':summarize(before),'after_round2':summarize(final),
        'paired_vs_selected':{'improved':sum(b[k] and not a[k] for k in a),'regressed':sum(a[k] and not b[k] for k in a)},
        'collection':json.loads((study/'round2/collection_summary.json').read_text()),
        'optimization':json.loads((study/'round2/policy_value.metrics.json').read_text()),
        'baseline_reference':json.loads((base/'report.json').read_text())['evaluation'],
        'scope':'Same 40-question development set used for hyperparameter selection and comparisons',
        'random_baseline_note':'Reused random baseline matched original online router cost, not necessarily final router cost'}
    atomic_json(study/'report.json',result)
    atomic_json(study/'status.json',{'status':'complete','report':str(study/'report.json')})
    print(json.dumps({k:result[k] for k in ['status','online_original','selected_before_resampling','after_round2','paired_vs_selected']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','evaluate','select','collect','update','report'])
    p.add_argument('--study',type=Path,required=True);p.add_argument('--shard',type=int,choices=[0,1])
    p.add_argument('--grader-socket');p.add_argument('--code',type=Path,default=Path.cwd())
    a=p.parse_args();a.study=a.study.resolve()
    if a.stage=='evaluate':evaluate_sweep(a.study,a.shard,a.grader_socket)
    elif a.stage=='collect':collect(a.study,a.code)
    else:globals()[a.stage](a.study)

"""Evaluate parent and final grid winner with deterministic p on every token."""
from portable_paths import portable_text
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from comb_jellies.data import sha256
from scripts.gsm8k_replay_sweep import checked_plan,validate
from scripts.gsm8k_automated_study import evaluation_rows
from scripts.run_comb_jellies_persistent import atomic_json


def selection(study,variant):
    plan=json.loads((study/'plan.json').read_text());sweep=Path(plan['source_sweep'])
    source,base=checked_plan(sweep)
    if source['starting_checkpoint_sha256']!=plan['parent_checkpoint_sha256']:
        raise ValueError('Parent checkpoint changed')
    if variant=='parent':
        selected={'name':'parent','checkpoint':source['starting_checkpoint'],
            'checkpoint_sha256':source['starting_checkpoint_sha256'],
            'window_evaluation':source['starting_evaluation']}
    elif variant=='best':
        result=json.loads((sweep/'report.json').read_text())
        if result['status']!='complete' or len(result['ranking'])!=20:
            raise ValueError('Need all 20 configurations evaluated before selecting best')
        best=result['best_grid_candidate'];validate(best,base,source)
        selected={'name':best['name'],'checkpoint':best['checkpoint'],
            'checkpoint_sha256':best['checkpoint_sha256'],'window_evaluation':best['evaluation'],
            'learning_rate':best['learning_rate'],'steps':best['steps'],
            'source_report_sha256':sha256(sweep/'report.json')}
    else:raise ValueError('Unknown model variant')
    if sha256(Path(selected['checkpoint']))!=selected['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    return selected,base


def evaluate_full(study,variant,scope,shard,grader_socket):
    from comb_jellies.evaluation import evaluate
    selected,base=selection(study,variant)
    if scope not in ('window','full'):raise ValueError('Unknown routing scope')
    output=study/'evaluation'/variant/scope/f'shard-{shard:03d}'
    marker=output/'selection.json'
    if marker.exists() and json.loads(marker.read_text())!=selected:
        raise ValueError('Selected model differs from resumed evaluation')
    atomic_json(marker,selected)
    args=SimpleNamespace(data=base/'input/validation'/f'shard-{shard:03d}.jsonl',
        checkpoint=Path(selected['checkpoint']),output=output,policies=['network'],
        small=portable_text('__CANARY_MODEL_ROOT__/Qwen3-0.6B'),large=portable_text('__CANARY_MODEL_ROOT__/Qwen3-8B'),
        max_new_tokens=2048,search_horizon=512,context_window=4096,task='gsm8k',
        token_temperature=0.,token_top_p=1.,token_top_k=-1,token_seed=42,
        device='cuda',dtype='bfloat16',cost_k=100.,cost_lambda=.5,inference_batch=16,
        grader_socket=grader_socket,resume=True,limit=None,full_generation_router=scope=='full',p_only_router=True)
    evaluate(args)


def summarize(rows):
    n=len(rows)
    result={'questions':n,'correct':sum(r['grade']['status']=='correct' for r in rows),
        'accuracy':sum(r['grade']['status']=='correct' for r in rows)/n,
        'mean_llm_first512':sum(r['reward_large_count'] for r in rows)/n,
        'mean_llm_full':sum(r['large_count'] for r in rows)/n,
        'mean_reward_first512':sum(r['reward'] for r in rows)/n,
        'mean_reward_full':sum((r['grade']['status']=='correct')-.5*r['large_count']/(r['large_count']+100) for r in rows)/n,
        'mean_output_tokens':sum(r['num_tokens'] for r in rows)/n,
        'mean_small_forward_tokens':sum(r['planning_forward_tokens']['small_tokens'] for r in rows)/n,
        'mean_large_forward_tokens':sum(r['planning_forward_tokens']['large_tokens'] for r in rows)/n,
        'mean_question_seconds_including_queue':sum(r['seconds'] for r in rows)/n,
        'truncated':sum(r['finish_reason']=='length' for r in rows)}
    if all('policy_only_compute' in r for r in rows):
        result['mean_policy_only_compute']={key:sum(r['policy_only_compute'][key] for r in rows)/n
                                          for key in rows[0]['policy_only_compute']}
    return result


def report(study):
    results={}
    for variant in ('parent','best'):
        selected,base=selection(study,variant);folder=study/'evaluation'/variant
        runs={}
        for scope in ('window','full'):
            for shard in (0,1):
                part=folder/scope/f'shard-{shard:03d}'
                if json.loads((part/'selection.json').read_text())!=selected:raise ValueError('Selected model mismatch')
                meta=json.loads((part/'metadata.json').read_text())
                expected_horizon=None if scope=='full' else 512
                if (meta.get('p_only_router') is not True or meta.get('agreement_check') is not False
                        or meta.get('evaluation_routing_horizon','missing')!=expected_horizon
                        or meta.get('training_search_horizon')!=512):
                    raise ValueError('Missing policy-only evaluation settings')
            runs[scope]=evaluation_rows(folder/scope,Path(selected['checkpoint']),base)
        old=evaluation_rows(Path(selected['window_evaluation']),Path(selected['checkpoint']),base)
        for row in runs['window']+runs['full']:
            expected=(row['grade']['status']=='correct')-.5*row['large_count']/(row['large_count']+100)
            if (row['reward_large_count']!=row['actions'][:512].count(0)
                    or row['large_count']!=row['actions'].count(0)
                    or abs(row['reward_full']-expected)>1e-10):raise ValueError('Full cost accounting differs')
            if row['policy_only_compute']['large_forward_calls']!=row['large_count']:
                raise ValueError('LLM forward was not exclusively triggered by policy choices')
        for row in runs['window']:
            if any(action!=1 for action in row['actions'][512:]):raise ValueError('Window tail was not pure SLM')
        a={r['id']:r['grade']['status']=='correct' for r in runs['window']};b={r['id']:r['grade']['status']=='correct' for r in runs['full']}
        def timings(directory):
            return {str(shard):json.loads((directory/f'shard-{shard:03d}'/'policy_timings.json').read_text())['network']
                    for shard in (0,1)}
        results[variant]={'selected':selected,'previous_agreement_gated_first512':summarize(old),
            'p_only_first512':summarize(runs['window']),'p_only_full':summarize(runs['full']),
            'window_generation_times_by_shard':timings(folder/'window'),
            'full_generation_times_by_shard':timings(folder/'full'),
            'paired_full_vs_window':{'improved':sum(b[k] and not a[k] for k in a),'regressed':sum(a[k] and not b[k] for k in a)}}
    result={'status':'complete','models':results,
        'scope':'Same 40 development questions; p-only routing for first512 and full generation, no retraining or MCTS',
        'decoding':'SLM features feed p at every routed token; p>=0.5 chooses SLM, else call LLM. No agreement check. Greedy, max_new_tokens=2048',
        'cost':'Report both first512 and full-output LLM selections; R uses lambda=0.5 and K=100 for each count'}
    result['compute_note']='SLM supplies router features. LLM forwards occur only when p chooses LLM, including a prompt/prefix prefill on first use and catch-up of skipped tokens on later uses. Forward-token counts include those costs. Prior agreement-gated baseline used both models at each routed prefix.'
    atomic_json(study/'report.json',result)
    atomic_json(study/'status.json',{'status':'complete','report':str(study/'report.json')})
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['evaluate','report']);p.add_argument('--study',type=Path,required=True)
    p.add_argument('--variant',choices=['parent','best']);p.add_argument('--scope',choices=['window','full']);p.add_argument('--shard',type=int,choices=[0,1]);p.add_argument('--grader-socket')
    a=p.parse_args()
    if a.stage=='evaluate':evaluate_full(a.study.resolve(),a.variant,a.scope,a.shard,a.grader_socket)
    else:report(a.study.resolve())

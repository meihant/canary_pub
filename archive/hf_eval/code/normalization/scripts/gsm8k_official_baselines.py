"""Run frozen baselines on the official GSM8K test and summarize matched coverage."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.gsm8k_full_route_eval import summarize
from scripts.run_comb_jellies_persistent import atomic_json

VARIANTS = [('slm',None), ('llm',None), ('random',42), ('random',43), ('random',44), ('entropy',None)]


def verify(study):
    plan = json.loads((study/'plan.json').read_text())
    for name, digest in plan['artifact_sha256'].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f'Frozen artifact changed: {name}')
    return plan


def variant_name(policy, seed):
    return f'random{seed}' if policy == 'random' else policy


def environment(plan, socket):
    from comb_jellies.hf_env import HFEnvironment, DecoderConfig
    from comb_jellies.grading_worker import RemoteOT114Grader
    from comb_jellies.batching import DecodeBatcher
    decoder = DecoderConfig(**plan['contract']['decoder'], device='cuda')
    grader = RemoteOT114Grader(socket)
    grader.preflight({'math'})
    env = HFEnvironment(decoder, grader)
    env.transition_cache_mb = 0
    env.broker = DecodeBatcher(env.small, env.large, max_batch=16)
    return env


def run(study, stage, index, socket):
    from comb_jellies.direct_baselines import calibrate, generate
    plan = verify(study)
    if stage == 'calibrate':
        policy = ('random','entropy')[index]
        output = study/'calibration'/f'{policy}.json'
        if output.exists():
            return
        env = environment(plan, socket)
        try:
            result = calibrate(env, list(read_jsonl(study/'input/development.jsonl')), policy,
                               target_mean=plan['target_mean_llm_choices'], batch=16)
            result['development_sha256'] = sha256(study/'input/development.jsonl')
            result['contract'] = plan['contract']
            atomic_json(output, result)
        finally:
            env.broker.close()
        return
    policy, seed = VARIANTS[index // 4]
    shard = index % 4
    data = study/'input'/f'shard-{shard:03d}.jsonl'
    rows = list(read_jsonl(data)); calibration = None
    if policy in ('random','entropy'):
        cal_file = study/'calibration'/f'{policy}.json'
        calibration = json.loads(cal_file.read_text())
        if (calibration['development_sha256'] != sha256(study/'input/development.jsonl')
                or calibration['contract'] != plan['contract'] or calibration['uses_gold'] is not False
                or calibration['policy'] != policy or calibration['questions'] != 40
                or calibration['target_mean_llm_choices'] != plan['target_mean_llm_choices']):
            raise ValueError('Calibration identity changed')
    folder = study/'evaluation'/variant_name(policy,seed)/f'shard-{shard:03d}'
    metadata = dict(version='direct_no_agreement_baselines_v1', data_sha256=sha256(data),
                    contract=plan['contract'], policy=policy, seed=seed, inference_batch=16,
                    agreement_check=False, uses_gold_for_actions=False,
                    routing_horizon=512 if policy in ('random','entropy') else None,
                    calibration=calibration)
    path = folder/'metadata.json'
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError('Cannot resume changed baseline settings')
    atomic_json(path, metadata)
    records = folder/'records.jsonl'
    completed = {r['id'] for r in read_jsonl(records)} if records.exists() else set()
    if completed - {r['id'] for r in rows}: raise ValueError('Unknown resumed questions')
    env = environment(plan, socket)
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(16) as pool:
            tasks = [pool.submit(generate, env, row, policy,
                                 parameter=calibration['parameter'] if calibration else None,
                                 seed=seed if seed is not None else 42) for row in rows if row['id'] not in completed]
            for task in as_completed(tasks):
                record = task.result()
                with records.open('a') as stream: stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                print(json.dumps({k:record[k] for k in ('id','policy','grade','num_tokens','large_count')}),flush=True)
        timing_file = folder/'policy_timings.json'
        old = json.loads(timing_file.read_text()) if timing_file.exists() else {'seconds':0.,'records':0}
        atomic_json(timing_file, dict(seconds=old['seconds']+time.monotonic()-started, records=len(rows)))
    finally:
        env.broker.close()
        atomic_json(folder/'batching.json', env.broker.metrics)


def report(study):
    plan = verify(study); results = {}; all_records = {}
    for policy, seed in VARIANTS:
        name = variant_name(policy,seed); rows = []
        for shard in range(4):
            folder = study/'evaluation'/name/f'shard-{shard:03d}'
            source = study/'input'/f'shard-{shard:03d}.jsonl'
            inputs = list(read_jsonl(source)); records = list(read_jsonl(folder/'records.jsonl'))
            meta = json.loads((folder/'metadata.json').read_text())
            if (meta['data_sha256'] != sha256(source) or meta['contract'] != plan['contract']
                    or meta['agreement_check'] is not False or meta['uses_gold_for_actions'] is not False
                    or meta['policy'] != policy or meta['seed'] != seed):
                raise ValueError('Baseline metadata mismatch')
            if len(records) != len(inputs) or {r['id'] for r in records} != {r['id'] for r in inputs}:
                raise ValueError('Incomplete/duplicate baseline coverage')
            for r in records:
                actions = r['actions']; cost = actions[:512].count(0)
                if (r['policy'] != policy or len(actions) != r['num_tokens'] or not 0 < len(actions) <= plan['contract']['decoder']['max_new_tokens']
                        or r['reward_large_count'] != cost or r['large_count'] != actions.count(0)
                        or r['grade']['policy'] != plan['contract']['grading']
                        or abs(r['reward']-((r['grade']['status']=='correct')-.5*cost/(cost+100)))>1e-10):
                    raise ValueError('Invalid baseline result')
                if policy in ('random','entropy'):
                    if any(a!=1 for a in actions[512:]) or r['policy_only_compute']['large_forward_calls']!=r['large_count']:
                        raise ValueError('Baseline violated prefix-only routing')
                    cal = json.loads((study/'calibration'/f'{policy}.json').read_text())
                    key = 'llm_probability' if policy == 'random' else 'entropy_threshold_nats'
                    if meta['calibration']!=cal or r[key]!=cal['parameter']:
                        raise ValueError('Baseline calibration changed')
                    if policy == 'random' and r['random_seed']!=seed: raise ValueError('Random seed mismatch')
                elif any(a != (1 if policy=='slm' else 0) for a in actions):
                    raise ValueError('Pure-model actions mixed')
            rows.extend(records)
        if len(rows)!=1319 or len({r['id'] for r in rows})!=1319: raise ValueError('Expected complete official test')
        results[name] = summarize(rows); all_records[name] = {r['id']:r for r in rows}
    router = json.loads((Path(plan['router_study'])/'report.json').read_text())
    if router['status']!='complete' or router['checkpoint_sha256']!=plan['checkpoint_sha256']:
        raise ValueError('Router report identity differs')
    results['best_p_first512'] = router['summary']
    results['random_three_seed_summary'] = {key:dict(mean=statistics.mean(results[f'random{s}'][key] for s in (42,43,44)),
        sample_std=statistics.stdev(results[f'random{s}'][key] for s in (42,43,44)))
        for key in ('accuracy','mean_reward_first512','mean_llm_first512','mean_output_tokens')}
    router_rows = {r['id']:r for f in (Path(plan['router_study'])/'evaluation').glob('shard-*/records.jsonl') for r in read_jsonl(f)}
    paired = {}
    for name, rows in all_records.items():
        if set(rows)!=set(router_rows): raise ValueError('Router and baselines used different questions')
        paired[name] = dict(router_only_correct=sum(router_rows[k]['grade']['status']=='correct' and r['grade']['status']!='correct' for k,r in rows.items()),
                            baseline_only_correct=sum(router_rows[k]['grade']['status']!='correct' and r['grade']['status']=='correct' for k,r in rows.items()),
                            mean_llm_cost_difference=results[name]['mean_llm_first512']-router['summary']['mean_llm_first512'])
    result = dict(status='complete', questions=1319, results=results, paired_with_router=paired,
                  calibration={p:json.loads((study/'calibration'/f'{p}.json').read_text()) for p in ('random','entropy')},
                  note='Parameters fixed using development-set costs. Test costs may differ; report measured residuals, no test answer tuning.')
    atomic_json(study/'report.json', result)
    atomic_json(study/'status.json', dict(status='complete',report=str(study/'report.json')))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['calibrate','evaluate','report','verify'])
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--grader-socket')
    a = parser.parse_args()
    if a.stage == 'report': report(a.study)
    elif a.stage == 'verify': verify(a.study); print('Frozen baseline artifacts verified')
    else: run(a.study,a.stage,a.index,a.grader_socket)

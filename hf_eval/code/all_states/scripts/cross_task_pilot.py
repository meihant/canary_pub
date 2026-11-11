"""Frozen cross-domain generation; calibration uses counts, never answer labels."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

from comb_jellies.data import read_jsonl, sha256
from scripts.gsm8k_official_baselines import verify
from scripts.full_entropy_pipeline import parallel
from scripts.run_comb_jellies_persistent import atomic_json


def prompt_ids(tokenizer, row):
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': row['problem']}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    return tokenizer.encode(text, add_special_tokens=False)


def environment(plan):
    from comb_jellies.hf_env import HFEnvironment, DecoderConfig
    from comb_jellies.batching import DecodeBatcher
    from comb_jellies.fixed_slots import execution_for, FIXED_EXECUTION, LEGACY_EXECUTION, packed_fixed_broker
    class CrossEnvironment(HFEnvironment):
        def prompt(self, row):
            return prompt_ids(self.tokenizer, row)
    env = CrossEnvironment(DecoderConfig(**plan['contract']['decoder'], device='cuda'), None)
    env.transition_cache_mb = 0
    env.inference_execution = execution_for(plan)
    if env.inference_execution['mode'] != LEGACY_EXECUTION:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        for model in (env.small, env.large): model.set_attn_implementation('flash_attention_2')
        env.broker = packed_fixed_broker(env.small, env.large, plan['inference_batch'],
            defer_small_for_large=env.inference_execution['mode']==FIXED_EXECUTION)
    else:
        env.broker = DecodeBatcher(env.small, env.large, max_batch=plan['inference_batch'])
    return env


def action_for(score, threshold):
    if not math.isfinite(score) or not math.isfinite(threshold):
        raise ValueError('Nonfinite routing score')
    return 0 if score >= threshold else 1


def generate(env, row, policy, seed=42, threshold=None, head=None, counts_only=False, prefix_record=None, random_probability=.15):
    import torch
    from comb_jellies.search_policy_cursor import SearchPolicyCursor
    from comb_jellies.routing_head_runtime import score as router_score
    if not 0 <= random_probability <= 1:
        raise ValueError('Random routing probability must lie in [0,1]')
    started = time.monotonic()
    boundary = getattr(getattr(env, 'broker', None), 'token_boundary', lambda: None)
    scores = list(prefix_record['scores']) if prefix_record else []
    resume_cost = None
    if prefix_record:
        if hasattr(getattr(env, 'broker', None), 'token_boundary'):
            raise ValueError('Fixed slots require full ordered replay, not an individual prefix resume')
        assert prefix_record['id'] == row['id'] and prefix_record['policy'] == policy
        assert prefix_record['seed'] == seed and prefix_record['threshold'] == threshold
    if policy in ('slm', 'llm'):
        kind = 'small' if policy == 'slm' else 'large'
        cursor = env.start(row, only=kind)
        if prefix_record:
            from comb_jellies.cross_task_resume import restore
            resume_cost = restore(cursor, prefix_record, policy)
        # HFCursor.finish_* also grades. Generation must not access the verifier.
        with torch.inference_mode():
            while not cursor.done:
                boundary()
                token = cursor._candidate(kind)
                cursor.tokens.append(token); cursor.actions.append(1 if policy == 'slm' else 0)
                cursor.large_count += int(policy == 'llm')
                if token == env.tokenizer.eos_token_id or cursor._at_limit():
                    cursor.done = True
                    cursor.finish_reason = 'stop' if token == env.tokenizer.eos_token_id else 'length'
                else:
                    out = env.forward(kind, torch.tensor([[token]], device=env.config.device), getattr(cursor, kind+'_cache'))
                    setattr(cursor, kind+'_cache', out.past_key_values)
                    setattr(cursor, kind+'_logits', out.logits[0, -1].clone())
                    setattr(cursor.planning, kind+'_tokens', getattr(cursor.planning, kind+'_tokens')+1)
        compute = None
    else:
        cursor = SearchPolicyCursor(env, row)
        rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{row["id"]}'.encode()).digest(), 'big'))
        if prefix_record:
            from comb_jellies.cross_task_resume import restore
            resume_cost = restore(cursor, prefix_record, policy)
            if policy == 'random':
                assert prefix_record['actions'] == [0 if rng.random() < random_probability else 1 for _ in prefix_record['actions']]
        while not cursor.done:
            boundary()
            with torch.inference_mode():
                if policy == 'random':
                    score = None
                    action = 0 if rng.random() < random_probability else 1
                elif policy == 'hard_entropy':
                    logp = cursor.small_logits.float().log_softmax(-1)
                    score = float(-(logp.exp() * logp).sum())
                    action = action_for(score, threshold)
                elif policy == 'r2r':
                    score = router_score(head, cursor)
                    action = action_for(score, threshold)
                else: raise ValueError(policy)
            if score is not None: scores.append(score)
            cursor.advance(action)
        compute = dict(cursor.compute)
    base = dict(id=row['id'], task=row['task'], policy=policy, seed=seed, threshold=threshold,
                num_tokens=len(cursor.tokens), llm_choices=cursor.large_count, uses_gold=False)
    if hasattr(env, 'inference_execution'): base['inference_execution'] = env.inference_execution
    if policy == 'random': base['random_probability'] = random_probability
    if counts_only: return base
    return dict(base, output=env.tokenizer.decode(cursor.tokens, skip_special_tokens=True),
                output_token_ids=list(cursor.tokens), actions=list(cursor.actions), scores=scores,
                finish_reason=cursor.finish_reason, seconds=time.monotonic()-started,
                planning_forward_tokens=asdict(cursor.planning), compute=compute,
                agreement_check=False, prompt_tokens=cursor.prompt_length,
                resume_kv_rebuild_forward_tokens=resume_cost)


def validate(record, contract):
    n = record['num_tokens']; actions = record['actions']
    assert n > 0
    output_cap = contract['decoder'].get('max_new_tokens')
    if output_cap is not None: assert n <= output_cap
    assert record['prompt_tokens'] + n <= contract['decoder']['context_window']
    assert len(actions) == len(record['output_token_ids']) == n
    assert set(actions) <= {0, 1} and actions.count(0) == record['llm_choices']
    assert record['agreement_check'] is False and record['uses_gold'] is False
    policy = record['policy']
    if policy in ('hard_entropy', 'r2r'):
        assert len(record['scores']) == n
        assert actions == [action_for(s, record['threshold']) for s in record['scores']]
    if policy == 'slm':
        assert record['llm_choices'] == 0 and record['planning_forward_tokens']['large_tokens'] == 0
    elif policy == 'llm':
        assert record['llm_choices'] == n and record['planning_forward_tokens']['small_tokens'] == 0
    else: assert record['compute']['large_forward_calls'] == record['llm_choices']


def metadata(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Resume metadata changed: {path}')
    atomic_json(path, value)


def next_threshold(history, policy, initial, target=.15):
    # Legacy API only. New calibration uses saved score quantiles, not bisection.
    history = list({h['threshold']: h for h in history}.values())
    if not history: return initial
    lower = [h['threshold'] for h in history if h['fraction'] > target]
    upper = [h['threshold'] for h in history if h['fraction'] < target]
    pairs = [(a, b) for a in lower for b in upper if a < b]
    if pairs:
        a, b = min(pairs, key=lambda p:p[1]-p[0])
        return (a+b)/2
    best = min(history, key=lambda h:abs(h['fraction']-target))
    if upper and not lower: best = min(history, key=lambda h:h['threshold'])
    if lower and not upper: best = max(history, key=lambda h:h['threshold'])
    step = (.05 if policy == 'r2r' else .25) * min(4, 2**(len(history)-1))
    if lower and upper: step /= len(history)+1
    value = best['threshold'] + (step if best['fraction'] > target else -step)
    # A boundary outside the mathematical score range permits exact zero/all choices.
    return max(-1e-6, min(1.000001, value)) if policy == 'r2r' else max(-1e-6, value)


def calibration(study, plan, index):
    if plan.get('calibration_method') == 'question_macro_ratio_quantile_v1':
        from scripts.macro_ratio_calibration import calibrate
        return calibrate(study, plan, index)
    if plan.get('calibration_method') == 'dev_cached_quantile_then_verify_v1':
        from scripts.dev_quantile_recalibration import calibrate
        return calibrate(study, plan, index)
    if plan.get('calibration_method') == 'gold_reference_quantile_v1':
        raise ValueError('Reference-only calibration must use gold_reference_calibration; generation is disabled')
    if plan.get('calibration_method') == 'fixed40_damped_on_policy_v1':
        from scripts.fixed40_calibration import calibrate
        return calibrate(study, plan, index)
    from scripts.quantile_calibration import calibrate
    return calibrate(study, plan, index)


def threshold_for(study, plan, task, policy):
    if policy not in ('hard_entropy', 'r2r'): return None, None
    path = study/f'calibration/{task}/{policy}/result.json'
    cal = json.loads(path.read_text())
    from comb_jellies.fixed_slots import execution_for
    if cal.get('inference_execution') != execution_for(plan):
        raise ValueError('Calibration execution changed; use a new study and recalibrate')
    assert cal['contract'] == plan.get('threshold_calibration_contract', plan['contract']) and cal['policy'] == policy and cal['task'] == task
    if plan.get('calibration_method') == 'gold_reference_quantile_v1':
        # Reference prefixes belong only to calibration. Test generation still
        # receives question fields only and validate() rejects gold use there.
        assert cal['method'] == plan['calibration_method']
        assert cal['uses_gold'] is True and cal['uses_test_gold'] is False
        assert cal['generated_calibration_trajectories'] == 0
        assert cal['reference_source'] == plan['reference_source']
    else:
        assert cal['uses_gold'] is False
    assert cal['input_sha256'] == sha256(study/f'input/{task}/calibration.jsonl')
    assert cal['checkpoint_sha256'] == plan['checkpoint_sha256'] and cal['target'] == plan['target']
    return cal['threshold'], sha256(path)


def evaluate(study, plan, stage, index):
    from comb_jellies.fixed_slots import execution_for, LEGACY_EXECUTION
    execution = execution_for(plan)
    task, policy, seed, shard = plan[stage+'_jobs'][index]
    threshold, cal_hash = threshold_for(study, plan, task, policy)
    data = study/f'input/{task}/test.jsonl'
    rows = list(read_jsonl(data))[shard::plan['shards']]
    folder = study/f'artifacts/evaluation/{task}/{policy}-{seed}/shard-{shard:02d}'
    meta = dict(contract=plan['contract'], input_sha256=sha256(data), task=task, policy=policy,
                seed=seed, shard=shard, threshold=threshold, calibration_sha256=cal_hash,
                checkpoint_sha256=plan['checkpoint_sha256'])
    meta['inference_execution'] = execution
    metadata(study/f'metadata/{task}/{policy}-{seed}/shard-{shard:02d}.json', meta)
    expected = {r['id'] for r in rows}
    done = {p.stem for p in folder.glob('*.json')}
    assert done <= expected
    pending = [{k:r[k] for k in ('id','task','problem')} for r in rows if r['id'] not in done]
    if pending and execution['mode'] != LEGACY_EXECUTION:
        # Skipping finished questions changes every later batch. Replay the
        # complete shard, compare existing outputs, retain their original files.
        pending = [{k:r[k] for k in ('id','task','problem')} for r in rows]
    if pending:
        env = environment(plan); head = None
        if policy == 'r2r':
            from comb_jellies.routing_head_runtime import load
            head, _ = load(study, plan, env)
        try:
            for result in parallel(env, pending, lambda r:generate(env, r, policy, seed, threshold, head,
                    random_probability=plan.get('random_probability', .15)), batch=plan['inference_batch']):
                result.update(shard=shard, contract=plan['contract'], calibration_sha256=cal_hash,
                              checkpoint_sha256=plan['checkpoint_sha256'])
                validate(result, plan['contract'])
                destination = folder/f'{result["id"]}.json'
                if destination.exists() and execution['mode'] != LEGACY_EXECUTION:
                    previous = json.loads(destination.read_text())
                    for key in ('output_token_ids','actions','scores','num_tokens','llm_choices','fixed_slot','inference_execution'):
                        if previous.get(key) != result.get(key):
                            raise ValueError(f'Fixed-slot replay mismatch for {result["id"]}: {key}')
                else:
                    atomic_json(destination, result)
                print(json.dumps(dict(event='completed', task=task, policy=policy, seed=seed, id=result['id'],
                                      tokens=result['num_tokens'], llm=result['llm_choices'], seconds=result['seconds'])), flush=True)
        finally:
            env.broker.close()
            atomic_json(study/f'telemetry/{task}/{policy}-{seed}-{shard:02d}.json', env.broker.metrics)
    saved = [json.loads(p.read_text()) for p in folder.glob('*.json')]
    assert len(saved) == len(expected) and {r['id'] for r in saved} == expected
    for r in saved:
        validate(r, plan['contract'])
        assert r['contract'] == plan['contract'] and r['calibration_sha256'] == cal_hash
        assert r.get('inference_execution') == execution


def smoke(study, plan):
    effective = copy.deepcopy(plan)
    effective['contract']['decoder']['max_new_tokens'] = 64
    env = environment(effective)
    from comb_jellies.routing_head_runtime import load
    head, _ = load(study, plan, env)
    try:
        for task in plan['tasks']:
            row = next(read_jsonl(study/f'input/{task}/calibration.jsonl'))
            for policy in ('slm', 'llm', 'random', 'hard_entropy', 'r2r'):
                r = generate(env, row, policy, threshold=plan['initial_thresholds'].get(policy), head=head)
                validate(r, effective['contract'])
                atomic_json(study/f'artifacts/smoke/{task}-{policy}.json', r)
        atomic_json(study/'smoke.json', dict(status='passed', tasks=plan['tasks'], policies=5, max_new_tokens=64))
    finally: env.broker.close()


def report(study, plan):
    import csv
    summaries = []; details = {}
    for task in plan['tasks']:
        assert json.loads((study/f'grading/{task}.json').read_text())['status'] == 'complete'
        expected = {r['id'] for r in read_jsonl(study/f'input/{task}/test.jsonl')}
        by_policy = {}
        for policy, seed in plan['variants']:
            records = [json.loads(p.read_text()) for p in (study/f'artifacts/evaluation/{task}/{policy}-{seed}').glob('shard-*/*.json')]
            assert len(records) == len(expected) and {r['id'] for r in records} == expected
            threshold, cal_hash = threshold_for(study, plan, task, policy)
            for r in records:
                from comb_jellies.fixed_slots import execution_for
                assert r.get('inference_execution') == execution_for(plan)
                validate(r, plan['contract'])
                assert r['threshold'] == threshold and r['calibration_sha256'] == cal_hash
                assert r['checkpoint_sha256'] == plan['checkpoint_sha256'] and r['contract'] == plan['contract']
                graded = json.loads((study/f'artifacts/grades/{task}/{policy}-{seed}/{r["id"]}.json').read_text())
                src = study/f'artifacts/evaluation/{task}/{policy}-{seed}/shard-{r["shard"]:02d}/{r["id"]}.json'
                assert graded['generation_sha256'] == sha256(src)
                r['grade'] = graded['grade']
            by_policy.setdefault(policy, []).extend(records)
        details[task] = {}
        for policy, records in by_policy.items():
            n = len(records); tokens = sum(r['num_tokens'] for r in records); llm = sum(r['llm_choices'] for r in records)
            item = dict(task=task, policy=policy, questions=len(expected), runs=n//len(expected),
                        accuracy=sum(r['grade']['status']=='correct' for r in records)/n,
                        mean_llm_choices=llm/n, actual_llm_fraction=llm/tokens,
                        mean_output_tokens=tokens/n, length_limit_fraction=sum(r['finish_reason']=='length' for r in records)/n)
            if plan.get('calibration_ratio_metric')=='macro':
                from scripts.macro_ratio_calibration import macro_fraction
                item.update(macro_llm_fraction=macro_fraction(records),micro_llm_fraction=llm/tokens)
            details[task][policy] = dict(item)
            if task == 'ifeval':
                g = [r['grade'] for r in records]
                details[task][policy].update(loose_prompt_accuracy=sum(x['loose_prompt'] for x in g)/n,
                    strict_instruction_accuracy=sum(sum(x['strict_instructions']) for x in g)/sum(len(x['strict_instructions']) for x in g),
                    loose_instruction_accuracy=sum(sum(x['loose_instructions']) for x in g)/sum(len(x['loose_instructions']) for x in g))
            summaries.append(item)
    calibration_details = {}
    for task in plan['tasks']:
        for policy,seed in plan['variants']:
            path=study/f'calibration/{task}/{policy}/result.json'
            if path.exists():calibration_details[f'{task}/{policy}']=json.loads(path.read_text())
    atomic_json(study/'report.json', dict(status='complete', results=details, target=plan.get('target',.15),
        calibration=calibration_details,
        note=plan.get('report_note', 'Held-out pilot subsets; independent calibration frozen before test. Random averages3 seeds; deterministic policies run once. IFEval main accuracy is prompt strict.')))
    with (study/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage', choices=['smoke','calibrate','baseline','route','report'])
    parser.add_argument('--study', type=Path, required=True);parser.add_argument('--index', type=int, default=0)
    args=parser.parse_args();plan=verify(args.study)
    if args.stage == 'smoke': smoke(args.study, plan)
    elif args.stage == 'calibrate': calibration(args.study, plan, args.index)
    elif args.stage == 'report': report(args.study, plan)
    else: evaluate(args.study, plan, args.stage, args.index)

"""Held-out direct routing: no MCTS and no gold-dependent action selection."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import hashlib
import random
from pathlib import Path
import time

from .core import LLM, SLM, RewardConfig, finish_small
from .data import read_jsonl, sha256, validate_row
from .decoding import sampling_kwargs
from .task_contract import grading_policy


def record_key(row):
    return (row['id'], row['policy'], row.get('random_seed'))


def calibrate_probability(measure, target, questions, trials=8, tolerance=.5):
    """Match aggregate LLM choices using costs only; never inspect answer grades.

    Routing changes future disagreement opportunities, so costs need not be
    monotone in p. Keep the closest observed trial and report residual mismatch.
    """
    if trials < 3 or questions < 1 or tolerance < 0:
        raise ValueError('Invalid random calibration settings')
    history = []
    low, high = 0., 1.
    for index in range(trials):
        probability = (0., 1., .5)[index] if index < 3 else (low + high) / 2
        cost = measure(probability)
        history.append({'probability': probability, 'llm_choices': cost})
        if abs(cost-target) <= tolerance*questions:
            break
        if index >= 2:
            if cost < target: low = probability
            else: high = probability
    best = min(history, key=lambda row: abs(row['llm_choices']-target))
    return {**best, 'target_llm_choices': target, 'questions': questions,
            'mean_cost_difference': (best['llm_choices']-target)/questions,
            'within_tolerance': abs(best['llm_choices']-target) <= tolerance*questions,
            'trials': history, 'uses_gold': False}


def evaluate(args, environment=None):
    from .contracts import decoder_contract
    from .grading import OT114Grader
    from .grading_worker import RemoteOT114Grader
    from .hf_env import DecoderConfig, HFEnvironment
    from .network import FEATURE_VERSION, load_checkpoint
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = output / 'records.jsonl'
    if records.exists() and not args.resume:
        raise FileExistsError(records)
    rows = list(read_jsonl(args.data))
    rows = rows[:args.limit] if args.limit is not None else rows
    for row in rows:
        validate_row(row)
    if not rows:
        raise ValueError('Empty held-out input')
    if len({r['id'] for r in rows}) != len(rows) or len(set(args.policies)) != len(args.policies):
        raise ValueError('Duplicate questions/policies')
    if 'random' in args.policies and ('network' not in args.policies or args.search_horizon is None):
        raise ValueError('Cost-matched random requires network and a finite routing horizon')
    seeds = getattr(args, 'random_seeds', [42,43,44,45,46])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Invalid random seeds')
    reward = RewardConfig(args.cost_k, args.cost_lambda)
    decoder = DecoderConfig(args.small, args.large, args.max_new_tokens, args.device, args.dtype,
                            **sampling_kwargs(args))
    contract = {'reward': asdict(reward), 'decoder': decoder_contract(decoder), 'feature_version': FEATURE_VERSION,
                'grading': grading_policy(decoder.task), 'actions': {'SLM': 1, 'LLM': 0}}
    horizon = getattr(args, 'search_horizon', None)
    full_route = getattr(args, 'full_generation_router', False)
    p_only = getattr(args, 'p_only_router', False)
    if p_only and args.policies != ['network']:
        raise ValueError('Policy-only routing requires only the network policy')
    if full_route and args.policies != ['network']:
        raise ValueError('Full-generation routing is a network-only evaluation ablation')
    routing_horizon = None if full_route else horizon
    if horizon is not None:
        from .contracts import contract_for
        contract = contract_for(decoder, horizon, reward)
    if not args.checkpoint:
        raise ValueError('Evaluation requires the trained checkpoint')
    model, metadata = load_checkpoint(args.checkpoint, args.device)
    allow_limit_override = getattr(args, 'allow_generation_limit_override', False)
    training_contract = metadata['contract']
    if training_contract != contract:
        import copy
        expected = copy.deepcopy(training_contract)
        if allow_limit_override:
            for key in ('max_new_tokens', 'context_window'):
                expected['decoder'][key] = contract['decoder'][key]
        if expected != contract:
            raise ValueError('Evaluation contract differs from the training checkpoint')
    run_metadata = {'data_sha256': sha256(args.data), 'checkpoint_sha256': sha256(args.checkpoint),
                    'contract': contract, 'policies': args.policies, 'uses_gold_for_actions': False,
                    'inference_batch': getattr(args, 'inference_batch', 1)}
    if allow_limit_override:
        run_metadata.update(generation_limit_override=True, training_contract=training_contract,
            policy_feature_max_new_tokens=training_contract['decoder']['max_new_tokens'])
    if full_route:
        run_metadata.update(evaluation_version='full_generation_router_v1',
            training_search_horizon=horizon, evaluation_routing_horizon=None,
            reward_cost_scope='reward retains training-window cost; reward_full charges all generated tokens',
            full_generation_router=True)
    if p_only:
        run_metadata.update(evaluation_version='p_only_lazy_llm_v1', p_only_router=True,
            agreement_check=False, evaluation_routing_horizon=routing_horizon,
            training_search_horizon=horizon,
            llm_execution='Only after policy selects LLM; catch up skipped prefix tokens to restore causal KV')
    extended = any(p in args.policies for p in ('slm','llm','random'))
    if extended:
        run_metadata.update(evaluation_version='five_baselines_v1',
            random_seeds=seeds if 'random' in args.policies else [],
            random_calibration_trials=getattr(args,'random_calibration_trials',8),
            random_cost_tolerance=getattr(args,'random_cost_tolerance',.5),
            pure_models='single-model forward for the full output, including after routing horizon',
            reward_cost_scope='first search_horizon tokens for every policy; full LLM choices also reported',
            random_matching='per-shard mean network LLM choices; prefix-only cost calibration; best observed p; report mismatch')
    metadata_path = output / 'metadata.json'
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != run_metadata:
        raise ValueError('Cannot resume an evaluation with changed data/checkpoint/settings')
    metadata_path.write_text(json.dumps(run_metadata, indent=2) + '\n')
    grader = RemoteOT114Grader(args.grader_socket) if args.grader_socket else OT114Grader()
    grader.preflight({r['domain'] for r in rows})
    if environment is not None and environment.config != decoder:
        raise ValueError('Reused evaluation environment has different decoder settings')
    env = environment if environment is not None else HFEnvironment(decoder, grader)
    env.policy_feature_max_new_tokens = (training_contract['decoder']['max_new_tokens']
                                         if allow_limit_override else decoder.max_new_tokens)
    # Direct routing never revisits a prefix: skip search-only cache storage.
    env.transition_cache_mb = 0
    completed = {record_key(r):r for r in read_jsonl(records)} if records.exists() else {}
    batch = getattr(args, 'inference_batch', 1)
    if batch > 1:
        from .batching import DecodeBatcher
        env.broker = DecodeBatcher(env.small, env.large, max_batch=batch)
    def generate(index, row, policy, seed=None, probability=None, prefix_only=False):
        started = time.monotonic()
        only = {'slm':'small', 'llm':'large'}.get(policy)
        if p_only:
            from .p_only import POnlyCursor
            cursor = POnlyCursor(env, row)
        else:
            cursor = env.start(row, only=only) if only else env.start(row)
        rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{row["id"]}'.encode()).digest(),'big'))
        disagreements = 0
        def progress(tokens, large_count):
            if tokens % 1024 == 0:
                print(json.dumps({'phase': 'eval_progress', 'index': index, 'policy': policy,
                                  'tokens': tokens}), flush=True)
        if only:
            (cursor.finish_small if only == 'small' else cursor.finish_large)(progress)
        while not cursor.done:
            if routing_horizon is not None and len(cursor.tokens) >= routing_horizon:
                if not prefix_only: finish_small(cursor, progress)
                break
            if p_only:
                p, _ = model.predict(cursor.policy_features())
                action = SLM if p >= .5 else LLM
            else:
                observation = cursor.observe()
                if observation.agrees:
                    action = SLM
                else:
                    disagreements += 1
                    if policy == 'agreement': action = LLM
                    elif policy == 'random': action = LLM if rng.random() < probability else SLM
                    else:
                        p, _ = model.predict(observation.features)
                        action = SLM if p >= .5 else LLM
            cursor.advance(action)
            progress(len(cursor.tokens), cursor.large_count)
        reward_count = cursor.actions[:horizon].count(LLM) if horizon is not None else cursor.large_count
        if prefix_only:
            return {'llm_choices':reward_count,'forward_tokens':asdict(cursor.planning)}
        grade = cursor.grade()
        result = {'id': row['id'], 'domain': row['domain'], 'policy': policy, 'grade': grade,
                'large_count': cursor.large_count, 'num_tokens': len(cursor.tokens),
                'reward_large_count': reward_count,
                'reward': reward(grade['status'] == 'correct', reward_count),
                'finish_reason': cursor.finish_reason, 'seconds': time.monotonic() - started,
                'output': env.tokenizer.decode(cursor.tokens, skip_special_tokens=True),
                'output_token_ids': cursor.tokens, 'planning_forward_tokens': asdict(cursor.planning),
                'disagreements': disagreements, 'actions': cursor.actions}
        if full_route or p_only:
            result.update(reward_full=reward(grade['status'] == 'correct', cursor.large_count),
                          llm_choices_after_training_window=cursor.large_count-reward_count)
        if p_only:
            result.update(disagreements=None, policy_decisions=len(cursor.actions) if routing_horizon is None else min(len(cursor.actions),routing_horizon),
                          policy_only_compute=cursor.compute)
        if policy == 'random':result.update(random_seed=seed, llm_probability=probability)
        return result
    def save(record):
        with records.open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        completed[record_key(record)] = record
        print(json.dumps({k:record[k] for k in ('id','policy','grade','large_count','num_tokens')}),flush=True)
    timings_path = output/'policy_timings.json'
    timings = json.loads(timings_path.read_text()) if timings_path.exists() else {}
    def save_json(path, value):
        temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
    try:
        with ThreadPoolExecutor(max_workers=batch) as pool:
            order = ['network'] + [p for p in args.policies if p != 'network'] if 'network' in args.policies else args.policies
            for policy in order:
                for seed in (seeds if policy == 'random' else [None]):
                    key = policy if seed is None else f'random/{seed}'
                    pending=[(i,r) for i,r in enumerate(rows) if (r['id'],policy,seed) not in completed]
                    if not pending:continue
                    probability = None
                    if policy == 'random':
                        calibration_path = output/f'random_calibration_{seed}.json'
                        target=sum(completed[(r['id'],'network',None)]['reward_large_count'] for r in rows)
                        if calibration_path.exists():calibration=json.loads(calibration_path.read_text())
                        else:
                            start=time.monotonic()
                            calibration_forwards={'small_tokens':0,'large_tokens':0}
                            def measure(p):
                                futures=[pool.submit(generate,i,r,'random',seed,p,True) for i,r in enumerate(rows)]
                                costs=[f.result() for f in as_completed(futures)]
                                value=sum(c['llm_choices'] for c in costs)
                                for kind in calibration_forwards:
                                    calibration_forwards[kind]+=sum(c['forward_tokens'][kind] for c in costs)
                                print(json.dumps({'phase':'random_cost_calibration','seed':seed,'p':p,'cost':value,'target':target}),flush=True)
                                return value
                            calibration=calibrate_probability(measure,target,len(rows),
                                getattr(args,'random_calibration_trials',8),getattr(args,'random_cost_tolerance',.5))
                            calibration.update(seed=seed,seconds=time.monotonic()-start,
                                               forward_tokens=calibration_forwards)
                            save_json(calibration_path,calibration)
                        if calibration['target_llm_choices'] != target:raise ValueError('Calibration target changed')
                        probability=calibration['probability']
                    start=time.monotonic()
                    tasks=[pool.submit(generate,i,r,policy,seed,probability) for i,r in pending]
                    for task in as_completed(tasks):save(task.result())
                    old=timings.get(key,{'seconds':0.,'records':0})
                    timings[key]={'seconds':old['seconds']+time.monotonic()-start,'records':old['records']+len(pending)}
                    save_json(timings_path,timings)
    finally:
        if batch > 1:
            env.broker.close()
            (output / 'batching.json').write_text(json.dumps(env.broker.metrics, indent=2)+'\n')
    return {'output': str(records), 'questions': len(rows), 'policies': args.policies,
            'uses_gold_for_actions': False}

"""Greedy pure-model, random, and SLM-entropy routing without agreement checks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import math
import random
import time

from .core import LLM, SLM, RewardConfig


def generate(env, row, policy, *, parameter=None, seed=42, horizon=512, prefix_only=False):
    from .p_only import POnlyCursor
    started = time.monotonic()
    if policy not in ('slm', 'llm', 'random', 'entropy'):
        raise ValueError('Unknown direct baseline')
    if policy == 'random' and (parameter is None or not 0 <= parameter <= 1):
        raise ValueError('Invalid LLM probability')
    if policy == 'entropy' and (parameter is None or not math.isfinite(parameter)):
        raise ValueError('Invalid entropy threshold')
    if policy in ('slm', 'llm'):
        cursor = env.start(row, only='small' if policy == 'slm' else 'large')
        (cursor.finish_small if policy == 'slm' else cursor.finish_large)()
    else:
        cursor = POnlyCursor(env, row)
        rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{row["id"]}'.encode()).digest(), 'big'))
        while not cursor.done and len(cursor.tokens) < horizon:
            if policy == 'random':
                action = LLM if rng.random() < parameter else SLM
            else:
                # Shannon entropy of the frozen SLM next-token distribution, in nats.
                import torch
                with torch.inference_mode():
                    probs = cursor.small_logits.float().softmax(-1)
                    entropy = float(-(probs * probs.clamp_min(1e-30).log()).sum())
                action = LLM if entropy >= parameter else SLM
            cursor.advance(action)
        if prefix_only:
            return {'llm_choices': cursor.large_count, 'routing_tokens': len(cursor.actions),
                    'forward_tokens': asdict(cursor.planning)}
        if not cursor.done:
            cursor.finish_small()
    grade = cursor.grade()
    cost = cursor.actions[:horizon].count(LLM)
    reward = RewardConfig(100., .5)
    result = dict(id=row['id'], domain=row['domain'], policy=policy, grade=grade,
                  large_count=cursor.large_count, num_tokens=len(cursor.tokens),
                  reward_large_count=cost, reward=reward(grade['status']=='correct', cost),
                  reward_full=reward(grade['status']=='correct', cursor.large_count),
                  finish_reason=cursor.finish_reason, seconds=time.monotonic()-started,
                  output=env.tokenizer.decode(cursor.tokens, skip_special_tokens=True),
                  output_token_ids=cursor.tokens, planning_forward_tokens=asdict(cursor.planning),
                  disagreements=None, actions=cursor.actions)
    if policy in ('random', 'entropy'):
        result['policy_only_compute'] = cursor.compute
        result['policy_decisions'] = min(horizon, len(cursor.tokens))
    if policy == 'random':
        result.update(random_seed=seed, llm_probability=parameter)
    if policy == 'entropy':
        result['entropy_threshold_nats'] = parameter
    return result


def calibrate(env, rows, policy, *, target_mean, trials=10, tolerance=1., batch=16):
    """Choose a fixed development-set parameter using LLM counts only, never grades."""
    if policy not in ('random', 'entropy'):
        raise ValueError('Only random/entropy require calibration')
    target = target_mean * len(rows)
    low, high = 0., 1. if policy == 'random' else math.log(env.small.config.vocab_size)+1.
    history = []
    with ThreadPoolExecutor(batch) as pool:
        for i in range(trials):
            parameter = (low if i == 0 else high) if i < 2 else (low+high)/2
            futures = [pool.submit(generate, env, r, policy, parameter=parameter,
                                   seed=42, prefix_only=True) for r in rows]
            values = [f.result() for f in as_completed(futures)]
            cost = sum(v['llm_choices'] for v in values)
            history.append(dict(parameter=parameter, llm_choices=cost, mean_llm_choices=cost/len(rows)))
            print({'phase':'calibration', 'policy':policy, **history[-1]}, flush=True)
            if abs(cost-target) <= tolerance*len(rows):
                break
            if i >= 2:
                if (cost < target) == (policy == 'random'):
                    low = parameter
                else:
                    high = parameter
    best = min(history, key=lambda v:abs(v['llm_choices']-target))
    return dict(policy=policy, parameter=best['parameter'], target_mean_llm_choices=target_mean,
                measured_mean_llm_choices=best['mean_llm_choices'], questions=len(rows),
                within_tolerance=abs(best['llm_choices']-target)<=tolerance*len(rows),
                tolerance=tolerance, history=history, uses_gold=False,
                seed=42, calibration_scope='original 40 development questions; prefix only')

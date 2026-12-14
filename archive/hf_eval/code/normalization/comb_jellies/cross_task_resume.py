"""Rebuild KV from a frozen generated prefix without resampling its actions."""
import copy
import torch
from .decoding import extend_prefix


@torch.inference_mode()
def restore(cursor, record, policy, chunk_size=512):
    c = cursor if policy in ('slm', 'llm') else cursor.cursor
    env = c.env
    tokens = list(record['output_token_ids']); actions = list(record['actions'])
    assert record['finish_reason'] == 'length'
    assert len(tokens) == len(actions) == record['num_tokens']
    assert len(tokens) < c.generation_limit
    assert env.tokenizer.eos_token_id not in tokens
    assert record['prompt_tokens'] == c.prompt_length
    cost = {'small_tokens': 0, 'large_tokens': 0}

    def replay(kind, ids, cache):
        out = None
        for start in range(0, len(ids), chunk_size):
            part = ids[start:start+chunk_size]
            out = env.forward(kind, torch.tensor([part], device=env.config.device), cache)
            cache = out.past_key_values
            cost[kind+'_tokens'] += len(part)
        assert out is not None
        return out

    if policy in ('slm', 'llm'):
        kind = 'small' if policy == 'slm' else 'large'
        cost[kind+'_tokens'] += c.prompt_length
        out = replay(kind, tokens, getattr(c, kind+'_cache'))
        setattr(c, kind+'_cache', out.past_key_values)
        setattr(c, kind+'_logits', out.logits[0, -1].clone())
        if kind == 'small': c.hidden = out.hidden_states[-1][0, -1].clone()
    else:
        cost['small_tokens'] += c.prompt_length
        out = replay('small', tokens, c.small_cache)
        c.small_cache = out.past_key_values
        c.small_logits = out.logits[0, -1].clone()
        c.hidden = out.hidden_states[-1][0, -1].clone()
        llm_positions = [i for i, a in enumerate(actions) if a == 0]
        if llm_positions:
            # Original lazy LLM cache ended immediately before its last chosen token.
            ids = cursor.prompt + tokens[:llm_positions[-1]]
            out = replay('large', ids, None)
            cursor.large_cache = out.past_key_values
            cursor.large_logits = out.logits[0, -1].clone()
            cursor.large_prefix_length = len(ids)
        cursor.compute = copy.deepcopy(record['compute'])
        # The old length-limited run skipped processing its final SLM observation.
        cursor.compute['small_forward_calls'] += 1

    c.tokens = tokens; c.actions = actions; c.large_count = actions.count(0)
    c.done = False; c.finish_reason = None; c._grade = None; c._observation = None
    for token in tokens: c.prefix_digest = extend_prefix(c.prefix_digest, token)
    # Preserve logical trajectory accounting; physical KV rebuild work is separate.
    for key, value in record['planning_forward_tokens'].items(): setattr(c.planning, key, value)
    field = 'large_tokens' if policy == 'llm' else 'small_tokens'
    setattr(c.planning, field, getattr(c.planning, field)+1)
    return cost

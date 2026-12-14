"""Reproducible assistant-position sampling and sparse causal R2R features."""
import hashlib
import random


def priority(key, seed=42, namespace='sample'):
    return hashlib.sha256(f'{namespace}:{seed}:{key}'.encode()).hexdigest()


def quota(count):
    # Nearest integer to ten percent, with deterministic half-up rounding.
    return (int(count) + 5) // 10


def sample_positions(eligible, key, count=512, seed=42):
    if len(eligible) != len(set(eligible)):
        raise ValueError('Duplicate eligible positions')
    rng = random.Random(int(priority(key, seed, 'positions'), 16))
    return sorted(rng.sample(eligible, min(count, len(eligible))))


def encode_conversation(tokenizer, messages, context_window=32768):
    """Qwen ChatML, preserving ALL supplied reasoning, including earlier turns.

    Headers, user/system text and separator newlines are context only. Assistant
    content and im_end are eligible. A selected index t is predicted by ids[:t].
    No generated text or artificial thinking block is inserted.
    """
    if not messages or not any(m['role'] == 'user' for m in messages):
        raise ValueError('no_user')
    ids, eligible, spans = [], [], []
    end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if end_id != tokenizer.eos_token_id:
        raise ValueError('Unexpected Qwen EOS')
    for turn, m in enumerate(messages):
        role, content = m.get('role'), m.get('content')
        if role not in ('system', 'user', 'assistant') or not isinstance(content, str):
            raise ValueError('unsupported_message')
        ids.extend(tokenizer.encode(f'<|im_start|>{role}\n', add_special_tokens=False))
        start = len(ids)
        ids.extend(tokenizer.encode(content, add_special_tokens=False))
        ids.append(end_id)
        if role == 'assistant':
            stop = min(len(ids), context_window)
            eligible.extend(range(start, stop))
            spans.append(dict(turn=turn, start=start, stop=stop))
        ids.extend(tokenizer.encode('\n', add_special_tokens=False))
    original_length = len(ids)
    eligible = [t for t in eligible if 0 < t < context_window]
    return ids[:context_window], eligible, dict(original_tokens=original_length,
        truncated=original_length > context_window, assistant_spans=spans)


def selected_features(model, input_ids, positions, device='cuda', chunk_size=256,
                      top_k=100, with_features=True):
    """Forward every required prefix, but run the vocabulary head only at samples.

    Qwen3Model.last_hidden_state is the same final normalized representation
    exposed by Qwen3ForCausalLM.hidden_states[-1]. No future gold token is used.
    """
    import torch
    if not positions or positions != sorted(set(positions)):
        raise ValueError('Expected nonempty sorted unique positions')
    if positions[0] < 1 or positions[-1] >= len(input_ids):
        raise ValueError('Invalid prediction position')
    if chunk_size < 1:
        raise ValueError('Invalid chunk size')
    cache = None
    features, candidates = [], []
    cursor = 0
    with torch.inference_mode():
        for start in range(0, positions[-1], chunk_size):
            stop = min(start + chunk_size, positions[-1])
            out = model.model(torch.tensor([input_ids[start:stop]], device=device),
                              past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            local = []
            while cursor < len(positions) and positions[cursor] - 1 < stop:
                local.append(positions[cursor] - 1 - start)
                cursor += 1
            if local:
                h = out.last_hidden_state[0, local]
                logits = model.get_output_embeddings()(h)
                token = logits.argmax(-1)
                candidates.append(token.cpu())
                if with_features:
                    z = torch.cat([h, logits.topk(top_k, dim=-1, sorted=True).values,
                                   model.get_input_embeddings()(token)], dim=-1)
                    features.append(z.to(device='cpu', dtype=torch.float16))
                del logits, h, token
            del out
    assert cursor == len(positions)
    return (torch.cat(features) if with_features else None), torch.cat(candidates)

"""Qwen conversation encoding and deterministic validation sampling."""

import hashlib
import random


def priority(key, seed=42, namespace="sample"):
    return hashlib.sha256(f"{namespace}:{seed}:{key}".encode()).hexdigest()


def sample_positions(eligible, key, count=512, seed=42):
    if len(eligible) != len(set(eligible)):
        raise ValueError("Duplicate eligible positions")
    rng = random.Random(int(priority(key, seed, "positions"), 16))
    return sorted(rng.sample(eligible, min(count, len(eligible))))


def encode_conversation(tokenizer, messages, context_window=32768):
    """Qwen ChatML, preserving ALL supplied reasoning, including earlier turns.

    Headers, user/system text and separator newlines are context only. Assistant
    content and im_end are eligible. A selected index t is predicted by ids[:t].
    No generated text or artificial thinking block is inserted.
    """
    if not messages or not any(m["role"] == "user" for m in messages):
        raise ValueError("no_user")
    ids, eligible, spans = [], [], []
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id != tokenizer.eos_token_id:
        raise ValueError("Unexpected Qwen EOS")
    for turn, m in enumerate(messages):
        role, content = m.get("role"), m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("unsupported_message")
        ids.extend(tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False))
        start = len(ids)
        ids.extend(tokenizer.encode(content, add_special_tokens=False))
        ids.append(end_id)
        if role == "assistant":
            stop = min(len(ids), context_window)
            eligible.extend(range(start, stop))
            spans.append(dict(turn=turn, start=start, stop=stop))
        ids.extend(tokenizer.encode("\n", add_special_tokens=False))
    original_length = len(ids)
    eligible = [t for t in eligible if 0 < t < context_window]
    return (
        ids[:context_window],
        eligible,
        dict(
            original_tokens=original_length,
            truncated=original_length > context_window,
            assistant_spans=spans,
        ),
    )

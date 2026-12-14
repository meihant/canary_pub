"""Token sampling settings, separate from the MCTS action temperature."""
import hashlib
import math


def add_sampling_args(parser):
    parser.add_argument('--task', choices=['ot114', 'gsm8k'], default='ot114',
                        help='Prompt and final-answer grading contract')
    parser.add_argument('--token-temperature', type=float, default=.6,
                        help='LM token temperature; 0 restores greedy proposals and tails')
    parser.add_argument('--token-top-p', type=float, default=.95)
    parser.add_argument('--token-top-k', type=int, default=20)
    parser.add_argument('--token-seed', type=int, default=42)
    parser.add_argument('--repetition-penalty', type=float, default=1.0,
                        help='Penalty on tokens already generated in this answer; 1 disables it')
    parser.add_argument('--context-window', type=int, default=None,
                        help='Total prompt + generated token limit (e.g. 8192)')


def sampling_kwargs(args):
    # Older callers without these arguments retain the greedy contract.
    result = {name: getattr(args, name, default) for name, default in (
        ('token_temperature', 0.), ('token_top_p', .95), ('token_top_k', 20),
        ('token_seed', 42), ('context_window', None))}
    if getattr(args, 'repetition_penalty', 1.0) != 1.0:
        result['repetition_penalty'] = args.repetition_penalty
    if getattr(args, 'task', 'ot114') != 'ot114':
        result['task'] = args.task
    return result


def validate_sampling(temperature, top_p, top_k):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('Token temperature must be finite and nonnegative')
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError('Token top_p must be in (0, 1]')
    if top_k != -1 and top_k < 1:
        raise ValueError('Token top_k must be positive or -1')


def extend_prefix(digest, token):
    return hashlib.sha256(digest + int(token).to_bytes(8, 'little', signed=True)).digest()


def penalize_repetition(logits, generated_tokens, penalty=1.0):
    """HF sign-aware penalty, once per distinct generated token; never mutate logits.

    The history is the shared answer, regardless of which model wrote each token.
    Prompt tokens are deliberately excluded. Router features keep the raw logits.
    """
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError('Repetition penalty must be finite and positive')
    if penalty == 1.0 or not generated_tokens:
        return logits
    import torch
    ids = torch.tensor(sorted(set(generated_tokens)), device=logits.device, dtype=torch.long)
    values = logits.index_select(0, ids)
    values = torch.where(values < 0, values * penalty, values / penalty)
    return logits.clone().index_copy_(0, ids, values)


def sample_token(logits, config, prefix_digest, kind, generated_tokens=()):
    """A categorical draw keyed by seed, prefix and model, independent of scheduling.

    The persistent candidate table freezes first draws even if later forwards
    differ numerically. Hash-derived uniforms avoid a shared global RNG across
    questions/workers and make replay independent of traversal order.
    """
    logits = penalize_repetition(logits, generated_tokens, getattr(config, 'repetition_penalty', 1.0))
    if config.token_temperature == 0:
        return int(logits.argmax())
    import torch
    values = logits.float() / config.token_temperature
    k = values.numel() if config.token_top_k == -1 else min(config.token_top_k, values.numel())
    values, indices = torch.topk(values, k, sorted=True)
    probs = values.softmax(-1)
    if config.token_top_p < 1:
        # Keep the first token crossing the nucleus threshold, and at least one.
        remove = (probs.cumsum(-1) - probs) >= config.token_top_p
        remove[0] = False
        probs = probs.masked_fill(remove, 0.)
        probs = probs / probs.sum()
    key = str(config.token_seed).encode() + b'/' + kind.encode() + b'/' + prefix_digest
    bits = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
    uniform = (bits >> 11) / 2**53
    cdf = probs.double().cumsum(-1)
    cdf = cdf / cdf[-1]
    index = torch.searchsorted(cdf, cdf.new_tensor(uniform), right=True)
    return int(indices[index.clamp_max(k - 1)])

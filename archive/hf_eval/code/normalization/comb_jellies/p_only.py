"""Policy-only inference: SLM features first, LLM forward only after choosing it."""
import torch

from .core import SLM, LLM
from .decoding import extend_prefix, sample_token


class POnlyCursor:
    def __init__(self, env, row):
        if env.config.token_temperature != 0:
            raise ValueError('Policy-only inference currently requires greedy decoding')
        self.cursor = env.start(row, only='small')
        self.prompt = env.prompt(row)
        self.large_cache = None
        self.large_prefix_length = 0
        self.large_logits = None
        self.compute = {'small_forward_calls':1,'large_forward_calls':0,
            'large_prefill_calls':0,'large_prefill_tokens':0,
            'large_catchup_calls':0,'large_catchup_tokens':0,'large_decode_calls':0}

    def __getattr__(self, name):
        return getattr(self.cursor, name)

    def observe(self):
        raise RuntimeError('Policy-only routing must not compare candidate tokens')

    def policy_features(self):
        return self.cursor.policy_features()

    @torch.inference_mode()
    def _large_candidate(self):
        c = self.cursor
        length = len(self.prompt) + len(c.tokens)
        if self.large_cache is None:
            pending = self.prompt + c.tokens
        else:
            pending = c.tokens[self.large_prefix_length-len(self.prompt):]
        if pending:
            out = c.env.forward('large', torch.tensor([pending], device=c.env.config.device), self.large_cache)
            self.compute['large_forward_calls'] += 1
            if self.large_cache is None:
                self.compute['large_prefill_calls'] += 1
                self.compute['large_prefill_tokens'] += len(pending)
            elif len(pending) > 1:
                self.compute['large_catchup_calls'] += 1
                self.compute['large_catchup_tokens'] += len(pending)
            else:
                self.compute['large_decode_calls'] += 1
            self.large_cache = out.past_key_values
            self.large_logits = out.logits[0, -1].clone()
            self.large_prefix_length = length
            c.planning.large_tokens += len(pending)
        if self.large_prefix_length != length:
            raise ValueError('LLM KV prefix is not synchronized with actual history')
        return sample_token(self.large_logits, c.env.config, c.prefix_digest, 'large',
                            generated_tokens=c.tokens)

    @torch.inference_mode()
    def advance(self, action):
        c = self.cursor
        if c.done or action not in (SLM, LLM):
            raise ValueError('Invalid action or terminal cursor')
        # No LLM proposal is computed before the action is known.
        token = c._candidate('small') if action == SLM else self._large_candidate()
        c.tokens.append(token); c.actions.append(action); c.large_count += int(action == LLM)
        c.prefix_digest = extend_prefix(c.prefix_digest, token)
        c._observation = None
        if token == c.env.tokenizer.eos_token_id or c._at_limit():
            c.done = True; c.finish_reason = 'stop' if token == c.env.tokenizer.eos_token_id else 'length'
            return
        # The small hidden state is the router observation even after an LLM action.
        out = c.env.forward('small', torch.tensor([[token]], device=c.env.config.device), c.small_cache)
        c.small_cache = out.past_key_values
        c.small_logits = out.logits[0, -1].clone()
        c.hidden = out.hidden_states[-1][0, -1].clone()
        c.planning.small_tokens += 1; self.compute['small_forward_calls'] += 1

    def finish_small(self, progress=None):
        c = self.cursor; before = c.planning.small_tokens
        self.large_cache = None; self.large_logits = None
        c.finish_small(progress)
        self.compute['small_forward_calls'] += c.planning.small_tokens-before

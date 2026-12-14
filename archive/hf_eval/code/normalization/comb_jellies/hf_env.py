"""Frozen Qwen proposals with independent, cloneable decoder KV caches.

Both models establish exact agreement at each new prefix; cached transitions
reuse their outputs. Selected LLM actions and actual forward tokens are counted
separately.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

from .core import LLM, SLM, Observation
from .attention import configure_sdpa
from .decoding import extend_prefix, sample_token, validate_sampling


@dataclass(frozen=True)
class DecoderConfig:
    small: str
    large: str
    max_new_tokens: int | None = 32768
    device: str = "cuda"
    dtype: str = "bfloat16"
    local_files_only: bool = True
    token_temperature: float = 0.
    token_top_p: float = .95
    token_top_k: int = 20
    token_seed: int = 42
    context_window: int | None = None
    task: str = 'ot114'
    repetition_penalty: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError('Repetition penalty must be finite and positive')
        if self.task not in ('ot114', 'gsm8k'):
            raise ValueError('Unknown routing task')
        validate_sampling(self.token_temperature, self.token_top_p, self.token_top_k)
        if self.context_window is not None and self.context_window < 1:
            raise ValueError('Context window must be positive')
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive or None')
        if self.max_new_tokens is None and self.context_window is None:
            raise ValueError('An explicit context window is required without an output cap')

    def generation_budget(self, prompt_length):
        remaining = None if self.context_window is None else self.context_window-prompt_length
        limit = self.max_new_tokens
        if remaining is not None: limit = remaining if limit is None else min(limit, remaining)
        if limit is None or limit < 1:
            raise ValueError('Prompt consumes the entire context window')
        return limit


@dataclass
class ForwardCost:
    small_tokens: int = 0
    large_tokens: int = 0
    reused_transitions: int = 0


def shareable_cache(cache):
    # Only this exact implementation replaces K/V with torch.cat on update.
    # Static, sliding, offloaded and custom caches retain the safe deep copy.
    return (type(cache) is DynamicCache and not cache.offloading
            and all(type(layer) is DynamicLayer for layer in cache.layers))


def fork_cache(cache):
    if not shareable_cache(cache):
        return copy.deepcopy(cache)
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    return result


@dataclass
class Transition:
    state_id: int
    small_delta: tuple
    large_delta: tuple
    small_logits: torch.Tensor
    large_logits: torch.Tensor
    hidden: torch.Tensor

    @property
    def nbytes(self):
        tensors = [self.small_logits, self.large_logits, self.hidden]
        tensors += [x for layers in (self.small_delta, self.large_delta) for pair in layers for x in pair]
        return sum(x.numel() * x.element_size() for x in tensors)


class TransitionCache:
    """Per-question bounded LRU keyed by exact prefix identity and next token.

    Values store only one token of K/V, never an entire prefix. IDs are never
    recycled, so eviction cannot cause a different prefix to reuse an entry.
    History features and grades are intentionally not memoized here.
    """
    def __init__(self, budget):
        self.budget, self.bytes, self.serial = budget, 0, 0
        self.entries = OrderedDict()

    def get(self, key):
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key, value):
        size = value.nbytes
        if size > self.budget:
            return
        while self.entries and self.bytes + size > self.budget:
            _, old = self.entries.popitem(last=False)
            self.bytes -= old.nbytes
        self.entries[key] = value
        self.bytes += size

    def next_id(self):
        self.serial += 1
        return self.serial


def token_delta(cache):
    # clone is essential: a slice would retain the entire prefix allocation.
    return tuple((layer.keys[..., -1:, :].clone(), layer.values[..., -1:, :].clone())
                 for layer in cache.layers)


def append_deltas(cache, pending, name):
    for index, layer in enumerate(cache.layers):
        pairs = [getattr(transition, name)[index] for transition in pending]
        layer.keys = torch.cat([layer.keys] + [pair[0] for pair in pairs], dim=-2)
        layer.values = torch.cat([layer.values] + [pair[1] for pair in pairs], dim=-2)


class HFEnvironment:
    def __init__(self, config: DecoderConfig, grader):
        self.attention_backends = configure_sdpa()
        self.config, self.grader = config, grader
        self.tokenizer = AutoTokenizer.from_pretrained(config.small, local_files_only=config.local_files_only)
        other = AutoTokenizer.from_pretrained(config.large, local_files_only=config.local_files_only)
        if self.tokenizer.get_vocab() != other.get_vocab() or self.tokenizer.eos_token_id != other.eos_token_id:
            raise ValueError("Routing requires identical token ID mappings and EOS")
        dtype = getattr(torch, config.dtype)
        kw = dict(torch_dtype=dtype, local_files_only=config.local_files_only,
                  attn_implementation="sdpa")
        self.small = AutoModelForCausalLM.from_pretrained(config.small, **kw).to(config.device).eval()
        self.large = AutoModelForCausalLM.from_pretrained(config.large, **kw).to(config.device).eval()
        self.small.requires_grad_(False)
        self.large.requires_grad_(False)
        # Last small hidden state + 4 logit features + 4 history features.
        self.feature_dim = self.small.config.hidden_size + 8

    def forward(self, kind, ids, cache=None):
        broker = getattr(self, 'broker', None)
        if broker is not None:
            return broker.forward(kind, ids, cache)
        model = self.small if kind == 'small' else self.large
        return model(ids, past_key_values=cache, use_cache=True,
                     output_hidden_states=kind == 'small', logits_to_keep=1)

    def prompt(self, row):
        from .task_contract import prompt_suffix
        suffix = prompt_suffix(self.config.task, row)
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": row["problem"] + suffix}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def start(self, row, only=None):
        if only not in (None, 'small', 'large'):
            raise ValueError('Invalid single-model baseline')
        prompt = self.prompt(row)
        max_new_tokens = self.config.generation_budget(len(prompt))
        for model in (self.small, self.large):
            maximum = getattr(model.config, "max_position_embeddings", None)
            if maximum and len(prompt) + max_new_tokens > maximum:
                raise ValueError("Prompt + generation budget exceeds model context window")
        ids = torch.tensor([prompt], device=self.config.device)
        small = self.forward('small', ids) if only != 'large' else None
        large = self.forward('large', ids) if only != 'small' else None
        cost = ForwardCost(len(prompt) if small else 0, len(prompt) if large else 0)
        cursor = HFCursor(self, row, len(prompt), small.past_key_values if small else None,
                          large.past_key_values if large else None,
                          small.logits[0, -1].clone() if small else None,
                          large.logits[0, -1].clone() if large else None,
                          small.hidden_states[-1][0, -1].clone() if small else None, cost)
        cursor.generation_limit = max_new_tokens
        cursor.prefix_digest = hashlib.sha256(str(row.get('id', '')).encode()).digest()
        for token in prompt:
            cursor.prefix_digest = extend_prefix(cursor.prefix_digest, token)
        budget = int(getattr(self, "transition_cache_mb",
                             os.environ.get("COMB_JELLIES_TRANSITION_CACHE_MB", "1024"))) * 1024**2
        if budget < 0:
            raise ValueError("Transition cache budget must be nonnegative")
        if only is None and budget and shareable_cache(cursor.small_cache) and shareable_cache(cursor.large_cache):
            cursor.transitions = TransitionCache(budget)
        return cursor


@dataclass
class HFCursor:
    env: HFEnvironment
    row: dict
    prompt_length: int
    small_cache: object
    large_cache: object
    small_logits: torch.Tensor
    large_logits: torch.Tensor
    hidden: torch.Tensor
    planning: ForwardCost
    tokens: list[int] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    large_count: int = 0
    done: bool = False
    finish_reason: str | None = None
    _grade: dict | None = None
    transitions: TransitionCache | None = None
    state_id: int = 0
    pending: list = field(default_factory=list)
    _observation: Observation | None = None
    tail_results: OrderedDict = field(default_factory=OrderedDict)
    # Shared across clones, never tied to the evictable GPU transition LRU.
    candidates: dict = field(default_factory=dict)
    prefix_digest: bytes = b''
    generation_limit: int | None = None

    def _candidate(self, kind):
        if self.env.config.token_temperature == 0:
            return sample_token(getattr(self, kind + '_logits'), self.env.config,
                                self.prefix_digest, kind, generated_tokens=self.tokens)
        key = (kind, tuple(self.tokens))
        if key not in self.candidates:
            self.candidates[key] = sample_token(getattr(self, kind + '_logits'),
                                               self.env.config, self.prefix_digest, kind,
                                               generated_tokens=self.tokens)
        return self.candidates[key]

    def _at_limit(self):
        limit = self.generation_limit or self.env.config.generation_budget(self.prompt_length)
        return len(self.tokens) >= limit

    def clone(self):
        # Isolate mutable cache/layer objects; standard DynamicLayer appends by
        # replacement, allowing the existing K/V tensors to remain shared.
        result = copy.copy(self)
        result.small_cache = fork_cache(self.small_cache)
        result.large_cache = fork_cache(self.large_cache)
        result.tokens, result.actions = list(self.tokens), list(self.actions)
        result.pending = list(self.pending)
        return result

    def finish_large(self, progress=None):
        self._finish_model('large', LLM, progress)

    def finish_small(self, progress=None):
        self._finish_model('small', SLM, progress)

    @torch.inference_mode()
    def _finish_model(self, kind, action, progress=None):
        if self.done:
            return
        # A fixed sampled completion is shared by every visit to this boundary.
        key = (kind, tuple(self.tokens))
        cached = self.tail_results.get(key)
        if cached is not None:
            tail, reason, grade = cached
            for token in tail:
                self.prefix_digest = extend_prefix(self.prefix_digest, token)
            self.tokens.extend(tail); self.actions.extend([action] * len(tail))
            self.large_count += int(action == LLM) * len(tail)
            self.done, self.finish_reason, self._grade = True, reason, grade
            if progress: progress(len(self.tokens), self.large_count)
            return
        self.materialize()
        # Release the unused model's KV and never query it in the tail.
        setattr(self, 'large_cache' if kind == 'small' else 'small_cache', None)
        start = len(self.tokens)
        while not self.done:
            token = sample_token(getattr(self, kind + '_logits'), self.env.config,
                                 self.prefix_digest, kind, generated_tokens=self.tokens)
            self.prefix_digest = extend_prefix(self.prefix_digest, token)
            self.tokens.append(token); self.actions.append(action); self.large_count += int(action == LLM)
            if token == self.env.tokenizer.eos_token_id or self._at_limit():
                self.done = True
                self.finish_reason = 'stop' if token == self.env.tokenizer.eos_token_id else 'length'
            else:
                ids = torch.tensor([[token]], device=self.env.config.device)
                output = self.env.forward(kind, ids, getattr(self, kind + '_cache'))
                setattr(self, kind + '_cache', output.past_key_values)
                setattr(self, kind + '_logits', output.logits[0, -1].clone())
                field_name = kind + '_tokens'
                setattr(self.planning, field_name, getattr(self.planning, field_name) + 1)
            if progress and (len(self.tokens) % 128 == 0 or self.done):
                progress(len(self.tokens), self.large_count)
        grade = self.grade()
        self.tail_results[key] = (tuple(self.tokens[start:]), self.finish_reason, grade)
        # Retain sampled outcomes for this question; never replace an evaluated
        # boundary with a different stochastic outcome after cache eviction.
        while self.env.config.token_temperature == 0 and len(self.tail_results) > 32:
            self.tail_results.popitem(last=False)

    def materialize(self):
        if self.pending:
            append_deltas(self.small_cache, self.pending, "small_delta")
            append_deltas(self.large_cache, self.pending, "large_delta")
            self.pending.clear()

    @torch.inference_mode()
    def replay_prefix(self, tokens, actions):
        """Restore KV for known tokens, without choosing tokens or running MCTS.

        Used after traversing a disk-cached prefix. One chunk replaces repeated
        decode calls; the numerical precision remains that of the frozen LMs.
        """
        if not tokens:
            return
        if self.done or len(tokens) != len(actions) or any(a not in (SLM, LLM) for a in actions):
            raise ValueError('Invalid prefix replay')
        if (self.env.tokenizer.eos_token_id in tokens
                or len(self.tokens) + len(tokens) >= (self.generation_limit or self.env.config.generation_budget(self.prompt_length))):
            raise ValueError('Cannot hydrate a terminal prefix')
        self.materialize()
        ids = torch.tensor([tokens], device=self.env.config.device)
        small = self.env.forward('small', ids, self.small_cache)
        large = self.env.forward('large', ids, self.large_cache)
        self.small_cache, self.large_cache = small.past_key_values, large.past_key_values
        self.small_logits, self.large_logits = small.logits[0, -1].clone(), large.logits[0, -1].clone()
        self.hidden = small.hidden_states[-1][0, -1].clone()
        self.planning.small_tokens += len(tokens)
        self.planning.large_tokens += len(tokens)
        for token in tokens:
            self.prefix_digest = extend_prefix(self.prefix_digest, token)
        self.tokens.extend(tokens); self.actions.extend(actions)
        self.large_count += actions.count(LLM)
        self._observation = None
        # State IDs belong to the old in-memory transition cache.
        self.transitions = None

    @torch.inference_mode()
    def policy_features(self):
        if self.done:
            raise ValueError("Terminal cursor has no next-token observation")
        probs = self.small_logits.float().softmax(-1)
        top = probs.topk(2).values
        entropy = -(probs * probs.clamp_min(1e-30).log()).sum()
        count = len(self.tokens)
        stats = torch.stack([top[0], top[1], top[0] - top[1], entropy])
        # Evaluation may extend generation without changing the trained feature scale.
        feature_limit = getattr(self.env, 'policy_feature_max_new_tokens', self.env.config.max_new_tokens)
        if feature_limit is None:
            feature_limit = self.generation_limit or self.env.config.generation_budget(self.prompt_length)
        history = stats.new_tensor([count / feature_limit,
                                   self.large_count / max(1, count),
                                   self.large_count / (self.large_count + 1000.0),
                                   float(bool(self.actions) and self.actions[-1] == SLM)])
        return tuple(torch.cat([self.hidden.float(), stats, history]).cpu().tolist())

    @torch.inference_mode()
    def observe(self):
        if self.done:
            raise ValueError("Terminal cursor has no next-token observation")
        if self._observation is not None:
            return self._observation
        self._observation = Observation(self.policy_features(), self._candidate('small'),
                                        self._candidate('large'), len(self.tokens))
        return self._observation

    @torch.inference_mode()
    def advance(self, action):
        if self.done or action not in (SLM, LLM):
            raise ValueError("Invalid action or terminal cursor")
        if self._observation is None:
            token = self._candidate('small' if action == SLM else 'large')
        else:
            token = self._observation.small_token if action == SLM else self._observation.large_token
        self._observation = None
        self.prefix_digest = extend_prefix(self.prefix_digest, token)
        self.tokens.append(token)
        self.actions.append(action)
        self.large_count += int(action == LLM)
        eos = self.env.tokenizer.eos_token_id
        if token == eos or self._at_limit():
            self.done = True
            self.finish_reason = "stop" if token == eos else "length"
            return
        key = (self.state_id, token)
        cached = self.transitions.get(key) if self.transitions is not None else None
        if cached is not None:
            self.pending.append(cached)
            self.state_id = cached.state_id
            self.small_logits, self.large_logits, self.hidden = cached.small_logits, cached.large_logits, cached.hidden
            self.planning.reused_transitions += 1
            # Bound the number of detached deltas retained by a live cursor.
            if len(self.pending) >= 64:
                self.materialize()
            return
        self.materialize()
        ids = torch.tensor([[token]], device=self.env.config.device)
        small = self.env.forward('small', ids, self.small_cache)
        large = self.env.forward('large', ids, self.large_cache)
        self.small_cache, self.large_cache = small.past_key_values, large.past_key_values
        self.small_logits, self.large_logits = small.logits[0, -1].clone(), large.logits[0, -1].clone()
        self.hidden = small.hidden_states[-1][0, -1].clone()
        self.planning.small_tokens += 1
        self.planning.large_tokens += 1
        if self.transitions is not None:
            self.state_id = self.transitions.next_id()
            self.transitions.put(key, Transition(
                self.state_id, token_delta(self.small_cache), token_delta(self.large_cache),
                self.small_logits, self.large_logits, self.hidden))

    def grade(self):
        if not self.done:
            raise ValueError("Only complete episodes can be graded")
        if self._grade is None:
            text = self.env.tokenizer.decode(self.tokens, skip_special_tokens=True)
            self._grade = self.env.grader(self.row, text, self.finish_reason)
        return self._grade

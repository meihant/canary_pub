"""Stateful policies attached to vLLM-Duo's queued token router before warmup."""

import hashlib
import math


def normalized_entropy(logits):
    """Full vocabulary entropy, before the sampler applies penalties."""
    logp = logits.float().log_softmax(dim=-1)
    return -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum(dim=-1) / math.log(
        logits.shape[-1]
    )


class RandomRouter:
    """Start on SLM. Each accepted token determines the next model."""

    def __init__(self, probability, seed=17):
        self.probability = probability
        self.seed = seed
        self.next_large = {}

    def decide_device(self, req_ids, hidden):
        import torch

        return torch.tensor(
            [self.next_large.get(r, False) for r in req_ids],
            dtype=torch.long,
            device=hidden.device,
        )

    def commit(self, rid, index, route):
        digest = hashlib.sha256(f"{self.seed}:{rid}:{index}".encode()).digest()
        draw = int.from_bytes(digest[:8], "big") / float(1 << 64)
        self.next_large[rid] = draw > 1 - self.probability

    def discard(self, rid):
        self.next_large.pop(rid, None)


class RStitchRouter:
    """Hand off on uncertain SLM steps and return after a confident LLM token."""

    def __init__(self, small, threshold):
        self.small = small
        self.threshold = threshold
        self.active = set()
        self.observed = {}

    def decide_device(self, req_ids, hidden):
        import torch

        logits = self.small.execute_model_state.logits
        large = normalized_entropy(logits) > self.threshold
        if self.active:
            large |= torch.tensor(
                [rid in self.active for rid in req_ids],
                device=logits.device,
                dtype=torch.bool,
            )
        return large.long()

    def observe(self, req_ids, logits):
        stay = (normalized_entropy(logits) > self.threshold).tolist()
        self.observed.update(zip(req_ids, stay, strict=True))

    def commit(self, rid, index, route):
        if route and self.observed.pop(rid):
            self.active.add(rid)
        else:
            self.active.discard(rid)

    def discard(self, rid):
        self.observed.pop(rid, None)
        self.active.discard(rid)

    def attach(self, runner):
        sample = runner.sample_tokens

        def sample_large(*args, **kwargs):
            # The public route has already been committed to the LLM. Its
            # current token is retained even if the next step goes to the SLM.
            self.observe(runner.input_batch.req_ids, runner.execute_model_state.logits)
            return sample(*args, **kwargs)

        runner.sample_tokens = sample_large

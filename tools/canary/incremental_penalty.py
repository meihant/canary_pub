"""Output-only, greedy repetition penalties shared by synchronous runners."""
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _penalize(logits, seen, state, penalty, stride, vocab: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    slot = tl.load(state + row * 3)
    epoch = tl.load(state + row * 3 + 1)
    latest = tl.load(state + row * 3 + 2)
    pos = seen + slot * vocab + col
    valid = col < vocab
    match = col == latest
    # Each column belongs to a single program, and each row has a unique slot.
    old = tl.load(pos, valid, 0)
    tl.store(pos, epoch, valid & match)
    mask = valid & ((old == epoch) | match)
    address = logits + row * stride + col
    x = tl.load(address, mask, 0.0)
    tl.store(address, tl.where(x > 0, tl.div_rn(x, penalty), x * penalty), mask)


class IncrementalPenalty:
    """Keep accepted output membership by request, never by transient batch row."""

    def __init__(self, public, capacity, penalty):
        self.public = public
        self.penalty = float(penalty)
        self.host = np.empty((capacity, 3), dtype=np.int32)
        self.free = list(range(capacity))
        self.slots = {}
        self.epoch = 0
        self.seen = None

    def install(self, runner):
        def apply(logits, sampling_metadata, output_token_ids):
            return self.apply(logits, runner.input_batch.req_ids)
        runner.sampler.apply_penalties = apply

    def apply(self, logits, ids):
        n, vocab = logits.shape
        if not n:
            return logits
        if logits.dtype != torch.float32 or logits.stride(1) != 1 or n != len(ids):
            raise ValueError("Expected contiguous vocabulary axis and FP32 vLLM sampler logits")
        if self.seen is None:
            self.seen = torch.zeros((len(self.host), vocab), device=logits.device, dtype=torch.int32)
        if self.seen.shape[1] != vocab or logits.device != self.seen.device:
            raise ValueError("Runners must share the same vocabulary and device")

        requests = self.public.requests
        for row, rid in enumerate(ids):
            tokens = requests[rid].output_token_ids
            size = len(tokens)
            entry = self.slots.get(rid)
            if entry is None:
                if not self.free:
                    # A preempted request can remain in requests. Recover its
                    # prefix if it returns, and never evict a row in this step.
                    active = set(ids)
                    for stale in self.slots.keys() - active:
                        self.free.append(self.slots.pop(stale)[0])
                slot = self.free.pop()
                previous, old_size, epoch = None, 0, 0
            else:
                slot, previous, old_size, epoch = entry
            if previous is not tokens or size < old_size or size > old_size + 1:
                self.epoch += 1
                epoch = self.epoch
                if size > 1:
                    # Recovery only. In the normal path the sole new token is
                    # applied and recorded in the same kernel as the penalty.
                    index = torch.as_tensor(tokens, device=logits.device, dtype=torch.long)
                    self.seen[slot].index_fill_(0, index, epoch)
            self.slots[rid] = (slot, tokens, size, epoch)
            self.host[row] = slot, epoch, tokens[-1] if size else -1
        state = torch.from_numpy(self.host[:n]).to(logits.device, non_blocking=True)
        _penalize[(n, triton.cdiv(vocab, 1024))](
            logits, self.seen, state, self.penalty, logits.stride(0), vocab, 1024
        )
        return logits

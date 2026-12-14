"""Routing state follows request IDs across retries and batch reordering."""

from types import SimpleNamespace as NS
import hashlib
import torch
from baseline.policies import RStitchRouter, RandomRouter, normalized_entropy


def test_bidirectional_routing():
    low = torch.tensor([[100.0, -100.0, -100.0]])
    high = torch.zeros_like(low)
    public = NS(execute_model_state=NS(logits=torch.cat([high, high])))
    policy = RStitchRouter(public, 0.2)
    hidden = torch.zeros((2, 3))
    assert policy.decide_device(["a", "b"], hidden).tolist() == [1, 1]
    private = NS(
        execute_model_state=NS(logits=torch.cat([low, high])),
        input_batch=NS(req_ids=["b", "a"]),
        sample_tokens=lambda _: [7, 8],
    )
    policy.attach(private)
    assert private.sample_tokens(None) == [7, 8]
    policy.commit("a", 0, 1)
    policy.commit("b", 0, 1)
    public.execute_model_state.logits = torch.cat([low, low])
    for _ in range(2):
        assert policy.decide_device(["b", "a"], hidden).tolist() == [0, 1]
    policy.observe(["a"], low)
    policy.commit("a", 1, 1)
    assert policy.decide_device(["a", "b"], hidden).tolist() == [0, 0]
    policy.discard("a")
    assert not policy.observed and not policy.active
    assert normalized_entropy(torch.tensor([[0.0, -torch.inf]])).item() == 0


def test_random_stable_next_action():
    router = RandomRouter(0.2)
    hidden = torch.zeros((3, 1))
    ids = ["a", "b", "c"]
    assert router.decide_device(ids, hidden).tolist() == [0] * 3
    for step in range(20):
        for rid in ids:
            router.commit(rid, step, 0)
        ids.reverse()
        expected = [
            int(
                int(hashlib.sha256(f"17:{rid}:{step}".encode()).hexdigest()[:16], 16)
                / 2**64
                > 0.8
            )
            for rid in ids
        ]
        assert router.decide_device(ids, hidden).tolist() == expected
    for rid in ids:
        router.discard(rid)
    assert not router.next_large

"""End-to-end cutoffs, orientation, saturation and adapter invariants."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tools.canary.deciles import GRID, deciles, install, margin, signature, validate
from baseline.policies import RandomRouter


def test_linear_cutoffs_ties():
    assert deciles(range(-5, 6))["cutoffs"] == list(range(-4, 5))
    assert deciles([0] * 100)["fraction_above"] == [0] * 9
    for scores in ([], [float("inf")], [np.nan]):
        with pytest.raises(ValueError):
            deciles(scores)


def test_span_saturation_and_tie():
    x = torch.tensor([[100.0, 125.0], [0.0, 30.0], [0.0, -35.0]])
    assert margin(x).tolist() == [25, 30, -35]
    assert x.softmax(-1)[0, 1] == x.softmax(-1)[1, 1]
    lengths = torch.ones((3, 2, 5))
    policy = NS(forward_from_features=lambda: (x, lengths, None))
    install(NS(policy=policy), NS(router="comb_jellies", raw_cutoff=25.0))
    scores, actual, _ = policy.forward_from_features()
    assert actual is lengths
    assert scores.argmax(-1).tolist() == [0, 1, 0]


def test_citer_defer_and_random_direction():
    r = NS(head=NS(linear=lambda x: x, mlp=lambda x: x), DEFER=1)
    x = torch.tensor([[-12.0], [1.0], [15.0]])
    install(r, NS(router="citer", raw_cutoff=-1.0))
    assert r.select_large(x, None).tolist() == [True, False, False]
    install(r, NS(router="collm", raw_cutoff=1.0))
    assert r.select_large(x, x.repeat(1, 2)).tolist() == [False, False, True]
    for i, q in enumerate(GRID):
        random = RandomRouter(0.5)
        install(random, NS(router="random", raw_cutoff=q))
        assert random.probability == (9 - i) / 10


def test_frozen_deciles(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    a = NS(
        router="collm",
        small_model=tmp_path,
        large_model=tmp_path,
        checkpoint=None,
        deciles=tmp_path / "test.json",
        calibrate_deciles=False,
        threshold=0.3,
    )
    d = dict(signature(a), cutoffs=list(range(9)))
    a.deciles.write_text(json.dumps(d))

    def error(message):
        raise ValueError(message)

    validate(NS(error=error), a)
    assert a.raw_cutoff == 2
    a.router = "citer"
    with pytest.raises(ValueError):
        validate(NS(error=error), a)
    a.router = "collm"
    d["cutoffs"].reverse()
    a.deciles.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        validate(NS(error=error), a)

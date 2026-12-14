"""Model-independent, single-agent PUCT. Actions: 1=SLM, 0=LLM.

Values always describe the SAME complete-episode reward: no discount, no
negamax sign change, and no additional per-edge cost deduction.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol

SLM, LLM = 1, 0


@dataclass(frozen=True)
class RewardConfig:
    k: float = 100.0
    penalty: float = 0.5

    def __post_init__(self):
        if not math.isfinite(self.k) or self.k <= 0:
            raise ValueError("K must be finite and positive")
        if not math.isfinite(self.penalty) or not 0 <= self.penalty <= 1:
            raise ValueError("lambda must be in [0, 1] for the tanh value range")

    def __call__(self, correct: bool, large_count: int) -> float:
        if large_count < 0:
            raise ValueError("Negative LLM count")
        return float(correct) - self.penalty * large_count / (large_count + self.k)


@dataclass(frozen=True)
class Observation:
    features: tuple[float, ...]
    small_token: int
    large_token: int
    step: int

    @property
    def agrees(self) -> bool:
        return self.small_token == self.large_token


class Cursor(Protocol):
    """A private mutable decoder cursor; clone must isolate both KV caches."""
    done: bool
    large_count: int

    def clone(self) -> Cursor: ...
    def observe(self) -> Observation: ...
    def advance(self, action: int) -> None: ...
    def grade(self) -> dict: ...


class Predictor(Protocol):
    def __call__(self, features: tuple[float, ...]) -> tuple[float, float]:
        """Return (P(SLM), V) using only the observation."""
        ...


@dataclass
class Edge:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    child: Node | None = None

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    def backup(self, value: float) -> None:
        self.visits += 1
        self.value_sum += value


@dataclass
class Node:
    observation: Observation | None = None
    value: float | None = None
    terminal_value: float | None = None
    edges: dict[int, Edge] = field(default_factory=dict)

    @property
    def expanded(self) -> bool:
        return self.observation is not None

    def expand(self, observation: Observation, predictor: Predictor) -> None:
        p, v = predictor(observation.features)
        if not (math.isfinite(p) and 0 <= p <= 1 and math.isfinite(v) and -1 <= v <= 1):
            raise ValueError("Predictor must return finite P in [0,1], V in [-1,1]")
        self.observation, self.value = observation, v
        self.edges = {SLM: Edge(1.0)} if observation.agrees else {
            SLM: Edge(p), LLM: Edge(1.0 - p)}

    def select(self, c_puct: float) -> int:
        n = sum(e.visits for e in self.edges.values())
        # At N=0 the exact PUCT expression ties; use the prior, then SLM.
        return max(self.edges, key=lambda a: (
            self.edges[a].q + c_puct * self.edges[a].prior * math.sqrt(n)
            / (1 + self.edges[a].visits), self.edges[a].prior, a))

    def policy_small(self) -> float:
        if self.observation is None:
            raise ValueError("Unexpanded node")
        if self.observation.agrees:
            return 1.0
        n = sum(e.visits for e in self.edges.values())
        if not n:
            raise ValueError("A disagreement policy requires at least one simulation")
        return self.edges[SLM].visits / n


class MCTS:
    def __init__(self, predictor: Predictor, reward: RewardConfig = RewardConfig(),
                 simulations: int = 8, c_puct: float = 1.0, search_horizon: int | None = None):
        if simulations < 1 or not math.isfinite(c_puct) or c_puct <= 0:
            raise ValueError("simulations and c_puct must be positive")
        self.predictor, self.reward = predictor, reward
        self.simulations, self.c_puct = simulations, c_puct
        if search_horizon is not None and search_horizon < 1:
            raise ValueError("search_horizon must be positive")
        self.search_horizon = search_horizon
        self.leaf_evaluations = 0
        self.terminal_backups = 0

    def reward_count(self, cursor):
        # Correctness always uses the complete answer; charge only decisions
        # inside the controllable routing window. Keep total cost separately.
        if self.search_horizon is None:
            return cursor.large_count
        return cursor.actions[:self.search_horizon].count(LLM)

    def simulate(self, root: Node, cursor: Cursor) -> float:
        """Stop at a new disagreement leaf; collapse all agreement chains."""
        node, path = root, []
        while True:
            if (not cursor.done and self.search_horizon is not None
                    and len(cursor.actions) >= self.search_horizon):
                # Beyond the routing window, cache one complete SLM continuation.
                # Never bootstrap a fictitious terminal at the cutoff.
                if node.terminal_value is None:
                    finish_small(cursor)
                    node.terminal_value = self.reward(cursor.grade()["status"] == "correct", self.reward_count(cursor))
                value = node.terminal_value
                self.terminal_backups += 1
                break
            if cursor.done:
                if node.terminal_value is None:
                    grade = cursor.grade()
                    node.terminal_value = self.reward(grade["status"] == "correct", self.reward_count(cursor))
                value = node.terminal_value
                self.terminal_backups += 1
                break
            if not node.expanded:
                node.expand(cursor.observe(), self.predictor)
                if not node.observation.agrees:
                    value = node.value
                    self.leaf_evaluations += 1
                    break
            action = node.select(self.c_puct)
            edge = node.edges[action]
            path.append(edge)
            cursor.advance(action)
            if edge.child is None:
                edge.child = Node()
            node = edge.child
        for edge in path:
            edge.backup(value)
        return value

    def search(self, cursor: Cursor, root: Node | None = None) -> Node:
        if cursor.done:
            raise ValueError("Cannot search a terminal cursor")
        root = root if root is not None else Node()
        if not root.expanded:
            root.expand(cursor.observe(), self.predictor)
        if not root.observation.agrees:
            for _ in range(self.simulations):
                self.simulate(root, cursor.clone())
        return root


def finish_large(cursor, progress=None):
    if hasattr(cursor, "finish_large"):
        cursor.finish_large(progress=progress)
    else:
        while not cursor.done:
            cursor.advance(LLM)
            if progress and (len(cursor.actions) % 128 == 0 or cursor.done):
                progress(len(cursor.actions), cursor.large_count)


def finish_small(cursor, progress=None):
    if hasattr(cursor, "finish_small"):
        cursor.finish_small(progress=progress)
    else:
        while not cursor.done:
            cursor.advance(SLM)
            if progress and (len(cursor.actions) % 128 == 0 or cursor.done):
                progress(len(cursor.actions), cursor.large_count)


def play_episode(cursor: Cursor, search: MCTS, *, seed: int = 42,
                 temperature: float = 1.0, progress=None) -> dict:
    """Re-search each real decision, then label ALL played states with final R.

    pi targets are raw normalized visits even when behavior temperature != 1.
    Unfinished search leaves are never assigned made-up terminal labels.
    """
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    rng, node, samples, actions = random.Random(seed), None, [], []
    while not cursor.done:
        if search.search_horizon is not None and len(actions) >= search.search_horizon:
            count = len(cursor.actions)
            finish_small(cursor, progress)
            actions.extend(cursor.actions[count:])
            break
        node = search.search(cursor, node)
        p = node.policy_small()
        if node.observation.agrees:
            action = SLM
        elif temperature == 0:
            action = max(node.edges, key=lambda a: (node.edges[a].visits, a))
        else:
            # Log-space temperature prevents overflow for small temperatures.
            logs = {a: math.log(e.visits) / temperature for a, e in node.edges.items() if e.visits}
            peak = max(logs.values())
            weights = {a: math.exp(v - peak) for a, v in logs.items()}
            ps = weights.get(SLM, 0.0) / sum(weights.values())
            action = SLM if rng.random() < ps else LLM
        samples.append({"features": list(node.observation.features),
                        "small_token": node.observation.small_token,
                        "large_token": node.observation.large_token,
                        "step": node.observation.step, "agree": node.observation.agrees,
                        "p_target": p,
                        "p_prior": node.edges[SLM].prior,
                        "v_pred": node.value,
                        "visits": {str(a): e.visits for a, e in node.edges.items()},
                        "q": {str(a): e.q for a, e in node.edges.items()}})
        actions.append(action)
        cursor.advance(action)
        if progress is not None and (len(actions) % 128 == 0 or cursor.done):
            progress(len(actions), cursor.large_count)
        # Retain the chosen subtree; siblings and their features can be freed.
        node = node.edges[action].child
    grade = cursor.grade()
    reward_large_count = search.reward_count(cursor)
    reward = search.reward(grade["status"] == "correct", reward_large_count)
    for sample in samples:
        sample["v_target"] = reward
    return {"actions": actions, "large_count": cursor.large_count,
            "reward_large_count": reward_large_count,
            "small_count": len(actions) - cursor.large_count,
            "reward": reward, "grade": grade, "samples": samples,
            "leaf_evaluations": search.leaf_evaluations,
            "terminal_backups": search.terminal_backups}

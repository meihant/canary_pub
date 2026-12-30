"""Canary's external vLLM-Duo adapter. Keep feature selection with its checkpoint."""

import sys
from pathlib import Path

import torch

from vllm_dual.token_routers import TokenRouter

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.evaluation import load_checkpoint


class CanaryMarginRouter(TokenRouter):
    def __init__(self, config, hidden_size, device, runner):
        super().__init__(config, runner)
        self.head, _ = load_checkpoint(config.router_checkpoint, device)
        if self.head.config["hidden_dim"] != hidden_size or self.head.include_entropy:
            raise ValueError("Expected a three-feature checkpoint matching the small model")

    def select_large(self, hidden, logits):
        embedding = self.runner.model.embed_input_ids(logits.argmax(dim=-1))
        top = logits.topk(self.head.config["top_k"], sorted=True).values
        features = torch.cat((hidden, top, embedding), dim=-1).half()
        return self.head(features).sigmoid() >= self.threshold


def load_router(config, hidden_size, device, runner):
    return CanaryMarginRouter(config, hidden_size, device, runner)

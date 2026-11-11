"""RouterZero-style shared trunk with sigmoid policy and tanh value heads."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FEATURE_VERSION = "small_last_stats_history_v1"
ARCHITECTURE = "shared_layernorm_256_128_pv_v2"


@dataclass(frozen=True)
class NetworkConfig:
    input_dim: int
    hidden_dim: int = 256
    bottleneck_dim: int = 128


class PolicyValueNet(nn.Module):
    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config
        self.register_buffer("mean", torch.zeros(config.input_dim))
        self.register_buffer("std", torch.ones(config.input_dim))

        self.body = nn.Sequential(nn.LayerNorm(config.input_dim),
                                  nn.Linear(config.input_dim, config.hidden_dim), nn.SiLU(),
                                  nn.Linear(config.hidden_dim, config.bottleneck_dim), nn.SiLU())
        self.policy = nn.Linear(config.bottleneck_dim, 1)
        self.value = nn.Linear(config.bottleneck_dim, 1)

    def outputs(self, x):
        x = (x.float() - self.mean) / self.std
        h = self.body(x)
        logits = self.policy(h).squeeze(-1)
        v = self.value(h).squeeze(-1).tanh()
        eps = torch.finfo(v.dtype).eps
        return logits, v.clamp(-1 + eps, 1 - eps)

    def forward(self, x):
        logits, v = self.outputs(x)
        eps = torch.finfo(logits.dtype).eps
        return logits.sigmoid().clamp(eps, 1 - eps), v

    @torch.inference_mode()
    def predict(self, features):
        device = self.mean.device
        p, v = self(torch.tensor(features, dtype=torch.float32, device=device)[None])
        return float(p.item()), float(v.item())


def fit(model, features, policies, rewards, *, steps=1000, batch_size=256,
        learning_rate=3e-4, seed=42, fit_normalizer=False):
    if steps < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Invalid training hyperparameters")
    x = torch.as_tensor(features, dtype=torch.float32).cpu()
    p = torch.as_tensor(policies, dtype=torch.float32).cpu()
    v = torch.as_tensor(rewards, dtype=torch.float32).cpu()
    if x.ndim != 2 or x.shape[1] != model.config.input_dim or not len(x):
        raise ValueError("Empty or incompatible features")
    if p.shape != (len(x),) or v.shape != p.shape:
        raise ValueError("One policy and value target is required per state")
    if not all(torch.isfinite(t).all() for t in (x, p, v)):
        raise ValueError("Nonfinite training data")
    if (p < 0).any() or (p > 1).any() or (v < -1).any() or (v > 1).any():
        raise ValueError("Targets outside policy/value ranges")
    device = model.mean.device
    if fit_normalizer:
        model.mean.copy_(x.mean(0).to(device))
        model.std.copy_(x.std(0, unbiased=False).clamp_min(1e-6).to(device))
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    model.train()
    sums = [0.0, 0.0]
    for _ in range(steps):
        idx = torch.randint(len(x), (batch_size,), generator=generator)
        logits, prediction = model.outputs(x[idx].to(device))
        policy_loss = F.binary_cross_entropy_with_logits(logits, p[idx].to(device))
        value_loss = F.mse_loss(prediction, v[idx].to(device))
        loss = policy_loss + value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sums[0] += float(policy_loss.detach())
        sums[1] += float(value_loss.detach())
    model.eval()
    return {"steps": steps, "samples": len(x), "policy_loss": sums[0] / steps,
            "value_loss": sums[1] / steps}


def save_checkpoint(path, model, metadata, optimizer=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {"format": "comb_jellies_v2", "architecture": ARCHITECTURE, "feature_version": FEATURE_VERSION,
                "config": asdict(model.config), "state_dict": model.state_dict(),
                "metadata": metadata}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data.get("format") != "comb_jellies_v2" or data.get("architecture") != ARCHITECTURE
            or data.get("feature_version") != FEATURE_VERSION):
        raise ValueError("Incompatible checkpoint: expected shared-trunk v2 policy/value network")
    model = PolicyValueNet(NetworkConfig(**data["config"]))
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval(), data["metadata"]

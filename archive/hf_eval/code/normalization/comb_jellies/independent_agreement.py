"""Standalone agreement classifier: no parameters shared with the p/v router."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .network import NetworkConfig, FEATURE_VERSION
from .agreement_metrics import gate_metrics


class AgreementNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer('mean', torch.zeros(config.input_dim))
        self.register_buffer('std', torch.ones(config.input_dim))
        self.layers = nn.Sequential(nn.LayerNorm(config.input_dim),
            nn.Linear(config.input_dim, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, config.bottleneck_dim), nn.SiLU(),
            nn.Linear(config.bottleneck_dim, 1))

    def forward(self, x):
        return self.layers((x.float()-self.mean)/self.std).squeeze(-1)

    @torch.inference_mode()
    def predict(self, features):
        return float(self(torch.tensor(features,device=self.mean.device)[None]).sigmoid().item())


def save(path, model, metadata, optimizer=None):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    payload=dict(format='comb_jellies_independent_s_v1',feature_version=FEATURE_VERSION,
                 config=asdict(model.config),state_dict=model.state_dict(),metadata=metadata)
    if optimizer is not None:payload['optimizer_state']=optimizer.state_dict()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)


def load(path,device='cpu'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['format']!='comb_jellies_independent_s_v1' or data['feature_version']!=FEATURE_VERSION:
        raise ValueError('Expected independent s checkpoint')
    model=AgreementNet(NetworkConfig(**data['config']))
    model.load_state_dict(data['state_dict'])
    return model.to(device).eval(),data['metadata']


def select_f1(probabilities, labels):
    """Agreement-positive, token-micro F1; never split equal scores.

    Equal maximum F1 is resolved by choosing the higher threshold.
    """
    p=np.asarray(probabilities,dtype=float);y=np.asarray(labels,dtype=bool)
    if p.ndim!=1 or p.shape!=y.shape or not len(p) or not np.isfinite(p).all() or not y.any():
        raise ValueError('Invalid calibration predictions')
    order=np.argsort(-p,kind='stable');scores=p[order];truth=y[order]
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    tp=np.cumsum(truth)[ends];count=ends+1
    f1=2*tp/(count+y.sum())
    best=int(np.argmax(f1));threshold=float(scores[ends[best]])
    return dict(**gate_metrics(p,y,threshold),f1=float(f1[best]),
                positive_class='SLM_LLM_token_agreement',averaging='micro_over_token_states',
                all_agree_f1=float(2*y.sum()/(len(y)+y.sum())))


def prefix_features(hidden, logits, actions, feature_limit=2048):
    """Feature vectors BEFORE each saved action, matching HFCursor.policy_features."""
    n=len(actions)
    if hidden.shape[0]!=n or logits.shape[0]!=n:raise ValueError('Prefix alignment mismatch')
    probs=logits.float().softmax(-1);top=probs.topk(2,dim=-1).values
    entropy=-(probs*probs.clamp_min(1e-30).log()).sum(-1)
    stats=torch.stack([top[:,0],top[:,1],top[:,0]-top[:,1],entropy],dim=1)
    a=torch.tensor(actions,device=hidden.device)
    counts=torch.arange(n,device=hidden.device,dtype=torch.float32)
    llm=(a==0).cumsum(0)-(a==0).long()
    previous=torch.cat([torch.zeros(1,device=hidden.device),(a[:-1]==1).float()])
    history=torch.stack([counts/feature_limit,llm/counts.clamp_min(1),llm/(llm+1000.),previous],dim=1)
    return torch.cat([hidden.float(),stats,history],dim=1)

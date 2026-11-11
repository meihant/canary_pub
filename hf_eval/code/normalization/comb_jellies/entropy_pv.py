"""Entropy teacher and a hidden-only policy/value student for full-path routing."""
from dataclasses import asdict
from pathlib import Path
import math
import torch
from .network import PolicyValueNet,NetworkConfig

FORMAT='comb_jellies_hidden_only_pv_v1'
FEATURE_VERSION='small_last_hidden_only_v1'


def entropy_probability(entropy,threshold,temperature=.25):
    if temperature<=0:raise ValueError('Positive entropy temperature required')
    z=max(-60.,min(60.,(threshold-entropy)/temperature))
    return 1/(1+math.exp(-z))


class HiddenPV(PolicyValueNet):
    """LayerNorm -> Linear256/SiLU -> Linear128/SiLU -> separate p/v heads.

    Only the SLM last hidden vector enters this model. Entropy is a teacher
    target, never an input or an inference-time residual.
    """
    pass


def save(path,model,metadata,optimizer=None):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    payload=dict(format=FORMAT,feature_version=FEATURE_VERSION,config=asdict(model.config),
        state_dict=model.state_dict(),metadata=metadata)
    if optimizer is not None:payload['optimizer_state']=optimizer.state_dict()
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    torch.save(payload,temp);temp.replace(path)


def load(path,device='cpu'):
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['format']!=FORMAT or data['feature_version']!=FEATURE_VERSION:raise ValueError('Expected hidden-only p/v')
    model=HiddenPV(NetworkConfig(**data['config']))
    model.load_state_dict(data['state_dict']);return model.to(device).eval(),data['metadata']

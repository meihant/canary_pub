"""Share only frozen-SLM features/candidates, never teacher-dependent labels."""
import fcntl
import json
from pathlib import Path
from tools.canary.data import sha256
from tools.canary.release_io import atomic_json,object_sha,torch_save


def model_identity(plan, runtime):
    pin=plan['model_pins']['slm']
    identity=({k:v for k,v in pin.get('files',{}).items() if '.cache' not in Path(k).parts}
              if pin.get('files') else dict(path=pin['path'],revision=pin['revision']))
    return dict(version=1,slm=identity,feature_version=plan['contract']['feature_version'],
                chunk=plan['extraction_chunk'],top_k=plan['top_k'],dtype='bfloat16',runtime=runtime,
                code={name:sha256(Path(__file__).parent/name) for name in ('model_pair.py',)})


def input_key(identity,ids,positions):
    return object_sha(dict(identity=identity,input_ids=ids,positions=positions))


def get_features(root,identity,ids,positions,feature_dim,compute):
    """Serialize concurrent producers and verify the entire cached tensor file on read."""
    import torch
    key=input_key(identity,ids,positions);directory=Path(root)/key[:2];directory.mkdir(parents=True,exist_ok=True)
    path=directory/(key+'.pt');receipt=path.with_suffix('.json')
    with path.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        hit=receipt.exists()
        if hit:
            saved=json.loads(receipt.read_text())
            if saved['key']!=key or saved['sha256']!=sha256(path):raise ValueError('SLM feature cache changed')
            data=torch.load(path,map_location='cpu',weights_only=True)
        else:
            small=compute();data=dict(features=small['features'].cpu(),candidates=small['candidates'].cpu(),identity=identity,key=key)
        if data['identity']!=identity or data['key']!=key:raise ValueError('SLM feature cache identity mismatch')
        if data['features'].shape!=(len(positions),feature_dim) or data['candidates'].shape!=(len(positions),):
            raise ValueError('SLM feature cache dimensions mismatch')
        if not data['features'].is_floating_point() or not torch.isfinite(data['features']).all():
            raise ValueError('Nonfinite SLM features')
        if data['candidates'].dtype!=torch.int64:raise ValueError('Invalid SLM candidates')
        if not hit:
            torch_save(path,data);atomic_json(receipt,dict(key=key,sha256=sha256(path),identity=identity))
        reference=dict(path=str(path.resolve()),key=key,sha256=json.loads(receipt.read_text())['sha256'])
        return dict(features=data['features'],candidates=data['candidates'],reference=reference),hit


def read_reference(reference):
    """Load shared tensors while retaining pair-specific labels in separate files."""
    import torch
    path=Path(reference['path'])
    if sha256(path)!=reference['sha256']:raise ValueError('Referenced SLM tensor file changed')
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['key']!=reference['key']:raise ValueError('Referenced SLM key changed')
    return data

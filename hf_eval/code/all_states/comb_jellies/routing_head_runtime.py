"""Dispatch frozen heads without changing existing disagreement inference."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def load(study, plan, env):
    path = Path(study)/'artifacts/d_head.pt'
    if plan.get('router_kind') != 'official_r2r':
        from .r2r_disagreement_head import load as legacy
        return legacy(path, 'cuda')
    import torch
    source = Path(plan['official_router_source'])
    spec = importlib.util.spec_from_file_location('pinned_official_r2r_router', source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    data = torch.load(path, map_location='cpu', weights_only=True)
    assert data['model_type'] == 'HiddenStatesTokenLMHeadLogitsClassifier'
    args = dict(data['init_args'])
    assert args['freeze_lm_head'] and not args['use_position_embedding']
    # The published checkpoint omits frozen embeddings. Supply the identical
    # local Qwen embedding weights to the unmodified upstream constructor.
    # This avoids downloading/loading a second complete language model.
    upstream.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **kw: env.small)
    model = upstream.create_classifier(data['model_type'], **args)
    state = dict(data['state_dict'])
    assert 'token_embeddings.weight' not in state
    state['token_embeddings.weight'] = model.token_embeddings.weight.detach()
    model.load_state_dict(state, strict=True)
    model = model.to(device=env.config.device, dtype=torch.float32).eval()
    model.official_r2r = True
    model.config = {'top_k': args['logits_size']}
    return model, {k:v for k,v in data.items() if k != 'state_dict'}


def score(head, cursor):
    if not getattr(head, 'official_r2r', False):
        from .r2r_disagreement_head import cursor_features
        return float(head(cursor_features(cursor, head.config['top_k'],
            include_entropy=head.config.get('include_entropy', False))[None]).sigmoid().item())
    import torch
    # Match upstream switching.py: raw top-k logits, FP32 final hidden state,
    # and the token the SLM sampler would actually choose (including RP).
    token = torch.tensor([cursor.cursor._candidate('small')], device=cursor.hidden.device)
    return float(head(hidden_states=cursor.hidden[None].float(), token=token,
        logits=cursor.small_logits.topk(head.config['top_k']).values[None].float()).sigmoid().item())

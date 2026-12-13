"""R2R-inspired inputs, with the existing token-inequality supervision."""
from pathlib import Path
import torch
from torch import nn

FEATURE = 'small_last_hidden_top100_logits_candidate_embedding_v1'
ENTROPY_FEATURE = 'small_last_hidden_top100_logits_candidate_embedding_full_entropy_v1'
FORMAT = 'comb_jellies_r2r_features_disagreement_v1'


def full_vocabulary_entropy(logits):
    """Shannon entropy in nats, before repetition penalty, computed in FP32."""
    logp = logits.float().log_softmax(dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


@torch.inference_mode()
def cursor_features(cursor, top_k=100, include_entropy=False):
    """Same feature ordering and fp16 storage precision as training extraction."""
    logits=cursor.small_logits
    candidate=logits.argmax()
    embedding=cursor.env.small.get_input_embeddings()(candidate)
    parts = [cursor.hidden,logits.topk(top_k,sorted=True).values,embedding]
    if include_entropy:
        parts.append(full_vocabulary_entropy(logits).reshape(1))
    return torch.cat(parts).half()


class R2RDisagreementHead(nn.Module):
    def __init__(self, hidden_dim=1024, top_k=100, projection_dim=256,
                 widths=(1024, 512), include_entropy=False):
        super().__init__()
        self.config = dict(hidden_dim=hidden_dim, top_k=top_k,
                           projection_dim=projection_dim, widths=list(widths))
        self.feature_dims = (hidden_dim, top_k, hidden_dim)
        self.include_entropy = include_entropy
        if include_entropy:
            self.config['include_entropy'] = True
        dimensions = sum(self.feature_dims) + int(include_entropy)
        self.register_buffer('mean', torch.zeros(dimensions))
        self.register_buffer('std', torch.ones(dimensions))
        # Fit-only standardization precedes independent projections; preserve
        # logit scale and margins rather than LayerNorm across sorted logits.
        self.projections = nn.ModuleList(
            nn.Linear(n, projection_dim) for n in self.feature_dims
        ) if projection_dim is not None else nn.ModuleList()
        input_dim = 3*projection_dim if projection_dim is not None else sum(self.feature_dims)
        input_dim += int(include_entropy)
        self.layers = nn.Sequential(nn.LayerNorm(input_dim),
            nn.Linear(input_dim, widths[0]), nn.SiLU(),
            nn.Linear(widths[0], widths[1]), nn.SiLU(), nn.Linear(widths[1], 1))

    def forward(self, x):
        z = (x.float()-self.mean)/self.std.clamp_min(1e-6)
        if self.config['projection_dim'] is None:
            return self.layers(z).squeeze(-1)
        parts = z[..., :sum(self.feature_dims)].split(self.feature_dims, dim=-1)
        projected = [p(v) for p,v in zip(self.projections, parts)]
        if self.include_entropy:
            projected.append(z[..., -1:])
        return self.layers(torch.cat(projected, dim=-1)).squeeze(-1)


def save(path, model, metadata):
    path = Path(path)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    feature = ENTROPY_FEATURE if model.include_entropy else FEATURE
    torch.save(dict(format=FORMAT, feature_version=feature, config=model.config,
                    state_dict=model.state_dict(), metadata=metadata), temp)
    temp.replace(path)


def load(path, device='cpu'):
    data = torch.load(path, map_location='cpu', weights_only=True)
    expected = ENTROPY_FEATURE if data['config'].get('include_entropy') else FEATURE
    if data['format'] != FORMAT or data['feature_version'] != expected:
        raise ValueError('Incompatible disagreement checkpoint feature contract')
    model = R2RDisagreementHead(**data['config'])
    model.load_state_dict(data['state_dict'])
    return model.to(device).eval(), data['metadata']

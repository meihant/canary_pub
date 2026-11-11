"""Opt-in Qwen3 one-token FlashAttention varlen decode prototype.

No padded KV is constructed. Each request owns its DynamicCache; packed
attention sees cumulative sequence boundaries. Prefill/catch-up stay in HF.
Fixed-slot evaluations opt into this executor explicitly.
"""
from types import SimpleNamespace
import torch
from .batching import DecodeBatcher
from .hf_env import fork_cache, shareable_cache


@torch.inference_mode()
def packed_qwen3_decode(model, requests, *, packed_cache_views=False):
    from flash_attn import flash_attn_varlen_func
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    if model.config.model_type != 'qwen3' or model.training:
        raise ValueError('Prototype requires Qwen3 in eval mode')
    if any(layer.self_attn.sliding_window is not None for layer in model.model.layers):
        raise ValueError('Sliding attention is not supported by this prototype')
    if not requests or any(r.ids.shape != (1, 1) or not shareable_cache(r.cache) for r in requests):
        raise ValueError('Require one-token requests with independent DynamicCaches')
    if len({r.kind for r in requests}) != 1:
        raise ValueError('Cannot mix SLM and LLM requests')
    ids = torch.cat([r.ids for r in requests], dim=0)
    if ids.device.type != 'cuda':
        raise ValueError('FlashAttention requires CUDA')
    lengths = [r.cache.get_seq_length() for r in requests]
    caches = [fork_cache(r.cache) for r in requests]
    batch = len(requests)
    positions = torch.tensor(lengths, device=ids.device)[:, None]
    cumulative = [0]
    for n in lengths:
        cumulative.append(cumulative[-1]+n+1)
    cu_q = torch.arange(batch+1, dtype=torch.int32, device=ids.device)
    cu_k = torch.tensor(cumulative, dtype=torch.int32, device=ids.device)
    hidden = model.model.embed_tokens(ids)
    cos, sin = model.model.rotary_emb(hidden, positions)
    for layer in model.model.layers[:model.config.num_hidden_layers]:
        residual = hidden
        normed = layer.input_layernorm(hidden)
        attn = layer.self_attn
        shape = (batch, 1, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(normed).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(shape)).transpose(1, 2)
        v = attn.v_proj(normed).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        keys, values = [], []
        if packed_cache_views:
            # A single allocation/copy per K/V. DynamicLayer replaces its
            # tensors on update; neither forks nor subsequent HF catch-up
            # mutate these shared backing tensors. Only exact DynamicLayers
            # are admitted above. Views can retain the entire packed batch
            # until every row releases it, so measure long-context memory.
            for row, cache in enumerate(caches):
                old = cache.layers[attn.layer_idx]
                keys.extend((old.keys[0].transpose(0, 1), k[row].transpose(0, 1)))
                values.extend((old.values[0].transpose(0, 1), v[row].transpose(0, 1)))
            packed_k = torch.cat(keys, dim=0)
            packed_v = torch.cat(values, dim=0)
            for row, cache in enumerate(caches):
                dest = cache.layers[attn.layer_idx]
                dest.keys = packed_k[cumulative[row]:cumulative[row+1]].transpose(0, 1).unsqueeze(0)
                dest.values = packed_v[cumulative[row]:cumulative[row+1]].transpose(0, 1).unsqueeze(0)
        else:
            for row, cache in enumerate(caches):
                kr, vr = cache.update(k[row:row+1], v[row:row+1], attn.layer_idx)
                keys.append(kr[0].transpose(0, 1))
                values.append(vr[0].transpose(0, 1))
            packed_k = torch.cat(keys, dim=0)
            packed_v = torch.cat(values, dim=0)
        # Every query is the final token of its own KV sequence; all of that
        # sequence is visible. No future positions exist, so causal=False.
        attended = flash_attn_varlen_func(q[:, :, 0, :].contiguous(), packed_k, packed_v,
            cu_q, cu_k, 1, max(lengths)+1, dropout_p=0., softmax_scale=attn.scaling,
            causal=False, deterministic=True)
        hidden = residual + attn.o_proj(attended.reshape(batch, 1, -1).contiguous())
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    hidden = model.model.norm(hidden)
    logits = model.lm_head(hidden)
    return [SimpleNamespace(logits=logits[row:row+1].clone(), past_key_values=cache,
        hidden_states=(hidden[row:row+1].clone(),) if requests[row].kind == 'small' else None)
        for row,cache in enumerate(caches)]


class PackedFlashDecodeBatcher(DecodeBatcher):
    """Explicit opt-in broker; uses packed varlen even for a single decode."""
    def __init__(self, small, large, **kwargs):
        for model in (small, large):
            if model.config._attn_implementation != 'flash_attention_2':
                raise ValueError('Use native FA2 for HF prefill/catch-up before enabling this broker')
        super().__init__(small, large, **kwargs)

    @torch.inference_mode()
    def _execute_raw(self, requests):
        if all(r.ids.shape == (1, 1) and shareable_cache(r.cache) for r in requests):
            self.metrics['forward_calls'] += 1
            self.metrics['forward_rows'] += len(requests)
            self.metrics['max_batch_seen'] = max(self.metrics['max_batch_seen'],len(requests))
            self.metrics['batched_calls'] += int(len(requests)>1)
            return packed_qwen3_decode(self.models[requests[0].kind], requests,
                packed_cache_views=getattr(self, 'packed_cache_views', False))
        return super()._execute_raw(requests)

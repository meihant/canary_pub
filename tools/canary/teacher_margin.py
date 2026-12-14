"""Relative teacher-probability margins at fixed teacher-forced prefixes."""

import torch


def _integer_tensor(value, device, name):
    tensor = torch.as_tensor(value, device=device)
    if tensor.numel() and tensor.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(name + ' must contain integer token IDs or positions')
    return tensor.to(dtype=torch.long)


def relative_margin(logits, small_candidates):
    """Return ``(1 - p_teacher(s) / p_teacher(ell), ell)`` without softmax.

    ``ell`` is the fresh raw-logit argmax, independently for every leading
    index. Candidate IDs must have shape ``logits.shape[:-1]``. Differences
    and expm1 are computed in FP32, including when logits are BF16 or FP16.
    No repetition penalty, temperature, or other logit processing is applied.
    """
    if not isinstance(logits, torch.Tensor) or not torch.is_floating_point(logits):
        raise ValueError('Expected a floating-point logit tensor')
    if logits.ndim < 1 or logits.shape[-1] < 1:
        raise ValueError('Expected a nonempty vocabulary axis')
    candidates = _integer_tensor(small_candidates, logits.device, 'small_candidates')
    if candidates.shape != logits.shape[:-1]:
        raise ValueError('Candidate shape must match the leading logit dimensions')
    if bool(((candidates < 0) | (candidates >= logits.shape[-1])).any()):
        raise ValueError('Small-model candidate is outside the teacher vocabulary')
    values = logits.float()
    largest, large_candidates = values.max(dim=-1)
    chosen = values.gather(-1, candidates.unsqueeze(-1)).squeeze(-1)
    if not bool(torch.isfinite(largest).all() and torch.isfinite(chosen).all()):
        raise ValueError('Teacher maximum and selected logits must be finite')
    # The softmax normalization cancels. Fresh maxima guarantee delta <= 0;
    # negative margins must never be hidden by clamping against cached labels.
    margins = -torch.expm1(chosen - largest)
    return margins, large_candidates


def selected_margins(model, input_ids, positions, small_candidates, chunk_size=256):
    """Extract CPU margins and teacher candidates for selected causal states.

    Position t predicts input_ids[t] from input_ids[:t]. The backbone and KV
    chunking follow dolci_sampling.selected_features; the vocabulary head is
    evaluated only at selected positions and no vocabulary probabilities are
    materialized. Empty selections do not run the model.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Invalid chunk size')
    tokens = _integer_tensor(input_ids, 'cpu', 'input_ids')
    selected = _integer_tensor(positions, 'cpu', 'positions')
    candidates = _integer_tensor(small_candidates, 'cpu', 'small_candidates')
    if tokens.ndim != 1 or not tokens.numel():
        raise ValueError('Expected a nonempty one-dimensional teacher sequence')
    if selected.ndim != 1 or candidates.shape != selected.shape:
        raise ValueError('Positions and small candidates must be matching vectors')
    if bool((tokens < 0).any() or (candidates < 0).any()):
        raise ValueError('Token IDs must be nonnegative')
    if not selected.numel():
        return dict(margins=torch.empty(0, dtype=torch.float32),
                    large_candidates=torch.empty(0, dtype=torch.long))
    if (selected[0].item() < 1 or selected[-1].item() >= len(tokens) or
            bool((selected[1:] <= selected[:-1]).any())):
        raise ValueError('Expected sorted unique causal positions within input_ids')
    positions = selected.tolist()
    device = next(model.parameters()).device
    cache, cursor = None, 0
    margins, teachers = [], []
    with torch.inference_mode():
        for start in range(0, positions[-1], chunk_size):
            stop = min(start + chunk_size, positions[-1])
            out = model.model(tokens[start:stop].unsqueeze(0).to(device),
                              past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            first = cursor
            local = []
            while cursor < len(positions) and positions[cursor] - 1 < stop:
                local.append(positions[cursor] - 1 - start)
                cursor += 1
            if local:
                hidden = out.last_hidden_state[0, local]
                logits = model.get_output_embeddings()(hidden)
                margin, teacher = relative_margin(logits, candidates[first:cursor])
                margins.append(margin.cpu())
                teachers.append(teacher.cpu())
                del logits, hidden, margin, teacher
            del out
    if cursor != len(positions):
        raise RuntimeError('Selected-position coverage is incomplete')
    return dict(margins=torch.cat(margins), large_candidates=torch.cat(teachers))

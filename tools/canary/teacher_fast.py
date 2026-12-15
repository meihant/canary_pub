"""Teacher-only extraction with unchanged official forward and KV chunk boundaries."""
from contextlib import nullcontext
import torch


def extract_teacher(model, input_ids, positions, chunk_size, top_k, candidates):
    if not positions or positions != sorted(set(positions)) or positions[0] < 1 or positions[-1] >= len(input_ids):
        raise ValueError('Invalid causal positions')
    if chunk_size < 1 or candidates.dtype != torch.int64 or candidates.shape != (len(positions),):
        raise ValueError('Invalid chunks or candidates')
    device = model.get_input_embeddings().weight.device
    context = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
    cache, cursor = None, 0
    margins, teachers, finite = [], [], []
    with context, torch.inference_mode():
        ids = torch.tensor([input_ids], device=device)
        small = candidates.to(device)
        vocab = model.get_output_embeddings().weight.shape[0]
        if bool(((small < 0) | (small >= vocab)).any()):
            raise ValueError('Small-model candidate is outside the teacher vocabulary')
        for start in range(0, positions[-1], chunk_size):
            stop = min(start + chunk_size, positions[-1])
            first, local = cursor, []
            while cursor < len(positions) and positions[cursor] - 1 < stop:
                local.append(positions[cursor] - 1 - start)
                cursor += 1
            keep = torch.tensor(local if local else [stop-start-1], device=device)
            output = model(input_ids=ids[:, start:stop], past_key_values=cache,
                           use_cache=True, logits_to_keep=keep,
                           output_hidden_states=False, return_dict=True)
            cache = output.past_key_values
            if local:
                logits = output.logits[0]
                # Casting BF16/FP16 to FP32 preserves ordering and tie breaking.
                # Cast only the two selected logits; subtraction/expm1 stay FP32.
                largest, teacher = logits.max(-1)
                chosen = logits.gather(-1, small[first:cursor, None]).squeeze(-1)
                finite.append(torch.isfinite(largest).all() & torch.isfinite(chosen).all())
                margins.append(-torch.expm1(chosen.float() - largest.float()))
                teachers.append(teacher)
            del output
        if cursor != len(positions):
            raise RuntimeError('Incomplete extraction')
        if not bool(torch.stack(finite).all()):
            raise ValueError('Teacher maximum and selected logits must be finite')
        return dict(candidates=torch.cat(teachers).cpu(), margin=torch.cat(margins).cpu())

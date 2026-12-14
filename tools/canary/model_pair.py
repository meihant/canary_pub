"""Native text encoders and frozen-model extraction for configurable model pairs."""
import torch
from contextlib import nullcontext
from tools.canary.teacher_margin import relative_margin


def encode(tokenizer, messages, family, context):
    """Preserve supplied assistant text; mask headers, user turns and separators."""
    from tools.canary.native_sampling import encode_conversation
    if family == 'qwen3':
        return encode_conversation(tokenizer, messages, context)
    if family != 'gemma3':
        raise ValueError('Supported families: qwen3, gemma3')
    # Gemma folds an initial system turn into the first user turn. Match the
    # official template, but segment assistant content to retain exact masks.
    messages = [dict(m) for m in messages]
    if messages and messages[0]['role'] == 'system':
        system = messages.pop(0)['content']
        if not messages or messages[0]['role'] != 'user':
            raise ValueError('System must precede a user')
        messages[0]['content'] = system + '\n\n' + messages[0]['content']
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    text = tokenizer.bos_token
    spans = []
    for index, message in enumerate(messages):
        expected = 'user' if index % 2 == 0 else 'assistant'
        if message['role'] != expected or not isinstance(message['content'], str):
            raise ValueError('Gemma requires alternating text user/assistant turns')
        role = 'model' if expected == 'assistant' else 'user'
        text += '<start_of_turn>' + role + '\n'
        start = len(text)
        text += message['content'].strip() + '<end_of_turn>'
        if expected == 'assistant':
            spans.append(dict(turn=index, start=start, stop=len(text)))
        text += '\n'
    if text != rendered:
        raise ValueError('Gemma assistant spans differ from the native chat template')
    # SentencePiece can merge tokens across text segment boundaries. Tokenize the
    # complete native rendering once, then map assistant character spans to tokens.
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    reference = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
    if ids != reference:
        raise ValueError('Gemma full encoding differs from the native chat template')
    token_spans = []
    positions = []
    for span in spans:
        selected = [i for i,(start,stop) in enumerate(encoded['offset_mapping'])
                    if i >= 1 and stop > span['start'] and start < span['stop'] and stop > start]
        if selected:
            token_spans.append(dict(turn=span['turn'],start=selected[0],stop=min(selected[-1]+1,context)))
            positions.extend(i for i in selected if i < context)
    return ids[:context], positions, dict(original_tokens=len(ids), truncated=len(ids)>context, assistant_spans=token_spans)


def load_model(path, revision, device):
    """Load either a text LM or Gemma's text-capable multimodal wrapper."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    config = AutoConfig.from_pretrained(path, revision=revision)
    cls = AutoModelForImageTextToText if config.model_type == 'gemma3' else AutoModelForCausalLM
    return cls.from_pretrained(path, revision=revision, torch_dtype=torch.bfloat16,
                               attn_implementation='sdpa').to(device).eval().requires_grad_(False)


def extract_states(model, input_ids, positions, chunk_size, top_k, candidates=None):
    """Use the official LM forward, including Gemma logit softcapping, at causal states."""
    if not positions or positions != sorted(set(positions)) or positions[0]<1 or positions[-1]>=len(input_ids):
        raise ValueError('Invalid causal positions')
    device = model.get_input_embeddings().weight.device
    cache = None
    cursor = 0
    features, tokens, margins = [], [], []
    # Triton kernels may use the current CUDA device when launching. Keep it
    # aligned with the model, including when the teacher runs on cuda:1.
    context = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
    with context, torch.inference_mode():
        for start in range(0, positions[-1], chunk_size):
            stop = min(start + chunk_size, positions[-1])
            first = cursor
            local = []
            while cursor<len(positions) and positions[cursor]-1<stop:
                local.append(positions[cursor]-1-start)
                cursor += 1
            # Always request one logit on context-only chunks, avoiding a full
            # chunk-by-vocabulary tensor. It is discarded for masked positions.
            keep = torch.tensor(local if local else [stop-start-1], device=device)
            output = model(input_ids=torch.tensor([input_ids[start:stop]],device=device),
                           past_key_values=cache, use_cache=True, logits_to_keep=keep,
                           output_hidden_states=candidates is None, return_dict=True)
            cache = output.past_key_values
            if local:
                logits = output.logits[0]
                token = logits.argmax(-1)
                tokens.append(token.cpu())
                if candidates is None:
                    hidden = output.hidden_states[-1][0, local]
                    values = torch.cat([hidden, logits.topk(top_k,sorted=True).values,
                                        model.get_input_embeddings()(token)], -1)
                    features.append(values.cpu().half())
                else:
                    margin, teacher = relative_margin(logits, candidates[first:cursor])
                    margins.append(margin.cpu())
            del output
    if cursor != len(positions):
        raise RuntimeError('Incomplete extraction')
    result = dict(candidates=torch.cat(tokens))
    result['features' if candidates is None else 'margin'] = torch.cat(features if candidates is None else margins)
    return result

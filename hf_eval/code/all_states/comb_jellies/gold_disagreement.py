"""Causal disagreement supervision on supplied reference-answer prefixes."""


def encode_thinking_reference(tokenizer, messages, answer, context_window=16384):
    """Keep a supplied thinking trace verbatim, on the native Qwen3 prefix."""
    if not messages or messages[-1]['role']!='user':
        raise ValueError('Reference context must end with a user turn')
    if any(m['role'] not in ('system','user','assistant') for m in messages):
        raise ValueError('Unsupported reference role')
    if (not answer.lstrip().startswith('<think>') or answer.count('<think>')!=1
            or answer.count('</think>')!=1):
        raise ValueError('Expected one complete supplied thinking trace')
    reasoning, final = answer.split('</think>')
    if not reasoning.split('<think>',1)[1].strip() or not final.strip():
        raise ValueError('Empty thinking or final answer')
    text = tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    if not text.endswith('<|im_start|>assistant\n'):
        raise ValueError('Unexpected Qwen3 generation template for supplied thinking')
    prefix = tokenizer.encode(text, add_special_tokens=False)
    tokens = tokenizer.encode(answer, add_special_tokens=False)+[tokenizer.eos_token_id]
    if len(prefix)+len(tokens)>context_window:
        raise ValueError('Full thinking response exceeds context; no truncation allowed')
    return prefix, tokens, False


def encode_reference(tokenizer, problem, answer, context_window=16384):
    # These corpora contain reference answers, not Qwen thinking traces. End the
    # empty thinking section explicitly; never manufacture a chain of thought.
    template = tokenizer.apply_chat_template([{'role':'user', 'content':problem}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if template.endswith('<|im_start|>assistant\n'):
        template += '<think>\n\n</think>\n\n'
    elif template.endswith('<think>\n'):
        template += '\n</think>\n\n'
    else:
        raise ValueError('Unexpected Qwen3 assistant generation template')
    prefix = tokenizer.encode(template, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    remaining = context_window-len(prefix)
    if remaining <= 0:
        raise ValueError('Reference prompt exhausts context')
    return prefix, answer_ids[:remaining], len(answer_ids)>remaining


def prefix_candidates(model, prompt, tokens, device='cuda', chunk_size=128):
    """Position t predicts after prompt+gold[:t], without seeing gold[t]."""
    import torch
    cache = None; candidates = []
    with torch.inference_mode():
        # Chunk long contexts too, to bound the prefill activation memory.
        for start in range(0, len(prompt)-1, chunk_size):
            part = prompt[:-1][start:start+chunk_size]
            out = model(torch.tensor([part], device=device), past_key_values=cache,
                use_cache=True, logits_to_keep=1)
            cache = out.past_key_values; del out
        teacher = [prompt[-1]]+tokens[:-1]
        for start in range(0, len(teacher), chunk_size):
            ids = torch.tensor([teacher[start:start+chunk_size]], device=device)
            out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=ids.shape[1])
            cache = out.past_key_values
            candidates.append(out.logits[0].argmax(-1).cpu()); del out
    return torch.cat(candidates)


def reference_features(model, prompt, tokens, device='cuda', chunk_size=128, top_k=100):
    import torch
    cache = None; features = []; candidates = []
    with torch.inference_mode():
        for start in range(0, len(prompt)-1, chunk_size):
            out = model(torch.tensor([prompt[:-1][start:start+chunk_size]], device=device),
                past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values; del out
        teacher = [prompt[-1]]+tokens[:-1]
        for start in range(0, len(teacher), chunk_size):
            ids = torch.tensor([teacher[start:start+chunk_size]], device=device)
            out = model(ids, past_key_values=cache, use_cache=True,
                output_hidden_states=True, logits_to_keep=ids.shape[1])
            cache = out.past_key_values; candidate = out.logits[0].argmax(-1)
            z = torch.cat([out.hidden_states[-1][0],
                out.logits[0].topk(top_k, dim=-1, sorted=True).values,
                model.get_input_embeddings()(candidate)], dim=-1)
            features.append(z.to(device='cpu', dtype=torch.float16))
            candidates.append(candidate.cpu()); del out
    return torch.cat(features), torch.cat(candidates)

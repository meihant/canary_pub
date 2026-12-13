"""Create fixed development references from user-supplied question JSONL.

Each row needs id and domain. Supply problem for greedy SLM generation, or
messages to retain an existing teacher answer. No dataset is bundled.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--small', required=True)
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.small, local_files_only=not args.allow_download)
    model, seen = None, set()
    with args.input.open() as source, args.output.open('w') as destination:
        for line in source:
            row = json.loads(line)
            if row['id'] in seen:
                raise ValueError('Development IDs must be unique')
            seen.add(row['id'])
            if row['domain'] not in ['math', 'code', 'if', 'qa', 'safety']:
                raise ValueError('Unsupported development domain')
            if 'messages' not in row:
                text = tokenizer.apply_chat_template([dict(role='user', content=row['problem'])],
                        tokenize=False, add_generation_prompt=True, enable_thinking=True)
                prefix = tokenizer.encode(text, add_special_tokens=False)
                if len(prefix) >= 32768:
                    raise ValueError('Development prompt exceeds the context window')
                if model is None:
                    model = AutoModelForCausalLM.from_pretrained(args.small, torch_dtype=torch.bfloat16,
                            attn_implementation='sdpa', local_files_only=not args.allow_download).cuda().eval()
                with torch.inference_mode():
                    result = model.generate(torch.tensor([prefix], device='cuda'), do_sample=False,
                             repetition_penalty=1.1, max_new_tokens=32768-len(prefix),
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
                row['output_token_ids'] = result[0, len(prefix):].tolist()
            destination.write(json.dumps(row, ensure_ascii=True) + '\n')
            destination.flush()


if __name__ == '__main__':
    main()

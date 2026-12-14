"""Scan every original SLM output token with vLLM; retain every top-1 mismatch.

Greedy, thinking enabled, 32,768 total tokens, generated-only repetition penalty
1.1. No top-k or semantic prefilter. See ../README.md for the input contract.
"""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import time

CONTEXT = 32768
PENALTY = 1.1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def freeze(path, value):
    if Path(path).exists():
        if json.loads(Path(path).read_text()) != value:
            raise ValueError('Resume configuration changed: ' + str(path))
    else:
        atomic_json(path, value)


def questions(path, shard_index=0, num_shards=1):
    if not 0 <= shard_index < num_shards:
        raise ValueError('Invalid shard specification')
    result, seen = [], set()
    for item in read_rows(path):
        qid = item.get('question_id', item.get('id'))
        if not isinstance(qid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', qid) or qid in seen:
            raise ValueError('Use unique, path-safe question IDs')
        seen.add(qid)
        if int(hashlib.sha256(qid.encode()).hexdigest()[:16], 16) % num_shards == shard_index:
            item = dict(item, question_id=qid)
            if 'question' not in item:
                item['question'] = item['problem']
            ids = item['original_slm']['output_token_ids']
            if not ids or not all(type(t) is int and t >= 0 for t in ids):
                raise ValueError('Preserved SLM output token IDs are required')
            result.append(item)
    return result


def prompt_ids(tokenizer, question):
    rendered = tokenizer.apply_chat_template([dict(role='user', content=question['question'])],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt = tokenizer.encode(rendered, add_special_tokens=False)
    if question.get('prompt_token_ids') is not None and prompt != question['prompt_token_ids']:
        raise ValueError('Tokenizer/chat template differs from the saved original prompt')
    expected = question['original_slm'].get('input_token_ids_sha256')
    if expected and hashlib.sha256(json.dumps(prompt).encode()).hexdigest() != expected:
        raise ValueError('Prompt hash differs from the original generation')
    if len(prompt) + len(question['original_slm']['output_token_ids']) > CONTEXT:
        raise ValueError('Original prompt and response exceed the context window')
    return prompt


def penalty_class():
    """The production vLLM v1 processor; prompt tokens are never penalized."""
    import torch
    from vllm.v1.sample.logits_processor.interface import LogitsProcessor, MoveDirectionality

    class SeededGeneratedPenalty(LogitsProcessor):
        def __init__(self, vllm_config, device, is_pin_memory):
            self.device = device
            self.mask = torch.zeros((vllm_config.scheduler_config.max_num_seqs,
                vllm_config.model_config.get_vocab_size()), device=device, dtype=torch.bool)
            self.states = {}

        def is_argmax_invariant(self):
            return False

        def update_state(self, update):
            if update is not None:
                for i in update.removed:
                    self.states.pop(i, None)
                    self.mask[i].zero_()
                for i, params, prompt, output in update.added:
                    if params.repetition_penalty != 1.0:
                        raise ValueError('Do not double-apply repetition penalty')
                    seed = (params.extra_args or {}).get('generated_prefix_token_ids', [])
                    if not isinstance(seed, list) or not all(type(t) is int and 0 <= t < self.mask.shape[1] for t in seed):
                        raise ValueError('Invalid generated prefix')
                    if seed and list(prompt[-len(seed):]) != seed:
                        raise ValueError('Generated prefix must equal the actual prompt suffix')
                    self.mask[i].zero_()
                    if seed:
                        self.mask[i, torch.tensor(seed, device=self.device)] = True
                    self.states[i] = [output, 0]
                for a, b, direction in update.moved:
                    state_a, state_b = self.states.pop(a, None), self.states.pop(b, None)
                    mask_a, mask_b = self.mask[a].clone(), self.mask[b].clone()
                    self.mask[a].zero_()
                    self.mask[b].copy_(mask_a)
                    if state_a is not None:
                        self.states[b] = state_a
                    if direction == MoveDirectionality.SWAP:
                        self.mask[a].copy_(mask_b)
                        if state_b is not None:
                            self.states[a] = state_b
            rows, tokens = [], []
            for i, state in self.states.items():
                output, processed = state
                if len(output) < processed:
                    raise ValueError('Generated output shrank unexpectedly')
                new = output[processed:]
                rows.extend([i] * len(new))
                tokens.extend(new)
                state[1] = len(output)
            if rows:
                self.mask[torch.tensor(rows, device=self.device), torch.tensor(tokens, device=self.device)] = True

        def apply(self, logits):
            mask = self.mask[:logits.shape[0], :logits.shape[1]]
            return torch.where(mask, torch.where(logits < 0, logits * PENALTY, logits / PENALTY), logits)

    return SeededGeneratedPenalty


def engine(model, batch, revision=None, scanning=False, tensor_parallel_size=1):
    from vllm import LLM
    config = dict(model=model, revision=revision, dtype='bfloat16', max_model_len=CONTEXT,
        max_num_seqs=batch, max_num_batched_tokens=8192, gpu_memory_utilization=.88,
        enforce_eager=False, enable_prefix_caching=True, enable_chunked_prefill=True,
        async_scheduling=False, generation_config='vllm', seed=42,
        tensor_parallel_size=tensor_parallel_size, logits_processors=[penalty_class()],
        compilation_config=dict(cudagraph_capture_sizes=[n for n in [1,2,4,8,16,32,64,128,256,512] if n<=batch],
                                max_cudagraph_capture_size=batch))
    if scanning:
        config.update(logprobs_mode='processed_logprobs', max_logprobs=5)
    return LLM(**config)


def top_five(logprobs, chosen):
    ids = sorted(logprobs, key=lambda k: (-logprobs[k].logprob, logprobs[k].rank or 0, k))[:5]
    if len(ids) != 5 or chosen not in logprobs or not all(math.isfinite(v.logprob) for v in logprobs.values()):
        raise ValueError('Invalid processed log-probabilities')
    gap = logprobs[ids[0]].logprob - logprobs[chosen].logprob
    if gap > 1e-6:
        raise ValueError('Generated token is not an argmax')
    return ids, gap


def provenance(model, revision, tokenizer):
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model, revision=revision)
    versions = {name: importlib.metadata.version(name) for name in ['vllm', 'torch', 'transformers']}
    return dict(model=model, requested_revision=revision, resolved_revision=getattr(config, '_commit_hash', None),
        model_config_sha256=digest(config.to_dict()), tokenizer_vocab_sha256=digest(tokenizer.get_vocab()),
        versions=versions, context=CONTEXT, repetition_penalty=PENALTY,
        penalty_scope='generated_tokens_only', temperature=0, thinking=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slm', default='Qwen/Qwen3-0.6B')
    parser.add_argument('--llm', default='Qwen/Qwen3-8B')
    parser.add_argument('--slm-revision')
    parser.add_argument('--llm-revision')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    selected = questions(args.questions, args.shard_index, args.num_shards)
    tokenizer = AutoTokenizer.from_pretrained(args.llm, revision=args.llm_revision)
    other = AutoTokenizer.from_pretrained(args.slm, revision=args.slm_revision)
    if tokenizer.get_vocab() != other.get_vocab() or tokenizer.all_special_ids != other.all_special_ids:
        raise ValueError('SLM and LLM token vocabularies must be identical')
    identity = dict(provenance=provenance(args.llm, args.llm_revision, tokenizer), batch=args.batch,
        source_sha256=hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shard_index=args.shard_index, num_shards=args.num_shards, tensor_parallel_size=args.tensor_parallel_size)
    freeze(args.output / ('scan-rank-%d.json' % args.shard_index), identity)
    pending = []
    for q in selected:
        prompt = prompt_ids(tokenizer, q)
        if prompt != prompt_ids(other, q):
            raise ValueError('Model chat templates differ')
        folder = args.output / q['question_id']
        freeze(folder / 'source_identity.json', dict(question_sha256=digest(q), scan_identity=digest(identity)))
        if not (folder / 'complete.json').exists():
            pending.append((q, prompt, folder))
    if not pending:
        return
    llm = engine(args.llm, args.batch, args.llm_revision, True, args.tensor_parallel_size)
    for q, prompt, folder in pending:
        started = time.monotonic()
        ids = q['original_slm']['output_token_ids']
        saved = []
        for path in sorted(folder.glob('scan-*.json')):
            saved.extend(json.loads(path.read_text()))
        if [r['position'] for r in saved] != list(range(len(saved))):
            raise ValueError('Noncontiguous saved scan')
        for offset in range(len(saved), len(ids), args.batch):
            positions = list(range(offset, min(offset + args.batch, len(ids))))
            params = [SamplingParams(temperature=0, top_p=1, top_k=-1, repetition_penalty=1,
                max_tokens=1, logprobs=5, seed=42, detokenize=False,
                extra_args={'generated_prefix_token_ids': ids[:p]}) for p in positions]
            outputs = llm.generate([dict(prompt_token_ids=prompt + ids[:p]) for p in positions], params, use_tqdm=False)
            if len(outputs) != len(positions):
                raise ValueError('Incomplete scan batch')
            rows = []
            for p, result in zip(positions, outputs):
                if result.prompt_token_ids != prompt + ids[:p] or len(result.outputs[0].token_ids) != 1:
                    raise ValueError('Prefix or one-token generation mismatch')
                output = result.outputs[0]
                chosen = output.token_ids[0]
                top, gap = top_five(output.logprobs[0], chosen)
                rows.append(dict(position=p, slm_token=ids[p], llm_token=chosen,
                    slm_text=tokenizer.decode([ids[p]]), llm_text=tokenizer.decode([chosen]),
                    top5_ids=top, top5_logprobs=[output.logprobs[0][t].logprob for t in top],
                    in_top3=ids[p] in top[:3], in_top5=ids[p] in top, chosen_vs_max_logprob_gap=gap))
            atomic_json(folder / ('scan-%06d.json' % offset), rows)
            saved.extend(rows)
        disagreements = [r for r in saved if r['slm_token'] != r['llm_token']]
        atomic_json(folder / 'disagreements.json', disagreements)
        atomic_json(folder / 'complete.json', dict(positions=len(saved), disagreements=len(disagreements),
            question_sha256=digest(q), disagreement_sha256=digest(disagreements), seconds=time.monotonic()-started))
        print('SCANNED', q['question_id'], len(saved), len(disagreements), flush=True)


if __name__ == '__main__':
    main()

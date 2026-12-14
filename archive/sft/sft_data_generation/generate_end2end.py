"""Replace one disagreement token, finish with the SLM, grade, and export R2R data.

The run command keeps generation and grading in one sequential workflow. It
does not regenerate original answers. See ../README.md for commands and schemas.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from find_disagreements import CONTEXT, atomic_json, digest, engine, freeze, prompt_ids, provenance, questions, read_rows


def source_points(args):
    selected = questions(args.questions, args.shard_index, args.num_shards)
    points = {}
    for q in selected:
        qid = q['question_id']
        folder = args.scan / qid
        summary = json.loads((folder / 'complete.json').read_text())
        rows = json.loads((folder / 'disagreements.json').read_text())
        if (summary['question_sha256'] != digest(q) or summary['disagreement_sha256'] != digest(rows)
                or summary['positions'] != len(q['original_slm']['output_token_ids'])):
            raise ValueError('Scan is incomplete or belongs to a different original trace')
        positions = [r['position'] for r in rows]
        if positions != sorted(set(positions)):
            raise ValueError('Disagreement positions must be sorted and unique')
        for row in rows:
            if q['original_slm']['output_token_ids'][row['position']] != row['slm_token'] or row['slm_token'] == row['llm_token']:
                raise ValueError('Invalid disagreement')
        points[qid] = rows
    return selected, points


def rank_dir(args):
    return args.output / ('rank-%d' % args.shard_index)


def generate(args):
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    selected, points = source_points(args)
    tokenizer = AutoTokenizer.from_pretrained(args.slm, revision=args.slm_revision)
    generation_config = GenerationConfig.from_pretrained(args.slm, revision=args.slm_revision)
    stops = generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.discard(None)
    if tokenizer.eos_token_id is not None:
        stops.add(tokenizer.eos_token_id)
    sources = {q['question_id']: dict(source=q, prompt=prompt_ids(tokenizer, q)) for q in selected}
    work = rank_dir(args)
    identity = dict(provenance=provenance(args.slm, args.slm_revision, tokenizer), batch=args.batch,
        tensor_parallel_size=args.tensor_parallel_size, questions_sha256=digest(selected),
        disagreements_sha256=digest(points), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scanner_sha256=hashlib.sha256(Path(__file__).with_name('find_disagreements.py').read_bytes()).hexdigest(),
        shard_index=args.shard_index, num_shards=args.num_shards)
    freeze(work / 'generation_identity.json', identity)
    dest = work / 'rollouts'
    dest.mkdir(parents=True, exist_ok=True)
    expected = {qid + ':' + str(r['position']): dict(r, request_id=qid + ':' + str(r['position']), question_id=qid)
                for qid, rows in points.items() for r in rows}
    done = set()
    for path in sorted(dest.glob('*.jsonl.gz')):
        for row in read_rows(path):
            rid = row['request_id']
            if rid in done or rid not in expected or row['continuation_sha256'] != digest(row['continuation_token_ids']):
                raise ValueError('Invalid saved continuation')
            for key in ['position', 'slm_token', 'llm_token']:
                if row[key] != expected[rid][key]:
                    raise ValueError('Saved continuation has a different intervention')
            src = sources[row['question_id']]
            seed = src['source']['original_slm']['output_token_ids'][:row['position']] + [row['llm_token']]
            if (row['source_sha256'] != digest(src['source']) or row['prefix_sha256'] != digest(src['prompt'] + seed)
                    or row['full_response'] != tokenizer.decode(seed + row['continuation_token_ids'], skip_special_tokens=False)):
                raise ValueError('Saved response differs from the recorded prefix or token IDs')
            done.add(rid)
    pending = iter([r for rid, r in expected.items() if rid not in done])
    if len(done) == len(expected):
        atomic_json(work / 'generation_complete.json', dict(records=len(done), complete=True))
        return
    llm = engine(args.slm, args.batch, args.slm_revision, tensor_parallel_size=args.tensor_parallel_size)
    eng = llm.llm_engine
    active, buffer = {}, []
    chunk_no = len(list(dest.glob('*.jsonl.gz')))
    started = last_flush = last_report = time.monotonic()
    new_tokens = 0

    def flush():
        nonlocal buffer, chunk_no, last_flush
        if buffer:
            path = dest / ('chunk-%06d.jsonl.gz' % chunk_no)
            if path.exists():
                raise FileExistsError(path)
            tmp = path.with_suffix('.tmp')
            with gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=3) as stream:
                for row in buffer:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            tmp.replace(path)
            chunk_no += 1
            buffer = []
        last_flush = time.monotonic()

    def finish(row, continuation, reason, stop_reason):
        nonlocal new_tokens
        src = sources[row['question_id']]
        q = src['source']
        seed = q['original_slm']['output_token_ids'][:row['position']] + [row['llm_token']]
        if len(src['prompt']) + len(seed) + len(continuation) > CONTEXT:
            raise ValueError('Continuation exceeds total context')
        buffer.append(dict(row, domain=q.get('domain'), continuation_token_ids=continuation,
            continuation_tokens=len(continuation), finish_reason=reason, stop_reason=stop_reason,
            full_response=tokenizer.decode(seed + continuation, skip_special_tokens=False),
            continuation_sha256=digest(continuation), prefix_sha256=digest(src['prompt'] + seed),
            source_sha256=digest(q)))
        done.add(row['request_id'])
        new_tokens += len(continuation)

    def fill():
        while len(active) < 2 * args.batch:
            row = next(pending, None)
            if row is None:
                break
            src = sources[row['question_id']]
            seed = src['source']['original_slm']['output_token_ids'][:row['position']] + [row['llm_token']]
            budget = CONTEXT - len(src['prompt']) - len(seed)
            if budget < 0:
                raise ValueError('Intervention prefix exceeds total context')
            if row['llm_token'] in stops:
                finish(row, [], 'stop', row['llm_token'])
            elif budget == 0:
                finish(row, [], 'length', None)
            else:
                params = SamplingParams(temperature=0, top_p=1, top_k=-1, repetition_penalty=1,
                    max_tokens=budget, stop_token_ids=sorted(stops), seed=42, detokenize=False,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                    extra_args={'generated_prefix_token_ids': seed})
                eng.add_request(row['request_id'], dict(prompt_token_ids=src['prompt'] + seed), params)
                active[row['request_id']] = row
            if len(buffer) >= 64:
                flush()
    fill()
    while eng.has_unfinished_requests():
        for result in eng.step():
            if result.finished:
                row = active.pop(result.request_id)
                if result.prompt_token_ids[-1] != row['llm_token']:
                    raise ValueError('LLM intervention token changed')
                output = result.outputs[0]
                finish(row, list(output.token_ids), output.finish_reason, output.stop_reason)
        fill()
        if len(buffer) >= 64 or time.monotonic() - last_flush > 60:
            flush()
        if time.monotonic() - last_report > 30:
            atomic_json(work / 'progress.json', dict(completed=len(done), total=len(expected),
                new_tokens=new_tokens, seconds=time.monotonic()-started, active=len(active)))
            print('ROLLOUT_PROGRESS', len(done), len(expected), new_tokens, flush=True)
            last_report = time.monotonic()
    flush()
    if set(done) != set(expected) or active:
        raise ValueError('Incomplete continuation coverage')
    atomic_json(work / 'generation_complete.json', dict(complete=True, records=len(done),
        new_tokens=new_tokens, seconds=time.monotonic()-started,
        timing_scope='engine initialization, scheduling, prefill, decode and output saving'))


def feature_rows(model, sequence, absolute_targets, chunk_size=128):
    """Causal BF16 replay; raw logits/candidate, matching the parent router contract."""
    import torch
    if not absolute_targets:
        return
    cache, cursor = None, 0
    with torch.inference_mode():
        for start in range(0, absolute_targets[-1], chunk_size):
            stop = min(start + chunk_size, absolute_targets[-1])
            output = model.model(torch.tensor([sequence[start:stop]], device=model.device),
                                 past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            local = []
            while cursor < len(absolute_targets) and absolute_targets[cursor] - 1 < stop:
                local.append(absolute_targets[cursor] - 1 - start)
                cursor += 1
            if local:
                hidden = output.last_hidden_state[0, local]
                logits = model.get_output_embeddings()(hidden)
                values, indices = logits.topk(100, dim=-1, sorted=True)
                candidates = logits.argmax(-1)
                for h, z, idx, token in zip(hidden.half().cpu(), values.half().cpu(), indices.cpu(), candidates.cpu()):
                    yield dict(small_last_hidden_states=h.float().tolist(), small_logits=z.float().tolist(),
                               small_indices=idx.tolist(), small_token=int(token))
                del hidden, logits, values, indices, candidates
            del output
    if cursor != len(absolute_targets):
        raise ValueError('Incomplete feature replay')


def export_r2r(args):
    import torch
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.r2r_output is None:
        raise ValueError('--r2r-output is required for export-r2r')
    selected, points = source_points(args)
    labels = {}
    for path in sorted((rank_dir(args) / 'grades').glob('*.jsonl.gz')):
        for row in read_rows(path):
            if row['request_id'] in labels:
                raise ValueError('Duplicate graded intervention')
            labels[row['request_id']] = row
    expected = {qid + ':' + str(p['position']) for qid, rows in points.items() for p in rows}
    if set(labels) != expected:
        raise ValueError('Export requires labels for every disagreement')
    schema = pq.ParquetFile(args.schema_template).schema_arrow
    if schema.names != ['token_id','data_id','divergent','small_token','real_token','small_logits',
                        'small_indices','small_last_hidden_states','mismatch','mask']:
        raise ValueError('Not the official ten-column R2R schema')
    args.r2r_output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.slm, revision=args.slm_revision)
    freeze(args.r2r_output / ('export-rank-%d.json' % args.shard_index), dict(
        questions_sha256=digest(selected), points_sha256=digest(points), labels_sha256=digest(labels),
        provenance=provenance(args.slm, args.slm_revision, tokenizer), feature_chunk_size=128,
        attention='sdpa', script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    model = AutoModelForCausalLM.from_pretrained(args.slm, revision=args.slm_revision,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(args.device).eval()
    data_ids = set()
    for q in selected:
        qid = q['question_id']
        data_id = q.get('data_id')
        if data_id is None:
            data_id = int(hashlib.sha256(qid.encode()).hexdigest()[:15], 16)
        if type(data_id) is not int or data_id in data_ids:
            raise ValueError('data_id must be a unique integer')
        data_ids.add(data_id)
        prompt = prompt_ids(tokenizer, q)
        sequence = prompt + q['original_slm']['output_token_ids']
        positions = [len(prompt) + p['position'] for p in points[qid]]
        rows, metadata = [], []
        features = feature_rows(model, sequence, positions)
        for point, target, feature in zip(points[qid], positions, features):
            rid = qid + ':' + str(point['position'])
            label = labels[rid]
            rows.append(dict(feature, token_id=target-1, data_id=data_id,
                real_token=sequence[target-1], divergent=int(label['outcome_class']=='correct'), mismatch=1, mask=1))
            metadata.append(dict(question_id=qid, request_id=rid, data_id=data_id, token_id=target-1,
                output_position=point['position'], recorded_slm_token=point['slm_token'],
                intervening_llm_token=point['llm_token'], raw_slm_candidate=feature['small_token'],
                outcome_class=label['outcome_class'], useful_label=label['useful_label']))
        if len(rows) != len(points[qid]):
            raise ValueError('Missing feature rows')
        for part, offset in enumerate(range(0, len(rows), 2000)):
            table = pa.Table.from_pylist(rows[offset:offset+2000], schema=schema)
            destination = args.r2r_output / 'data' / ('train-' + qid + '-%05d.parquet' % part)
            if destination.exists():
                if not pq.read_table(destination).equals(table):
                    raise ValueError('Previously exported features changed')
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                tmp = destination.with_suffix('.tmp')
                pq.write_table(table, tmp, compression='zstd', row_group_size=512)
                if tmp.stat().st_size >= 25 * 1024 * 1024:
                    raise ValueError('Feature shard exceeds the publication limit; use a smaller row shard')
                tmp.replace(destination)
        atomic_json(args.r2r_output / 'metadata' / (qid + '.json'), dict(question=q, interventions=metadata))
        print('EXPORTED_R2R', qid, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'generate', 'export-r2r'])
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verifiers', type=Path)
    parser.add_argument('--slm', default='Qwen/Qwen3-0.6B')
    parser.add_argument('--slm-revision')
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--r2r-output', type=Path)
    parser.add_argument('--schema-template', type=Path, default=Path(__file__).resolve().parents[1] / 'sft_data/bespoken-e2e-60/data/train-00000-of-00060.parquet')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 1:
        parser.error('batch and workers must be positive')
    if args.stage == 'generate':
        generate(args)
    elif args.stage == 'export-r2r':
        export_r2r(args)
    else:
        import grade_rules
        selected, _ = source_points(args)
        all_questions, all_verifiers = grade_rules.load_inputs(args.questions, args.verifiers)
        selected_questions = {q['question_id']: all_questions[q['question_id']] for q in selected}
        selected_verifiers = {k: all_verifiers[k] for k in selected_questions}
        grade_rules.check_baselines(selected_questions, selected_verifiers, rank_dir(args) / 'baselines.json')
        subprocess.run([sys.executable, str(Path(__file__).resolve()), 'generate', *sys.argv[2:]], check=True)
        grade_rules.grade_directory(selected_questions, selected_verifiers,
            rank_dir(args) / 'rollouts', rank_dir(args) / 'grades', args.workers)
        if args.r2r_output:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), 'export-r2r', *sys.argv[2:]], check=True)
        atomic_json(rank_dir(args) / 'complete.json', dict(complete=True, r2r_exported=args.r2r_output is not None))


if __name__ == '__main__':
    main()

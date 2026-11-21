"""Prepare a rule-verifiable pool, then retain SLM-wrong / LLM-correct pairs.

This is the upstream stage of ../find_disagreements.py. Grading is delegated
directly to ../grade_rules.py; this module contains no answer-scoring rules.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT))
import grade_rules as rules
from find_disagreements import CONTEXT, atomic_json, digest, engine, freeze, provenance, read_rows


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_rows(path, rows):
    """Atomic, reproducible gzip output for restartable publication artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    count = 0
    with tmp.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=3) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False) + '\n').encode())
                count += 1
    tmp.replace(path)
    return dict(rows=count, sha256=sha(path))


def code_identity():
    return dict(policy=rules.POLICY_VERSION, grader_sha256=sha(rules.__file__),
                decoder_sha256=sha(PARENT / 'find_disagreements.py'), script_sha256=sha(__file__))


def source_files(path):
    path = Path(path)
    files = sorted(p for p in path.rglob('*') if p.is_file() and
                   (p.suffix in ('.parquet', '.jsonl') or p.name.endswith('.jsonl.gz'))) if path.is_dir() else [path]
    if not files or any(not p.is_file() for p in files):
        raise ValueError('Input must contain JSONL, gzipped JSONL, or Parquet files')
    return files


def source_rows(path):
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, use_threads=False):
            yield from batch.to_pylist()
    else:
        yield from read_rows(path)


def normalize(raw, index, source):
    q = dict(raw)
    if 'question' not in q:
        q['question'] = q.get('problem')
    if not q.get('question'):
        turns = q.get('conversations', q.get('messages', []))
        roles = [t.get('role', t.get('from')) for t in turns]
        if len(turns) != 2 or roles[0] not in ('user', 'human') or roles[1] not in ('assistant', 'gpt'):
            raise ValueError('Expected one user question and one source reference response')
        q['question'] = turns[0].get('content', turns[0].get('value'))
        q['source_response'] = turns[1].get('content', turns[1].get('value'))
    qid = q.get('question_id', q.get('id', 'source-%05d' % index))
    if not isinstance(qid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', qid):
        raise ValueError('Use unique, path-safe string question IDs')
    q.update(question_id=qid, data_id=index, source=source)
    # Source system instructions/reference traces are provenance, never an
    # assistant prefix. All new answers use the same question-only chat template.
    for key in ['conversations', 'messages', 'original_slm', 'original_llm', 'slm', 'llm']:
        q.pop(key, None)
    return q


def prepare(args):
    paths = source_files(args.input)
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError('Keep the work directory outside the input dataset tree')
    supplied = json.loads(args.verifiers.read_text()) if args.verifiers else {}
    supplied = supplied.get('verifiers', supplied)
    hashes = {str(p): sha(p) for p in paths}
    identity = dict(sources=hashes, verifiers_sha256=digest(supplied),
                    source_repo=args.source_repo, source_revision=args.source_revision, **code_identity())
    dest = args.output / 'prepared'
    freeze(dest / 'identity.json', identity)
    if (dest / 'complete.json').exists():
        verify_manifest(dest)
        return
    accepted, rejected, seen = [], [], set()
    count = 0
    for path in paths:
        for row_index, raw in enumerate(source_rows(path)):
            source = dict(file=str(path.relative_to(args.input)) if args.input.is_dir() else path.name,
                          file_sha256=hashes[str(path)], row=row_index,
                          repo=args.source_repo, revision=args.source_revision)
            q = normalize(raw, count, source)
            count += 1
            if q['question_id'] in seen:
                raise ValueError('Duplicate question ID: ' + q['question_id'])
            seen.add(q['question_id'])
            explicit = supplied.get(q['question_id'], q.get('verifier'))
            try:
                q['verifier'] = rules.prepare_verifier(q, explicit)
            except ValueError as exc:
                if explicit is not None:
                    raise ValueError('Invalid supplied verifier for ' + q['question_id']) from exc
                rejected.append(dict(question_id=q['question_id'], question=q['question'], source=source,
                                     reason=str(exc), disposition='unsupported_reference_or_tests'))
                continue
            accepted.append(q)
    if any(q['verifier']['kind'] == 'code' for q in accepted):
        rules.sandbox_preflight()
    files = {name: write_rows(dest / name, rows) for name, rows in
             [('questions.jsonl.gz', accepted), ('unsupported.jsonl.gz', rejected)]}
    atomic_json(dest / 'complete.json', dict(complete=True, input_rows=count,
                accepted=len(accepted), unsupported=len(rejected), files=files, **code_identity()))
    print('PREPARED', len(accepted), 'supported;', len(rejected), 'unsupported', flush=True)


def verify_manifest(folder):
    receipt = json.loads((folder / 'complete.json').read_text())
    if not receipt.get('complete'):
        raise ValueError('Incomplete artifact: ' + str(folder))
    for name, spec in receipt['files'].items():
        if sha(folder / name) != spec['sha256']:
            raise ValueError('Artifact changed: ' + str(folder / name))
    return receipt


def selected(args):
    folder = args.output / ('prepared' if args.phase == 'slm' else 'slm/export')
    verify_manifest(folder)
    path = folder / ('questions.jsonl.gz' if args.phase == 'slm' else 'slm_wrong.jsonl.gz')
    return list(read_rows(path))


def render_prompt(tokenizer, q):
    rendered = tokenizer.apply_chat_template([dict(role='user', content=q['question'])],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    tokens = tokenizer.encode(rendered, add_special_tokens=False)
    if q.get('prompt_token_ids') is not None and q['prompt_token_ids'] != tokens:
        raise ValueError('Question prompt changed between models or runs')
    return tokens


def generate(args):
    rows = selected(args)
    dest = args.output / args.phase
    model = args.slm if args.phase == 'slm' else args.llm
    revision = args.slm_revision if args.phase == 'slm' else args.llm_revision
    from transformers import AutoTokenizer, GenerationConfig
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    other = AutoTokenizer.from_pretrained(args.llm if args.phase == 'slm' else args.slm,
                 revision=args.llm_revision if args.phase == 'slm' else args.slm_revision)
    if tokenizer.get_vocab() != other.get_vocab() or tokenizer.all_special_ids != other.all_special_ids:
        raise ValueError('The SLM and LLM must share token IDs for later intervention')
    config = GenerationConfig.from_pretrained(model, revision=revision)
    stops = config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.add(tokenizer.eos_token_id)
    stops.discard(None)
    prompts = {q['question_id']: render_prompt(tokenizer, q) for q in rows}
    if any(prompts[q['question_id']] != render_prompt(other, q) for q in rows):
        raise ValueError('The model chat templates differ')
    identity = dict(phase=args.phase, source_sha256=digest(rows),
        provenance=provenance(model, revision, tokenizer), batch=args.batch,
        tensor_parallel_size=args.tensor_parallel_size, **code_identity())
    freeze(dest / 'generation_identity.json', identity)
    sources = {q['question_id']: q for q in rows}
    folder = dest / 'generations'
    folder.mkdir(parents=True, exist_ok=True)
    chunks = sorted(folder.glob('chunk-*.jsonl.gz'))
    done = set()
    for chunk in chunks:
        for row in read_rows(chunk):
            qid = row['question_id']
            if qid not in sources or qid in done or row['source_sha256'] != digest(sources[qid]):
                raise ValueError('Generation resume contains a duplicate or changed source')
            if (row['prompt_token_ids'] != prompts[qid] or row['output_sha256'] != digest(row['output_token_ids'])
                    or row['full_response'] != tokenizer.decode(row['output_token_ids'], skip_special_tokens=False)):
                raise ValueError('Saved tokens, prompt or response changed')
            done.add(qid)
    if [p.name for p in chunks] != ['chunk-%06d.jsonl.gz' % i for i in range(len(chunks))]:
        raise ValueError('Generation chunk sequence is incomplete')
    pending = iter(q for q in rows if q['question_id'] not in done)
    chunk_no, buffer, active = len(chunks), [], {}
    start = last_flush = last_report = time.monotonic()
    new_tokens = 0

    def flush():
        nonlocal chunk_no, buffer, last_flush
        if buffer:
            path = folder / ('chunk-%06d.jsonl.gz' % chunk_no)
            if path.exists():
                raise FileExistsError(path)
            write_rows(path, buffer)
            chunk_no += 1
            buffer = []
        last_flush = time.monotonic()

    def finish(q, ids, reason, stop_reason):
        nonlocal new_tokens
        qid = q['question_id']
        prompt = prompts[qid]
        if reason not in ('stop', 'length') or (ids and len(prompt) + len(ids) > CONTEXT):
            raise ValueError('Incomplete or invalid generation')
        buffer.append(dict(request_id=qid, question_id=qid, full_response=tokenizer.decode(ids, skip_special_tokens=False),
            output_token_ids=ids, output_sha256=digest(ids), prompt_token_ids=prompt,
            input_token_ids_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
            finish_reason=reason, stop_reason=stop_reason, source_sha256=digest(q), model=model))
        done.add(qid)
        new_tokens += len(ids)

    if len(done) != len(rows):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        llm = engine(model, args.batch, revision, tensor_parallel_size=args.tensor_parallel_size)
        eng = llm.llm_engine

        def fill():
            while len(active) < 2 * args.batch:
                q = next(pending, None)
                if q is None:
                    break
                qid = q['question_id']
                budget = CONTEXT - len(prompts[qid])
                if budget <= 0:
                    finish(q, [], 'length', None)
                else:
                    params = SamplingParams(temperature=0, top_p=1, top_k=-1, repetition_penalty=1,
                        max_tokens=budget, stop_token_ids=sorted(stops), seed=42, detokenize=False,
                        output_kind=RequestOutputKind.FINAL_ONLY, extra_args={'generated_prefix_token_ids': []})
                    eng.add_request(qid, dict(prompt_token_ids=prompts[qid]), params)
                    active[qid] = q
                if len(buffer) >= 64:
                    flush()

        fill()
        while eng.has_unfinished_requests():
            for result in eng.step():
                if result.finished:
                    q = active.pop(result.request_id)
                    if list(result.prompt_token_ids) != prompts[q['question_id']]:
                        raise ValueError('Engine changed the input token IDs')
                    output = result.outputs[0]
                    finish(q, list(output.token_ids), output.finish_reason, output.stop_reason)
            fill()
            if len(buffer) >= 64 or time.monotonic() - last_flush > 60:
                flush()
            if time.monotonic() - last_report > 30:
                print('GENERATED', args.phase, len(done), '/', len(rows), flush=True)
                last_report = time.monotonic()
    flush()
    if done != set(sources) or active:
        raise ValueError('Generation coverage is incomplete')
    complete_path = dest / 'generation_complete.json'
    files = {p.name: sha(p) for p in sorted(folder.glob('chunk-*.jsonl.gz'))}
    if complete_path.exists():
        prior = json.loads(complete_path.read_text())
        if prior['files'] != files or prior['rows'] != len(rows):
            raise ValueError('Completed generation changed')
    else:
        atomic_json(complete_path, dict(complete=True, rows=len(rows), files=files,
            new_tokens_this_session=new_tokens, seconds_this_session=time.monotonic()-start,
            timing_scope='engine initialization, scheduling, prefill, decode and saving; this resume session only'))


def grade_and_export(args):
    rows = selected(args)
    questions = {q['question_id']: q for q in rows}
    verifiers = {qid: rules.prepare_verifier(q) for qid, q in questions.items()}
    if any(v['kind'] == 'code' for v in verifiers.values()):
        rules.sandbox_preflight()
    dest = args.output / args.phase
    receipt = json.loads((dest / 'generation_complete.json').read_text())
    chunks = sorted((dest / 'generations').glob('chunk-*.jsonl.gz'))
    if not receipt.get('complete') or receipt['files'] != {p.name: sha(p) for p in chunks}:
        raise ValueError('Generation must finish and pass hash validation before grading')
    generations = {}
    for chunk in chunks:
        for row in read_rows(chunk):
            qid = row['question_id']
            if qid not in questions or qid in generations or row['source_sha256'] != digest(questions[qid]):
                raise ValueError('Generation/source mismatch')
            generations[qid] = row
    if set(generations) != set(questions) or receipt['rows'] != len(questions):
        raise ValueError('Missing generations')
    # Exactly the same entry point as end-to-end continuation grading.
    rules.grade_directory(questions, verifiers, dest / 'generations', dest / 'grades', args.workers)
    grades = {}
    for chunk in sorted((dest / 'grades').glob('chunk-*.jsonl.gz')):
        for row in read_rows(chunk):
            if row['question_id'] in grades:
                raise ValueError('Duplicate grade')
            grades[row['question_id']] = row['grade']
    if set(grades) != set(questions):
        raise ValueError('Grade coverage differs from generations')
    counts = Counter(g['outcome_class'] for g in grades.values())
    kept = []
    for q in rows:
        qid = q['question_id']
        if grades[qid]['outcome_class'] != ('incorrect' if args.phase == 'slm' else 'correct'):
            continue
        row = generations[qid]
        response = dict(output=row['full_response'], output_token_ids=row['output_token_ids'],
            output_tokens=len(row['output_token_ids']), finish_reason=row['finish_reason'],
            stop_reason=row['stop_reason'], input_token_ids_sha256=row['input_token_ids_sha256'],
            model=row['model'], grade=grades[qid])
        entry = dict(q, verifier=verifiers[qid], prompt_token_ids=row['prompt_token_ids'])
        entry['original_' + args.phase] = response
        kept.append(entry)
    folder = dest / 'export'
    name = 'slm_wrong.jsonl.gz' if args.phase == 'slm' else 'slm_wrong_llm_correct.jsonl.gz'
    files = {name: write_rows(folder / name, kept)}
    atomic_json(folder / 'complete.json', dict(complete=True, rows=len(rows), retained=len(kept),
        counts=dict(counts), files=files, phase=args.phase, **code_identity()))
    print('SCREENED', args.phase, dict(counts), 'retained', len(kept), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'prepare', 'generate', 'grade'])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verifiers', type=Path)
    parser.add_argument('--source-repo')
    parser.add_argument('--source-revision')
    parser.add_argument('--slm', default='Qwen/Qwen3-0.6B')
    parser.add_argument('--llm', default='Qwen/Qwen3-8B')
    parser.add_argument('--slm-revision')
    parser.add_argument('--llm-revision')
    parser.add_argument('--phase', choices=['slm', 'llm'])
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    args = parser.parse_args()
    if min(args.batch, args.workers, args.tensor_parallel_size) < 1:
        parser.error('Batch, workers and tensor parallel size must be positive')
    if args.stage in ('generate', 'grade') and not args.phase:
        parser.error('--phase is required for generate/grade')
    if args.stage in ('prepare', 'run'):
        prepare(args)
    elif args.stage == 'generate':
        generate(args)
    elif args.stage == 'grade':
        grade_and_export(args)
    if args.stage == 'run':
        for phase in ['slm', 'llm']:
            # One allocation/command; each model process exits before CPU grading
            # and before the next model loads. There is no persistent judge worker.
            argv = [sys.executable, str(Path(__file__).resolve()), 'generate', *sys.argv[2:], '--phase', phase]
            subprocess.run(argv, check=True)
            args.phase = phase
            grade_and_export(args)
        atomic_json(args.output / 'complete.json', dict(complete=True,
            paired_pool='llm/export/slm_wrong_llm_correct.jsonl.gz', **code_identity()))


if __name__ == '__main__':
    main()

"""Portable Stratos preparation, all-state extraction, and router search.

Download public source data and supply your own held-out/development inputs.
No original examples, development responses, or experiment results are included.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'code'))
from comb_jellies.data import read_jsonl, sha256
from scripts.release_io import atomic_json, object_sha, torch_save, verify


def write_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=True) + '\n')


def clean_question(text):
    return re.sub(r'^Return your final response within\s*\\boxed\{\}\.?\s*', '', text).strip()


def source_rows(source, revision):
    import pyarrow.parquet as pq
    from scripts.stratos_format import messages
    from scripts.question_identity import fingerprint
    for path in sorted(source.rglob('*.parquet')):
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, use_threads=False):
            for raw in batch.to_pylist():
                conversation = messages(raw)
                row = dict(id=object_sha(['stratos', revision, path.name, offset]),
                           group_id=fingerprint(conversation[0]['content']), domain='stratos',
                           split='train', source_file=path.name, source_row=offset,
                           messages_sha256=object_sha(conversation))
                offset += 1
                yield row, conversation


def download(args):
    from huggingface_hub import snapshot_download
    source = json.loads(args.config.read_text())['source']
    snapshot_download(repo_id=source['repository'], revision=source['revision'],
                      repo_type='dataset', allow_patterns=source['patterns'],
                      local_dir=args.source, max_workers=2)


def prepare(args):
    import pyarrow as pa
    from transformers import AutoTokenizer
    from comb_jellies.dolci_sampling import encode_conversation, sample_positions
    from scripts.question_identity import fingerprint
    from scripts.overlap import CandidateOverlap
    study = args.study.resolve()
    if (study / 'plan.json').exists():
        raise FileExistsError('Use a new study directory; prepared studies are immutable')
    plan = json.loads(args.config.read_text())
    plan['contract']['decoder'].update(small=args.small, large=args.large)
    plan['extraction_shards'] = args.shards
    actual = {str(p.relative_to(args.source)) for p in args.source.rglob('*.parquet')}
    if actual != set(plan['source']['parquet_sha256']):
        raise ValueError('Source directory must contain exactly the pinned Parquet files')
    for relative, digest in plan['source']['parquet_sha256'].items():
        if sha256(args.source / relative) != digest:
            raise ValueError('Source Parquet changed: ' + relative)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    candidates = []
    for index, row in enumerate(read_jsonl(args.heldout)):
        text = row.get('raw_problem', row.get('problem'))
        if not isinstance(text, str):
            raise ValueError('Held-out rows require raw_problem or problem')
        candidates.append(dict(id=str(index), raw_problem=clean_question(text)))
    if not candidates:
        raise ValueError('A nonempty held-out question audit is required')
    heldout = CandidateOverlap(candidates)
    development = list(read_jsonl(args.development))
    if not development or len({r['id'] for r in development}) != len(development):
        raise ValueError('Supply nonempty development data with unique IDs')
    for row in development:
        row['raw_problem'] = row.get('raw_problem', row.get('problem') or row['messages'][0]['content'])
    dev_matcher = CandidateOverlap(development)
    excluded_groups, excluded_dev = set(), set()
    source_count = 0
    for row, conversation in source_rows(args.source, plan['source']['revision']):
        question = conversation[0]['content']
        if heldout.matches(clean_question(question)):
            excluded_groups.add(row['group_id'])
        excluded_dev.update(dev_matcher.matches(question))
        source_count += 1
    tokenizer = AutoTokenizer.from_pretrained(args.small, local_files_only=not args.allow_download)
    (study / 'input').mkdir(parents=True, exist_ok=True)
    handles = [(study / f'input/extract-train-{i:03d}.jsonl').open('w') for i in range(args.shards)]
    training, groups, states = 0, set(), 0
    try:
        with (study / 'input/train.jsonl').open('w') as index:
            for row, conversation in source_rows(args.source, plan['source']['revision']):
                if row['group_id'] in excluded_groups:
                    continue
                ids, positions, encoding = encode_conversation(tokenizer, conversation, 32768)
                if not positions:
                    continue
                row.update(response_tokens=len(positions), teacher_tokens=positions[-1],
                           assistant_spans=encoding['assistant_spans'])
                write_row(index, row)
                write_row(handles[training % args.shards], dict(record=row, input_ids=ids, positions=None))
                training += 1
                states += len(positions)
                groups.add(row['group_id'])
                if training % 1000 == 0:
                    print(json.dumps(dict(event='prepare', records=training, states=states)), flush=True)
    finally:
        for stream in handles:
            stream.close()
    counts, validation_states = Counter(), 0
    with (study / 'input/validation.jsonl').open('w') as index, (study / 'input/extract-validation.jsonl').open('w') as stream:
        for original in development:
            if original['id'] in excluded_dev or heldout.matches(clean_question(original['raw_problem'])):
                continue
            domain = original['domain']
            if domain not in plan['metric_groups']:
                raise ValueError('Unsupported development domain: ' + domain)
            if 'messages' in original:
                ids, eligible, _ = encode_conversation(tokenizer, original['messages'], 32768)
            else:
                text = tokenizer.apply_chat_template([dict(role='user', content=original['problem'])],
                       tokenize=False, add_generation_prompt=True, enable_thinking=True)
                prefix = tokenizer.encode(text, add_special_tokens=False)
                ids = prefix + original['output_token_ids']
                if len(ids) > 32768:
                    raise ValueError('Development reference exceeds the context window')
                eligible = list(range(len(prefix), len(ids)))
            positions = sample_positions(eligible, original['id'], 512, plan['seed'])
            if not positions:
                raise ValueError('Development reference has no assistant states')
            row = dict(id=original['id'], group_id=fingerprint(original['raw_problem']),
                       domain=domain, split='validation', response_tokens=len(positions))
            if row['group_id'] in groups:
                raise ValueError('Training/development question identity overlap')
            write_row(index, row)
            write_row(stream, dict(record=row, input_ids=ids, positions=positions))
            counts[domain] += 1
            validation_states += len(positions)
    if not training or set(counts) != set(plan['metric_groups']):
        raise ValueError('Need training data and disjoint development data in every configured domain')
    plan['artifact_sha256'] = {str(p.relative_to(study)): sha256(p)
                              for p in sorted((study / 'input').glob('*.jsonl'))}
    atomic_json(study / 'plan.json', plan)
    atomic_json(study / 'data_summary.json', dict(status='complete', source_records=source_count,
                training_records=training, unique_questions=len(groups), training_states=states,
                excluded_question_groups=len(excluded_groups), development_counts=dict(counts),
                validation_states=validation_states, heldout_sha256=sha256(args.heldout),
                development_sha256=sha256(args.development)))


def load_record(study, plan, row):
    import torch
    path = study / f'artifacts/labels/{row["split"]}/{row["id"]}.pt'
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['id'] != row['id'] or data['group_id'] != row['group_id']:
        raise ValueError('Feature cache identity differs from its input manifest')
    if data['contract'] != plan['contract'] or data['source_row_sha256'] != object_sha(row):
        raise ValueError('Feature cache contract or source record changed')
    if data['features'].shape != (row['response_tokens'], plan['feature_dim']):
        raise ValueError('Feature cache shape changed')
    if not torch.equal(data['disagree'], data['small_candidates'] != data['large_candidates']):
        raise ValueError('Stored labels do not match token disagreement')
    return data


def extract(args):
    import torch
    from transformers import AutoModelForCausalLM
    from comb_jellies.attention import configure_sdpa
    from comb_jellies.dolci_sampling import selected_features
    study = args.study.resolve()
    plan = json.loads((study / 'plan.json').read_text())
    if args.split == 'train':
        if not 0 <= args.shard < plan['extraction_shards']:
            raise ValueError('Training shard is outside the configured range')
        source = study / f'input/extract-train-{args.shard:03d}.jsonl'
        done = study / f'extraction/shard-{args.shard:02d}.json'
    else:
        if args.shard != 0:
            raise ValueError('Development extraction uses shard 0 only')
        source = study / 'input/extract-validation.jsonl'
        done = study / 'extraction/validation.json'
    if sha256(source) != plan['artifact_sha256'][str(source.relative_to(study))]:
        raise ValueError('Extraction input changed')
    if done.exists():
        return
    torch.set_num_threads(8)
    configure_sdpa()
    models, count, states = None, 0, 0
    for full in read_jsonl(source):
        row = full['record']
        path = study / f'artifacts/labels/{args.split}/{row["id"]}.pt'
        positions = full['positions']
        if positions is None:
            positions = [t for span in row['assistant_spans']
                         for t in range(max(1, span['start']), span['stop'])]
        if path.exists():
            load_record(study, plan, row)
        else:
            if models is None:
                models = [AutoModelForCausalLM.from_pretrained(plan['contract']['decoder'][kind],
                          torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                          local_files_only=not args.allow_download).cuda().eval().requires_grad_(False)
                          for kind in ('small', 'large')]
            features, small = selected_features(models[0], full['input_ids'], positions,
                                               chunk_size=plan['extraction_chunk'])
            _, large = selected_features(models[1], full['input_ids'], positions,
                                         chunk_size=plan['extraction_chunk'], with_features=False)
            if features.shape != (row['response_tokens'], plan['feature_dim']) or not torch.isfinite(features).all():
                raise ValueError('Invalid extracted features')
            torch_save(path, dict(id=row['id'], group_id=row['group_id'], contract=plan['contract'],
                       source_row_sha256=object_sha(row), positions=positions, features=features,
                       small_candidates=small, large_candidates=large, disagree=small != large))
        count += 1
        states += len(positions)
        if count % 10 == 0:
            print(json.dumps(dict(event='extract', split=args.split, shard=args.shard,
                                 records=count, states=states)), flush=True)
    atomic_json(done, dict(status='complete', records=count, states=states, input_sha256=sha256(source)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('download', help='Download the pinned public Stratos corpus')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--config', type=Path, default=HERE / 'config.json')
    p = sub.add_parser('prepare', help='Audit held-out overlap and prepare all eligible assistant states')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--small', required=True)
    p.add_argument('--large', required=True)
    p.add_argument('--development', type=Path, required=True)
    p.add_argument('--heldout', type=Path, required=True)
    p.add_argument('--config', type=Path, default=HERE / 'config.json')
    p.add_argument('--shards', type=int, default=128)
    p.add_argument('--allow-download', action='store_true')
    p = sub.add_parser('extract', help='Extract teacher-forced features and raw argmax-disagreement labels')
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'validation'], default='train')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--allow-download', action='store_true')
    for stage in ['normalize', 'train', 'select']:
        p = sub.add_parser(stage, help='Run the streaming trainer ' + stage + ' stage')
        p.add_argument('--study', type=Path, required=True)
        if stage == 'train':
            p.add_argument('--index', type=int, choices=[0, 1, 2], required=True,
                           help='Learning-rate index: 0=3e-5, 1=1e-4, 2=3e-4')
    args = parser.parse_args()
    if args.stage == 'download':
        download(args)
    elif args.stage == 'prepare':
        if args.shards < 1:
            parser.error('--shards must be positive')
        prepare(args)
    elif args.stage == 'extract':
        extract(args)
    else:
        from scripts import train_r2r_streaming as trainer
        study = args.study.resolve()
        plan = verify(study)
        trainer.load_record = load_record
        if args.stage == 'normalize':
            trainer.normalize(study, plan)
        elif args.stage == 'train':
            receipt = json.loads((study / 'extraction/validation.json').read_text())
            if receipt['status'] != 'complete' or receipt['states'] <= 0:
                raise ValueError('Complete development feature extraction before training')
            trainer.fit(study, plan, args.index)
        else:
            trainer.select(study, plan)


if __name__ == '__main__':
    main()

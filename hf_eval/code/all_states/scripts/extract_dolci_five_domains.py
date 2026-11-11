"""Extract only uncached rows from the frozen five-domain corpus; no training."""
from portable_paths import portable_text
import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import subprocess
import time

NAME = 'canary_local'
ROOT = Path(portable_text('__CANARY_WORK__'))
WORK = Path(portable_text('__CANARY_WORK__'))
CORPUS_STUDY = ROOT / 'results/canary_local'
PREP_SHARDS = 16
PER_PREP = 32


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def emit(event, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


def initialize(corpus_study=CORPUS_STUDY, name=NAME, per_preparation=PER_PREP):
    corpus_study = Path(corpus_study)
    study = ROOT / 'results' / name
    if (study / 'request.json').exists():
        return study
    report = read(corpus_study / 'report.json')
    assert report['status'] == 'complete'
    reused = report['reuse']['reusable_samples']
    fresh = report['reuse']['new_extraction_samples']
    assert reused + fresh == report['total']
    assert report['request']['validation_per_domain'] == 0
    corpus = Path(report['request']['output'])
    old = read(Path(report['request']['reuse']['source_study']) / 'plan.json')
    assert old['contract'] == report['request']['reuse']['contract']
    work = WORK / 'training' / name
    study.mkdir(parents=True, exist_ok=True)
    for folder in ('input', 'labels/train', 'runtime-cache', 'feature_index'):
        (work / folder).mkdir(parents=True, exist_ok=True)
    snapshot = WORK / 'code_snapshots' / name
    source_root = Path(__file__).resolve().parents[1]
    for folder in ('scripts', 'comb_jellies'):
        for src in (source_root / folder).rglob('*'):
            if src.is_file() and src.suffix in ('.py', '.sh', '.slurm'):
                dest = snapshot / src.relative_to(source_root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
    for name, target in [('input', work / 'input'), ('artifacts', work), ('code_snapshot', snapshot)]:
        (study / name).symlink_to(target, target_is_directory=True)
    model_assets = {}
    for key in ('small', 'large'):
        directory = Path(old['contract']['decoder'][key])
        for p in sorted(directory.iterdir()):
            if p.is_file() and (p.suffix == '.json' or p.name.endswith('.model') or p.name == 'merges.txt'):
                model_assets[str(p)] = dict(sha256=sha(p))
            elif p.is_file() and p.suffix == '.safetensors':
                model_assets[str(p)] = dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
    request = dict(name=name, workspace_root=str(ROOT), large_storage=str(work), code_snapshot=str(snapshot),
                   corpus_study=str(corpus_study), corpus=str(corpus), corpus_report_sha256=sha(corpus_study / 'report.json'),
                   contract=old['contract'], feature_dim=2148, projection_dim=256, widths=[1024, 512],
                   extraction_chunk=256, seed=42, positions_per_sample=512, context_window=32768,
                   preparation_shards=PREP_SHARDS, per_preparation=per_preparation,
                   extraction_shards=PREP_SHARDS * per_preparation, max_concurrent_gpus=8,
                   all_samples=report['total'], reusable_samples=reused, fresh_samples=fresh,
                   sampling='New records: seed42 uniform without replacement over assistant content/EOS positions; reuse retains original positions',
                   split='all train; no internal holdout; corpus benchmark/calibration exclusions retained',
                   extraction_only=True, classifier_training_submitted=False,
                   resume='Per-record .pt + metadata, validated before skipping; CPU preparation publishes complete shards atomically',
                   overflow='Preserve only first32768 tokens; record any sample without eligible assistant positions as unextractable',
                   model_assets=model_assets,
                   code_sha256={str(p): sha(p) for p in snapshot.rglob('*') if p.is_file()})
    save(study / 'request.json', request)
    save(study / 'source_reuse.json', report['request']['reuse'])
    emit('initialized', study=str(study), fresh=fresh, reusable=reused)
    return study


def verify(study, plan):
    for p, digest in plan['code_sha256'].items():
        assert sha(p) == digest, p
    for p, data in plan['model_assets'].items():
        if 'sha256' in data:
            assert sha(p) == data['sha256'], p
        else:
            stat = Path(p).stat()
            assert stat.st_size == data['bytes'] and stat.st_mtime_ns == data['mtime_ns'], p
    assert sha(Path(plan['corpus_study']) / 'report.json') == plan['corpus_report_sha256']


def prepare(study, plan, index):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from comb_jellies.dolci_sampling import encode_conversation, sample_positions
    per_prep = plan.get('per_preparation', PER_PREP)
    receipt = study / f'preparation/part-{index:02d}.json'
    if receipt.exists():
        previous = read(receipt)
        for p, digest in previous['input_sha256'].items():
            assert sha(p) == digest
        emit('preparation_reused', index=index)
        return
    started = time.monotonic()
    corpus = Path(plan['corpus'])
    export = read(Path(plan['corpus_study']) / f'export-{index:02d}.json')
    assert sha(export['needs_extraction_manifest']) == export['needs_extraction_sha256']
    assert sha(export['reuse_manifest']) == export['reuse_sha256']
    needed = {r['id']: r for r in rows(export['needs_extraction_manifest'])}
    tokenizer = AutoTokenizer.from_pretrained(plan['contract']['decoder']['small'], local_files_only=True)
    handles = {}
    stats, per_domain, seen = Counter(), Counter(), set()
    smoke_short, smoke_long = {}, None
    heap = [(0, i) for i in range(per_prep)]; heapq.heapify(heap)
    per_shard = Counter()
    metadata = study / f'input/new-{index:02d}.jsonl'
    rejected = study / f'input/unextractable-{index:02d}.jsonl'
    mh = metadata.with_suffix('.jsonl.partial').open('w')
    rh = rejected.with_suffix('.jsonl.partial').open('w')
    try:
        for i in range(per_prep):
            p = study / f'input/extract-{index * per_prep + i:02d}.jsonl'
            handles[i] = (p, p.with_suffix('.jsonl.partial').open('w'))
        for entry in export['files']:
            assert sha(entry['path']) == entry['sha256']
            for batch in pq.ParquetFile(entry['path']).iter_batches(batch_size=32):
                for row in batch.to_pylist():
                    key = row['id']
                    if key not in needed:
                        continue
                    assert key not in seen and row['split'] == 'train'
                    seen.add(key)
                    assert row['source_file'] == needed[key]['source_file'] and row['source_row'] == needed[key]['source_row']
                    assert object_sha(row['messages']) == row['content_sha256']
                    ids, eligible, encoding = encode_conversation(tokenizer, row['messages'], plan['context_window'])
                    if not eligible:
                        rh.write(json.dumps(dict(id=key, domain=row['domain'], reason='no_assistant_position_within_context')) + '\n')
                        stats['unextractable'] += 1
                        continue
                    positions = sample_positions(eligible, key, plan['positions_per_sample'], plan['seed'])
                    assert positions == sorted(set(positions)) and 0 < positions[0] <= positions[-1] < len(ids)
                    brief = {k: v for k, v in row.items() if k != 'messages'}
                    brief.update(response_tokens=len(positions), eligible_states=len(eligible), teacher_tokens=positions[-1],
                                 context_tokens=len(ids), truncated=encoding['truncated'], input_ids_sha256=object_sha(ids))
                    full = dict(record=brief, input_ids=ids, positions=positions, encoding=encoding)
                    load, shard = heapq.heappop(heap)
                    handles[shard][1].write(json.dumps(full, ensure_ascii=False) + '\n')
                    heapq.heappush(heap, (load + positions[-1], shard))
                    per_shard[shard] += 1
                    mh.write(json.dumps(brief, ensure_ascii=False) + '\n')
                    stats['samples'] += 1; stats['states'] += len(positions)
                    stats['prefix_tokens'] += positions[-1]
                    stats['truncated'] += int(encoding['truncated'])
                    stats['shorter_than_512'] += int(len(positions) < 512)
                    per_domain[row['domain']] += 1
                    old = smoke_short.get(row['domain'])
                    if old is None or positions[-1] < old['record']['teacher_tokens']:
                        smoke_short[row['domain']] = full
                    if smoke_long is None or positions[-1] > smoke_long['record']['teacher_tokens']:
                        smoke_long = full
            emit('prepared_parquet', index=index, path=entry['path'], processed=len(seen), eligible=stats['samples'])
    finally:
        mh.close(); rh.close()
        for p, h in handles.values():
            h.close()
    assert seen == set(needed)
    assert stats['samples'] + stats['unextractable'] == len(needed)
    smoke = study / f'input/smoke-candidates-{index:02d}.jsonl'
    with smoke.open('w') as f:
        for full in list(smoke_short.values()) + ([smoke_long] if smoke_long else []):
            f.write(json.dumps(full, ensure_ascii=False) + '\n')
    inputs = {}
    for p in [metadata, rejected] + [p for p, _ in handles.values()]:
        p.with_suffix('.jsonl.partial').replace(p)
        inputs[str(p.resolve())] = sha(p)
    inputs[str(smoke.resolve())] = sha(smoke)
    save(receipt, dict(status='complete', index=index, seconds=time.monotonic() - started,
                       stats=stats, per_domain=per_domain, input_sha256=inputs,
                       shard_samples={str(index * per_prep + i): per_shard[i] for i in range(per_prep)},
                       shard_prefix_tokens={str(index * per_prep + i): n for n, i in heap},
                       reuse_manifest=export['reuse_manifest'], reuse_sha256=export['reuse_sha256']))


def assemble(study, plan):
    stats, domains, hashes, shard_samples, shard_tokens = Counter(), Counter(), {}, {}, {}
    shortest, longest, reuse_examples = {}, None, {}
    for index in range(PREP_SHARDS):
        part = read(study / f'preparation/part-{index:02d}.json')
        assert part['status'] == 'complete'
        stats.update(part['stats']); domains.update(part['per_domain'])
        for p, digest in part['input_sha256'].items():
            assert sha(p) == digest
        hashes.update(part['input_sha256'])
        shard_samples.update(part['shard_samples']); shard_tokens.update(part['shard_prefix_tokens'])
        for full in rows(study / f'input/smoke-candidates-{index:02d}.jsonl'):
            row = full['record']; domain = row['domain']
            if domain not in shortest or row['teacher_tokens'] < shortest[domain]['record']['teacher_tokens']:
                shortest[domain] = full
            if longest is None or row['teacher_tokens'] > longest['record']['teacher_tokens']:
                longest = full
        assert sha(part['reuse_manifest']) == part['reuse_sha256']
        for ref in rows(part['reuse_manifest']):
            reuse_examples.setdefault(ref['domain'], ref)
    assert stats['samples'] + stats['unextractable'] == plan['fresh_samples']
    selected = {r['record']['id']: r for r in list(shortest.values()) + [longest]}
    smoke = study / 'input/smoke.jsonl'
    with smoke.open('w') as f:
        for r in selected.values():
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    hashes[str(smoke.resolve())] = sha(smoke)
    save(study / 'input/reuse-smoke.json', list(reuse_examples.values()))
    hashes[str((study / 'input/reuse-smoke.json').resolve())] = sha(study / 'input/reuse-smoke.json')
    plan = dict(plan, artifact_sha256=hashes, counts=domains, fresh_eligible_samples=stats['samples'])
    save(study / 'plan.json', plan)
    save(study / 'preparation_complete.json', dict(status='complete', stats=stats, per_domain=domains,
         reused_samples=plan['reusable_samples'], shard_samples=shard_samples, shard_prefix_tokens=shard_tokens))
    emit('prepared_all', stats=stats, reused=plan['reusable_samples'])


def smoke(study, plan):
    from scripts.clean_dolci_five_domains import load_reused_features
    from scripts.dolci_r2r import extract
    for ref in read(study / 'input/reuse-smoke.json'):
        item = load_reused_features(ref)
        assert item['split'] == 'train' and item['features'].shape[1] == plan['feature_dim']
    extract(study, plan, smoke=True)
    # Promote new smoke features to the real cache, avoiding duplicate inference.
    for full in rows(study / 'input/smoke.jsonl'):
        key = full['record']['id']
        for suffix in ('.pt', '.json'):
            dest = study / f'artifacts/labels/train/{key}{suffix}'
            if not dest.exists():
                dest.symlink_to((study / f'artifacts/smoke_labels/train/{key}{suffix}').resolve())
    save(study / 'smoke_reuse.json', dict(status='passed', old_cache_samples=len(read(study / 'input/reuse-smoke.json')),
         new_samples=sum(1 for _ in rows(study / 'input/smoke.jsonl')), prefix_cache=True))


def collect(study, plan):
    assert read(study / 'smoke.json')['status'] == 'passed'
    total_samples = total_states = 0
    for i in range(plan['extraction_shards']):
        result = read(study / f'extraction/shard-{i:02d}.json')
        assert result['status'] == 'complete'
        total_samples += result['samples']; total_states += result['states']
    assert total_samples == plan['fresh_eligible_samples']
    files, seen, counts = [], set(), Counter()
    corpus = Path(plan['corpus'])
    for index in range(PREP_SHARDS):
        dest = study / f'artifacts/feature_index/part-{index:02d}.jsonl'
        temp = dest.with_suffix('.jsonl.partial')
        with temp.open('w') as f:
            source = read(Path(plan['corpus_study']) / f'export-{index:02d}.json')
            assert sha(source['reuse_manifest']) == source['reuse_sha256']
            for ref in rows(source['reuse_manifest']):
                assert ref['id'] not in seen; seen.add(ref['id'])
                assert sha(ref['metadata_file']) == ref['metadata_sha256']
                assert Path(ref['cache_file']).stat().st_size == ref['cache_bytes']
                f.write(json.dumps(dict(kind='reused', **ref), ensure_ascii=False) + '\n')
                counts['reused_samples'] += 1; counts['reused_states'] += ref['states']
            for row in rows(study / f'input/new-{index:02d}.jsonl'):
                key = row['id']; assert key not in seen; seen.add(key)
                pt = study / f'artifacts/labels/train/{key}.pt'; meta = pt.with_suffix('.json')
                value = read(meta)
                assert value['source_row_sha256'] == object_sha(row) and value['contract'] == plan['contract']
                assert pt.is_file() and pt.stat().st_size > 0
                f.write(json.dumps(dict(kind='new', id=key, group_id=row['group_id'], domain=row['domain'], split='train',
                    cache_file=str(pt.resolve()), metadata_file=str(meta.resolve()), metadata_sha256=sha(meta),
                    states=value['states'], contract=plan['contract']), ensure_ascii=False) + '\n')
                counts['new_samples'] += 1; counts['new_states'] += value['states']
        temp.replace(dest)
        files.append(dict(path=str(dest.resolve()), sha256=sha(dest)))
    assert counts['reused_samples'] == plan['reusable_samples']
    assert counts['new_samples'] == total_samples and counts['new_states'] == total_states
    report = dict(status='complete', counts=counts, total_samples=len(seen), feature_index=files,
                  unextractable=plan['fresh_samples'] - total_samples, classifier_training_started=False,
                  contract=plan['contract'], all_training=True)
    save(study / 'extraction_complete.json', report)
    emit('extraction_complete', **counts)


def submit(study):
    plan = read(study / 'request.json'); code = Path(plan['code_snapshot'])
    receipt = study / 'jobs.json'; jobs = read(receipt) if receipt.exists() else {}
    for stage, previous, array, gpu, hours in [
        ('prepare', None, '0-15%4', False, '04:00:00'),
        ('assemble', 'prepare', None, False, '02:00:00'),
        ('smoke', 'assemble', None, True, '02:00:00'),
        ('extract', 'smoke', '0-511%8', True, '08:00:00'),
        ('collect', 'extract', None, False, '04:00:00')]:
        if stage in jobs:
            continue
        cmd = ['sbatch', '--parsable', '--account=local', '--partition=' + ('accel' if gpu else 'small'),
               '--cpus-per-task=' + ('8' if gpu else '4'), '--mem=' + ('80G' if gpu else '24G'),
               '--time=' + hours, '--job-name=cj-five-' + stage,
               '--output=' + str(ROOT / f'logs/five-features-{stage}-%A_%a.out'),
               '--error=' + str(ROOT / f'logs/five-features-{stage}-%A_%a.err')]
        if previous:
            cmd += ['--dependency=afterok:' + jobs[previous], '--kill-on-invalid-dep=yes']
        if array:
            cmd += ['--array=' + array]
        if gpu:
            cmd += ['--gpus=1']
        cmd += [str(code / 'scripts/extract_dolci_five_domains_stage.sh'), stage, str(study), str(code)]
        jobs[stage] = subprocess.check_output(cmd, text=True).strip().split(';')[0]
        save(receipt, jobs)
        emit('submitted', stage=stage, job_id=jobs[stage])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['launch', 'prepare', 'assemble', 'smoke', 'extract', 'collect'])
    p.add_argument('--study', type=Path); p.add_argument('--index', type=int, default=0)
    a = p.parse_args()
    if a.stage == 'launch':
        submit(initialize())
    else:
        plan = read(a.study / ('request.json' if a.stage in ('prepare', 'assemble') else 'plan.json'))
        verify(a.study, plan)
        if a.stage == 'prepare':
            prepare(a.study, plan, a.index)
        elif a.stage in ('smoke', 'extract'):
            path = a.study / 'input' / ('smoke.jsonl' if a.stage == 'smoke' else f'extract-{a.index:02d}.jsonl')
            assert sha(path) == plan['artifact_sha256'][str(path.resolve())]
            if a.stage == 'smoke':
                smoke(a.study, plan)
            else:
                assert read(a.study / 'smoke.json')['status'] == 'passed'
                from scripts.dolci_r2r import extract
                extract(a.study, plan, index=a.index)
        else:
            globals()[a.stage](a.study, plan)

"""Build an auditable, question-deduplicated five-domain Dolci corpus (no GPUs).

Run init, scan (array), select, export (array), finalize in that order.
Large indexes and Parquet outputs use the configured working directory.
"""
from portable_paths import portable_text
import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(portable_text('__CANARY_WORK__'))
NAME = 'canary_local'
REVISION = '72ec0fe32428bada1ec686a9168a0681eecd2094'
DATA = WORK / 'datasets/dolci_think_sft7b_72ec0fe'
OUT = WORK / 'datasets' / NAME
STUDY = ROOT / 'results' / NAME
DOMAINS = ('math', 'code', 'if', 'qa', 'safety')
SHARDS = 16
BUDGET = 100000
VALIDATION_PER_DOMAIN = 0
SOURCE_ROWS = 2268178
MAPPING = WORK / 'data/canary_local/dolci_task_type_mapping.jsonl'
REUSE_STUDY = ROOT / 'results/canary_local'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def log(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)


def rows(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def canonical(text):
    # Same question identity as the existing Dolci training/validation split.
    return re.sub(r'\s+', '', text).casefold()


def fingerprint(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


def priority(text):
    return hashlib.sha256(('five-domain:42:' + text).encode()).hexdigest()


def prepare_reuse():
    """Index existing metadata only; do not copy token arrays or feature tensors."""
    old_plan_path = REUSE_STUDY / 'plan.json'
    old = json.loads(old_plan_path.read_text())
    assert old['revision'] == REVISION and old['seed'] == 42
    assert old['positions_per_sample'] == 512
    assert old['contract']['decoder']['context_window'] == 32768
    spec_path = STUDY / 'request.json'
    spec = json.loads(spec_path.read_text())
    assert old['contract']['feature_version'] == 'small_last_hidden_top100_logits_candidate_embedding_v1'
    assert old['contract']['label'] == 'argmaxSLM(prefix)!=argmaxLLM(prefix);1=disagreement'
    target = OUT / 'reuse.sqlite'
    temp = target.with_suffix('.sqlite.partial')
    db = sqlite3.connect(temp)
    db.execute('DROP TABLE IF EXISTS cached')
    db.execute('''CREATE TABLE cached (file TEXT, row_idx INTEGER, id TEXT, group_id TEXT,
                  record TEXT, PRIMARY KEY(file,row_idx))''')
    inputs = {}
    for split in ('train', 'validation'):
        path = (REUSE_STUDY / f'input/{split}.jsonl').resolve()
        sha = digest(path)
        assert old['artifact_sha256'][str(path)] == sha
        inputs[str(path)] = sha
        entries = []
        for r in rows(path):
            entries.append((r['source_file'], r['source_row'], r['id'], r['group_id'],
                            json.dumps(r, sort_keys=True, ensure_ascii=False)))
            if len(entries) == 4096:
                db.executemany('INSERT INTO cached VALUES (?,?,?,?,?)', entries)
                entries.clear()
        db.executemany('INSERT INTO cached VALUES (?,?,?,?,?)', entries)
    db.commit()
    n = db.execute('SELECT count(*) FROM cached').fetchone()[0]
    db.close()
    temp.replace(target)
    reuse = dict(source_study=str(REUSE_STUDY), source_plan_sha256=digest(old_plan_path),
                 source_revision=REVISION, inputs=inputs, indexed_samples=n,
                 index_path=str(target), index_sha256=digest(target),
                 labels_directory=str((REUSE_STUDY / 'artifacts/labels').resolve()),
                 contract=old['contract'], feature_dim=old['feature_dim'],
                 rule='Prefer an eligible previously extracted answer within each question; question selection remains uniform seeded hash. Keep its original 512-position sample, never resample it.',
                 checks='Same pinned source row/id/group; original metadata hash, model/feature contract, states, sampled-position hash; tensor exists. Tensor payload is revalidated on load.',
                 split_remapping='Old train AND validation caches may be reused as new training data; old split is provenance only, existing benchmark/calibration exclusions still apply',
                 excluded_artifacts='Do not reuse old normalization, class balances, optimizer state or trained classifier as if recomputed for the new corpus')
    save(OUT / 'reuse_source.json', reuse)
    save(STUDY / 'reuse_source.json', reuse)
    spec.update(reuse=reuse, script_sha256=digest(__file__),
                representative='Prefer eligible original old-cache source row, then seeded full-conversation hash; never change question sampling to increase cache hits')
    spec['extraction_contract']['cache_sampling'] = 'Retain original seed42 sampled positions for reusable records; sample only new records'
    save(spec_path, spec)
    log('reuse_index_ready', samples=n, index=str(target))


def reuse_reference(candidate, db, config):
    """Conservative metadata validation; failures go to the fresh-extraction list."""
    if db is None or not candidate.get('cache_id'):
        return None, 'not_in_old_corpus'
    entry = db.execute('SELECT record FROM cached WHERE file=? AND row_idx=?',
                       (candidate['file'], candidate['row_idx'])).fetchone()
    if not entry:
        return None, 'missing_old_metadata'
    record = json.loads(entry[0])
    for key, value in [('id', candidate['cache_id']), ('group_id', candidate['group_id']),
                       ('source_id', candidate['source_id']), ('source', candidate['source'])]:
        if record[key] != value:
            return None, 'source_identity_mismatch'
    path = Path(config['labels_directory']) / record['split'] / (record['id'] + '.pt')
    meta_path = path.with_suffix('.json')
    if not path.is_file() or not meta_path.is_file() or path.stat().st_size == 0:
        return None, 'cache_files_missing'
    meta = json.loads(meta_path.read_text())
    expected_hash = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (meta.get('source_row_sha256') != expected_hash or meta.get('contract') != config['contract']
            or any(meta.get(k) != v for k, v in record.items())
            or meta.get('states') != record['response_tokens']
            or not 0 < meta.get('states', 0) <= 512
            or not isinstance(meta.get('source_positions_sha256'), str)):
        return None, 'cache_metadata_mismatch'
    return dict(id=candidate['group_id'], group_id=candidate['group_id'], domain=candidate['domain'],
                split=candidate['split'], cache_id=record['id'], cache_split=record['split'],
                cache_file=str(path), cache_bytes=path.stat().st_size,
                metadata_file=str(meta_path), metadata_sha256=digest(meta_path),
                states=meta['states'], original_sampling_record_id=record['id'],
                source_positions_sha256=meta['source_positions_sha256'],
                source_row_sha256=expected_hash, content_sha256=candidate['content_hash'],
                contract=config['contract'], feature_dim=config['feature_dim']), 'reusable'


def load_reused_features(reference):
    """Future extraction/training consumers can read old tensors without copying."""
    import torch
    assert digest(reference['metadata_file']) == reference['metadata_sha256']
    data = torch.load(reference['cache_file'], map_location='cpu', weights_only=True)
    assert data['contract'] == reference['contract']
    assert data['id'] == reference['cache_id']
    assert data['group_id'] == reference['group_id']
    assert data['source_row_sha256'] == reference['source_row_sha256']
    assert hashlib.sha256(json.dumps(data['positions']).encode()).hexdigest() == reference['source_positions_sha256']
    assert data['features'].shape == (reference['states'], reference['feature_dim'])
    assert torch.isfinite(data['features']).all()
    assert torch.equal(data['disagree'], data['small_candidates'] != data['large_candidates'])
    # Remap metadata in memory only. The original cache remains immutable.
    return dict(data, id=reference['id'], group_id=reference['group_id'], domain=reference['domain'],
                split=reference['split'], reused_from=reference['cache_file'])


def classify(source, source_id, mapping):
    if 'OpenThoughts3-full-filtered-math' in source:
        return 'math', 'source_math'
    if 'OpenThoughts3-full-filtered-science' in source:
        return 'qa', 'source_science_not_necessarily_multiple_choice'
    if ('OpenThoughts3-full-filtered-code' in source or 'correct-python' in source
            or 'nemotron-post-training-dataset-subset' in source):
        return 'code', 'source_code_documented_in_pinned_Dolci_README'
    if 'persona-precise-if' in source or 'if_qwq_reasoning' in source:
        return 'if', 'source_instruction_following'
    if any(s in source for s in ('wildguardmix', 'wildjailbreak', 'coconot')):
        return 'safety', 'source_safety_including_benign_or_overrefusal_examples'
    if 'SYNTHETIC-2' in source:
        task = mapping.get(source_id)
        if task is None:
            raise ValueError('Missing verified SYNTHETIC-2 task mapping: ' + source_id)
        domains = dict(verifiable_math='math', prime_rl_code='code', code_output_prediction='code',
                       ifeval='if', complex_json_output='if', pydantic_adherance='if', ascii_tree_formatting='if')
        return domains.get(task), 'upstream_task_type:' + task
    return None, 'unresolved_mixed_source'


def valid_messages(messages):
    if not isinstance(messages, list) or not messages:
        return 'empty_messages'
    if any(not isinstance(m, dict) or not isinstance(m.get('content'), str)
           or not m['content'].strip() for m in messages):
        return 'invalid_or_empty_content'
    ms = messages[1:] if messages[0].get('role') == 'system' else messages
    if not ms or len(ms) % 2 or any(m.get('role') != ('user' if i % 2 == 0 else 'assistant')
                                  for i, m in enumerate(ms)):
        return 'unsupported_or_incomplete_turn_order'
    for m in ms[1::2]:
        text = m['content'].strip()
        if text.count('<think>') != 1 or text.count('</think>') != 1 or not text.startswith('<think>'):
            return 'missing_or_malformed_thinking'
        thinking, final = text[len('<think>'):].split('</think>', 1)
        if not thinking.strip() or not final.strip():
            return 'empty_thinking_or_final'
    return None


def grams(text):
    words = re.findall(r'\w+', text.casefold())
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


class Overlap:
    def __init__(self, heldout):
        self.exact = {fingerprint(t) for t in heldout}
        self.gs = [grams(t) for t in heldout]
        self.inverse = defaultdict(list)
        for i, gs in enumerate(self.gs):
            for g in gs:
                self.inverse[g].append(i)
        self.cache = {}

    def __call__(self, text):
        key = fingerprint(text)
        if key in self.exact:
            return 'exact_heldout_prompt'
        if key in self.cache:
            return self.cache[key]
        query = grams(text)
        reason = None
        if len(query) >= 10:
            counts = Counter(i for g in query for i in self.inverse.get(g, ()))
            for i, n in counts.items():
                if n / (len(query) + len(self.gs[i]) - n) >= .8:
                    reason = 'heldout_5gram_jaccard_ge_0.8'
                    break
        self.cache[key] = reason
        return reason


def init():
    import pyarrow.parquet as pq
    OUT.mkdir(parents=True, exist_ok=True)
    STUDY.mkdir(parents=True, exist_ok=True)
    texts = {}
    inputs = {}
    def add(text, source):
        if isinstance(text, str) and text.strip():
            key = fingerprint(text)
            entry = texts.setdefault(key, dict(text=text, sources=[]))
            if source not in entry['sources']:
                entry['sources'].append(source)
    def track(path):
        inputs[str(path)] = digest(path)
    for path, field in [(ROOT / 'data/math500/test.jsonl', 'problem'),
                        (ROOT / 'data/cross_task_sources/ifeval/instruction_following_eval/data/input_data.jsonl', 'prompt'),
                        *[(ROOT / f'data/gsm8k/{s}.jsonl', 'question') for s in ('train', 'test')]]:
        track(path)
        for r in rows(path):
            add(r[field], str(path))
    path = ROOT / 'data/cross_task_sources/humaneval/data/HumanEval.jsonl.gz'
    track(path)
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            add(r['prompt'], str(path))
            for node in ast.parse(r['prompt']).body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(ast.get_docstring(node), str(path))
    # Include independent calibration prompts from every existing study too.
    for path in sorted((ROOT / 'results').glob('*/input/*/*.jsonl')):
        if path.name not in ('test.jsonl', 'calibration.jsonl'):
            continue
        track(path)
        for r in rows(path):
            add(r.get('problem', r.get('prompt', r.get('question'))), str(path))
    path = WORK / 'data/canary_local/dataset.zip'
    track(path)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith('.csv') and 'gpqa_' in name:
                for r in csv.DictReader(io.StringIO(z.read(name, pwd=b'deserted-untie-orchid').decode('utf-8-sig'))):
                    add(r.get('Question'), str(path) + ':' + name)
    safety = WORK / 'data/canary_local'
    for path in sorted((safety / 'harmbench/data/behavior_datasets').glob('*.csv')):
        track(path)
        with path.open() as f:
            for r in csv.DictReader(f):
                add(r.get('Behavior'), str(path))
                if r.get('ContextString'):
                    add(r['ContextString'] + '\n\n' + r.get('Behavior', ''), str(path))
    path = safety / 'zebra-public.parquet'
    track(path)
    for r in pq.read_table(path).to_pylist():
        for key in ('puzzle', 'question', 'prompt', 'problem'):
            add(r.get(key), str(path))
    assert len(texts) > 9000
    with (OUT / 'heldout_prompts.jsonl').open('w') as f:
        for key, value in sorted(texts.items()):
            f.write(json.dumps(dict(group_id=key, **value), ensure_ascii=False) + '\n')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    assert manifest['revision'] == REVISION
    files = sorted((DATA / 'data').glob('*.parquet'))
    assert len(files) == 156
    spec = dict(name=NAME, source_repo='allenai/Dolci-Think-SFT-7B', revision=REVISION,
                source_manifest_sha256=digest(DATA / 'manifest.json'),
                source_readme_sha256=digest(DATA / 'README.md'),
                mapping_sha256=digest(MAPPING), script_sha256=digest(__file__),
                domains=list(DOMAINS), budget_per_domain=BUDGET, budget_includes_validation=False,
                seed=42, shards=SHARDS, heldout_unique_prompts=len(texts), heldout_inputs=inputs,
                heldout_sha256=digest(OUT / 'heldout_prompts.jsonl'),
                split='All selected questions are training data; no internal validation holdout; existing independent calibration prompts excluded',
                validation_per_domain=VALIDATION_PER_DOMAIN,
                dedup='one original conversation per normalized first-user question, globally across domains; conflicting domain groups excluded',
                representative='lowest seeded hash of full original conversation, then source location; not shortest answer',
                mixed_sources='Nemotron code per pinned README; SYNTHETIC-2 exact upstream task labels; other mixed sources excluded pending reliable classification',
                filtering='complete alternating user/assistant conversations; complete nonempty think and final for every assistant; heldout exact or 5gram Jaccard >=0.8',
                limitations=['No semantic/paraphrase deduplication guarantee', 'Reference answer correctness not independently regraded',
                            'QA includes scientific open questions, not only multiple choice',
                            'Safety includes benign and refusal-related examples'],
                extraction_contract=dict(context_window=32768, positions_per_sample=512,
                    sampling='uniform without replacement over eligible assistant content/EOS positions in first 32768 tokens; shorter samples use all',
                    messages='preserve original thinking and final answer without generation',
                    status='corpus preparation only; tokenization and feature/label extraction not launched'),
                output=str(OUT))
    save(STUDY / 'request.json', spec)
    (STUDY / 'corpus').symlink_to(OUT, target_is_directory=True) if not (STUDY / 'corpus').exists() else None
    log('initialized', heldout=len(texts), output=str(OUT))


def check_spec():
    spec = json.loads((STUDY / 'request.json').read_text())
    assert spec['script_sha256'] == digest(__file__), 'Frozen cleaning script changed'
    assert spec['heldout_sha256'] == digest(OUT / 'heldout_prompts.jsonl')
    assert spec['mapping_sha256'] == digest(MAPPING)
    return spec


SCHEMA = '''CREATE TABLE IF NOT EXISTS candidates (
    group_id TEXT, domain TEXT, source TEXT, source_id TEXT, file TEXT, row_idx INTEGER,
    content_hash TEXT, rank TEXT, basis TEXT, chars INTEGER, cache_id TEXT,
    PRIMARY KEY(file,row_idx))'''


def scan(index):
    import pyarrow.parquet as pq
    check_spec()
    mapping = {r['dolci_id']: r['task_type'] for r in rows(MAPPING)}
    overlap = Overlap([r['text'] for r in rows(OUT / 'heldout_prompts.jsonl')])
    dbpath = OUT / 'indexes' / f'scan-{index:02d}.sqlite'
    dbpath.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(dbpath)
    reuse_db = (sqlite3.connect('file:' + str(OUT / 'reuse.sqlite') + '?mode=ro', uri=True)
                if (OUT / 'reuse.sqlite').exists() else None)
    db.execute(SCHEMA)
    db.execute('CREATE TABLE IF NOT EXISTS completed (file TEXT PRIMARY KEY, stats TEXT)')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    expected = {Path(r['path']).name: r['bytes'] for r in manifest['files']}
    for path in sorted((DATA / 'data').glob('*.parquet'))[index::SHARDS]:
        if db.execute('SELECT 1 FROM completed WHERE file=?', (path.name,)).fetchone():
            continue
        assert path.stat().st_size == expected[path.name]
        stats = Counter()
        cached = ({idx: (key, group) for idx, key, group in reuse_db.execute(
            'SELECT row_idx,id,group_id FROM cached WHERE file=?', (path.name,))} if reuse_db else {})
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=['id', 'dataset_source', 'messages']):
            entries = []
            for i, r in enumerate(batch.to_pylist()):
                stats['scanned'] += 1
                domain, basis = classify(r['dataset_source'], r['id'], mapping)
                if not domain:
                    stats['excluded:' + basis] += 1
                    stats['excluded_source:' + r['dataset_source']] += 1
                    continue
                reason = valid_messages(r['messages'])
                if reason:
                    stats['excluded:' + reason] += 1
                    continue
                users = [m['content'] for m in r['messages'] if m['role'] == 'user']
                reason = next((v for t in users if (v := overlap(t))), None)
                if reason:
                    stats['excluded:' + reason] += 1
                    continue
                group = fingerprint(users[0])
                old = cached.get(offset + i)
                if old:
                    assert old[1] == group
                    stats['old_source_row_eligible'] += 1
                content = hashlib.sha256(json.dumps(r['messages'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                entries.append((group, domain, r['dataset_source'], r['id'], path.name, offset + i,
                                content, priority(content), basis, sum(len(m['content']) for m in r['messages']), old[0] if old else ''))
                stats['eligible:' + domain] += 1
            db.executemany('INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?)', entries)
            offset += batch.num_rows
        db.execute('INSERT INTO completed VALUES (?,?)', (path.name, json.dumps(stats)))
        db.commit()
        log('scanned_file', index=index, file=path.name, stats=stats)
    counts = Counter()
    for (stats,) in db.execute('SELECT stats FROM completed'):
        counts.update(json.loads(stats))
    save(STUDY / f'scan-{index:02d}.json', dict(status='complete', index=index, stats=counts,
                                             candidates=db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]))
    db.close()
    if reuse_db:
        reuse_db.close()


def select():
    check_spec()
    db = sqlite3.connect(OUT / 'selection.sqlite')
    db.execute(SCHEMA)
    stats = Counter()
    for i in range(SHARDS):
        report = json.loads((STUDY / f'scan-{i:02d}.json').read_text())
        assert report['status'] == 'complete'
        stats.update(report['stats'])
        db.execute('ATTACH DATABASE ? AS part', (str(OUT / f'indexes/scan-{i:02d}.sqlite'),))
        db.execute('INSERT OR REPLACE INTO candidates SELECT * FROM part.candidates')
        db.commit()
        db.execute('DETACH DATABASE part')
    assert stats['scanned'] == SOURCE_ROWS
    db.execute('CREATE INDEX IF NOT EXISTS question_rank ON candidates(group_id,rank,file,row_idx)')
    db.execute('DROP TABLE IF EXISTS representatives')
    db.execute('''CREATE TABLE representatives AS
        SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY group_id ORDER BY CASE WHEN cache_id!='' THEN 0 ELSE 1 END,rank,file,row_idx) AS rn
        FROM candidates) WHERE rn=1 AND group_id NOT IN
        (SELECT group_id FROM candidates GROUP BY group_id HAVING count(DISTINCT domain)>1)''')
    conflicts = db.execute('SELECT count(*) FROM (SELECT group_id FROM candidates GROUP BY group_id HAVING count(DISTINCT domain)>1)').fetchone()[0]
    db.create_function('sample_priority', 1, priority, deterministic=True)
    db.execute('DROP TABLE IF EXISTS selected')
    db.execute('''CREATE TABLE selected AS SELECT *, sample_priority(group_id) AS sample_rank FROM
        (SELECT *, row_number() OVER (PARTITION BY domain ORDER BY sample_priority(group_id),group_id) AS domain_rank
        FROM representatives) WHERE domain_rank<=?''', (BUDGET,))
    db.execute('CREATE UNIQUE INDEX selected_question ON selected(group_id)')
    db.execute('CREATE INDEX selected_file ON selected(file,row_idx)')
    db.execute("ALTER TABLE selected ADD COLUMN split TEXT NOT NULL DEFAULT 'train'")
    db.create_function('validation_priority', 1, lambda key: priority('validation:' + key), deterministic=True)
    for domain in DOMAINS:
        db.execute("""UPDATE selected SET split='validation' WHERE group_id IN
            (SELECT group_id FROM selected WHERE domain=? ORDER BY validation_priority(group_id),group_id LIMIT ?)""",
            (domain, VALIDATION_PER_DOMAIN))
    pools = {}
    for domain in DOMAINS:
        eligible = db.execute('SELECT count(*) FROM candidates WHERE domain=?', (domain,)).fetchone()[0]
        unique = db.execute('SELECT count(*) FROM representatives WHERE domain=?', (domain,)).fetchone()[0]
        chosen = db.execute('SELECT count(*) FROM selected WHERE domain=?', (domain,)).fetchone()[0]
        pools[domain] = dict(eligible_answers=eligible, unambiguous_unique_questions=unique,
                             selected=chosen, requested=BUDGET, insufficient=chosen < BUDGET,
                             selected_old_source_rows=db.execute("SELECT count(*) FROM selected WHERE domain=? AND cache_id!=''", (domain,)).fetchone()[0])
        assert chosen == min(unique, BUDGET) and chosen > VALIDATION_PER_DOMAIN
    db.commit()
    save(STUDY / 'selection.json', dict(status='complete', pools=pools, audit=stats,
                                       conflicting_domain_groups=conflicts,
                                       selected_total=sum(p['selected'] for p in pools.values())))
    db.close()
    log('selected', pools=pools, conflicts=conflicts)


def export(index):
    import pyarrow as pa
    import pyarrow.parquet as pq
    spec = check_spec()
    reuse_db = (sqlite3.connect('file:' + str(OUT / 'reuse.sqlite') + '?mode=ro', uri=True)
                if (OUT / 'reuse.sqlite').exists() else None)
    reuse_counts = Counter()
    (OUT / 'reuse').mkdir(exist_ok=True)
    (OUT / 'needs_extraction').mkdir(exist_ok=True)
    reuse_path = OUT / 'reuse' / f'part-{index:02d}.jsonl'
    fresh_path = OUT / 'needs_extraction' / f'part-{index:02d}.jsonl'
    reuse_handle = reuse_path.with_suffix('.jsonl.partial').open('w')
    fresh_handle = fresh_path.with_suffix('.jsonl.partial').open('w')
    db = sqlite3.connect('file:' + str(OUT / 'selection.sqlite') + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    directory = OUT / 'parquet'
    directory.mkdir(exist_ok=True)
    writers, counts, source_counts, files_out = {}, Counter(), Counter(), []
    metas = OUT / 'metadata'
    metas.mkdir(exist_ok=True)
    metadata = metas / f'part-{index:02d}.jsonl'
    mh = metadata.with_suffix('.jsonl.partial').open('w')
    try:
        for path in sorted((DATA / 'data').glob('*.parquet'))[index::SHARDS]:
            selected = {r['row_idx']: dict(r) for r in db.execute('SELECT * FROM selected WHERE file=?', (path.name,))}
            if not selected:
                continue
            offset, found = 0, 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=['id', 'dataset_source', 'messages']):
                if any(offset <= k < offset + batch.num_rows for k in selected):
                    buffers = defaultdict(list)
                    for i, r in enumerate(batch.to_pylist()):
                        m = selected.get(offset + i)
                        if m is None:
                            continue
                        h = hashlib.sha256(json.dumps(r['messages'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                        assert h == m['content_hash'] and r['id'] == m['source_id']
                        split = m['split']
                        reference, reuse_reason = reuse_reference(m, reuse_db, spec.get('reuse', {}))
                        reuse_counts[reuse_reason] += 1
                        if reference:
                            reuse_handle.write(json.dumps(reference, ensure_ascii=False) + '\n')
                            reuse_counts['reused_states'] += reference['states']
                            reuse_counts['reused_bytes_referenced'] += reference['cache_bytes']
                        else:
                            fresh_handle.write(json.dumps(dict(id=m['group_id'], domain=m['domain'], split=split,
                                source_file=path.name, source_row=offset + i, reason=reuse_reason)) + '\n')
                        item = dict(id=m['group_id'], group_id=m['group_id'], domain=m['domain'], split=split,
                                    source=m['source'], source_id=m['source_id'], source_file=path.name,
                                    source_row=offset + i, classification_basis=m['basis'],
                                    content_sha256=h, messages=r['messages'])
                        buffers[(m['domain'], split)].append(item)
                        mh.write(json.dumps({k: v for k, v in item.items() if k != 'messages'}, ensure_ascii=False) + '\n')
                        counts[m['domain'] + ':' + split] += 1
                        source_counts[m['domain'] + ':' + m['source']] += 1
                        found += 1
                    for key, items in buffers.items():
                        table = pa.Table.from_pylist(items)
                        if key not in writers:
                            target = directory / key[0] / key[1] / f'part-{index:02d}.parquet'
                            target.parent.mkdir(parents=True, exist_ok=True)
                            writers[key] = (pq.ParquetWriter(target.with_suffix('.parquet.partial'), table.schema,
                                                           compression='zstd'), target)
                        writers[key][0].write_table(table)
                offset += batch.num_rows
            assert found == len(selected)
            log('exported_file', index=index, file=path.name, selected=found)
    finally:
        mh.close()
        reuse_handle.close()
        fresh_handle.close()
        for writer, target in writers.values():
            writer.close()
    for writer, target in writers.values():
        target.with_suffix('.parquet.partial').replace(target)
        files_out.append(dict(path=str(target), bytes=target.stat().st_size, sha256=digest(target),
                              rows=pq.ParquetFile(target).metadata.num_rows))
    metadata.with_suffix('.jsonl.partial').replace(metadata)
    for p in (reuse_path, fresh_path):
        p.with_suffix('.jsonl.partial').replace(p)
    save(STUDY / f'export-{index:02d}.json', dict(status='complete', counts=counts,
         sources=source_counts, files=files_out, metadata=str(metadata), metadata_sha256=digest(metadata),
         reuse_counts=reuse_counts, reuse_manifest=str(reuse_path), reuse_sha256=digest(reuse_path),
         needs_extraction_manifest=str(fresh_path), needs_extraction_sha256=digest(fresh_path)))
    db.close()
    if reuse_db:
        reuse_db.close()


def finalize():
    import pyarrow.parquet as pq
    spec = check_spec()
    selection = json.loads((STUDY / 'selection.json').read_text())
    db = sqlite3.connect('file:' + str(OUT / 'selection.sqlite') + '?mode=ro', uri=True)
    validation_groups = {r[0] for r in db.execute("SELECT group_id FROM selected WHERE split='validation'")}
    db.close()
    assert len(validation_groups) == len(DOMAINS) * VALIDATION_PER_DOMAIN
    counts, sources, files, seen = Counter(), Counter(), [], set()
    reuse_counts, reuse_ids, fresh_ids = Counter(), set(), set()
    for i in range(SHARDS):
        report = json.loads((STUDY / f'export-{i:02d}.json').read_text())
        assert report['status'] == 'complete'
        counts.update(report['counts'])
        sources.update(report['sources'])
        reuse_counts.update(report['reuse_counts'])
        assert digest(report['reuse_manifest']) == report['reuse_sha256']
        assert digest(report['needs_extraction_manifest']) == report['needs_extraction_sha256']
        for path, ids in [(report['reuse_manifest'], reuse_ids), (report['needs_extraction_manifest'], fresh_ids)]:
            for row in rows(path):
                assert row['id'] not in ids
                ids.add(row['id'])
        assert digest(report['metadata']) == report['metadata_sha256']
        for m in rows(report['metadata']):
            assert m['group_id'] not in seen, 'Duplicate question or train/validation leakage'
            seen.add(m['group_id'])
            assert m['split'] == ('validation' if m['group_id'] in validation_groups else 'train')
        for f in report['files']:
            assert Path(f['path']).stat().st_size == f['bytes']
            assert pq.ParquetFile(f['path']).metadata.num_rows == f['rows']
            files.append(f)
    assert len(seen) == sum(counts.values()) == selection['selected_total'] == sum(f['rows'] for f in files)
    assert not reuse_ids & fresh_ids and reuse_ids | fresh_ids == seen
    for domain in DOMAINS:
        assert counts[domain + ':train'] + counts[domain + ':validation'] == selection['pools'][domain]['selected']
        assert counts[domain + ':validation'] == VALIDATION_PER_DOMAIN
    result = dict(status='complete', counts=dict(counts), sources=dict(sources), files=files,
                  total=len(seen), unique_questions=len(seen), train_validation_question_overlap=0,
                  selection=selection, request=spec, feature_extraction_started=False,
                  reuse=dict(counts=reuse_counts, reusable_samples=len(reuse_ids),
                             new_extraction_samples=len(fresh_ids), fraction=len(reuse_ids)/len(seen)))
    save(OUT / 'manifest.json', result)
    save(STUDY / 'report.json', result)
    lines = ['# Dolci five-domain cleaned corpus', '',
             'Original thinking conversations, one conversation per normalized first-user question.',
             'No regenerated responses; ambiguous/unlabeled mixed domains are excluded.',
             'All selected questions are training data. No internal validation holdout; existing independent calibration and test prompts are excluded.', '',
             '| Domain | Train | Validation | Total |', '|---|---:|---:|---:|']
    for d in DOMAINS:
        a, b = counts[d + ':train'], counts[d + ':validation']
        lines.append(f'| {d} | {a} | {b} | {a+b} |')
    lines += ['', 'Read Parquet files in parquet/<domain>/<split>/. Each row contains full messages and provenance.',
              'The source corpus is NOT token-truncated. Downstream feature extraction will use the first 32,768 tokens and at most 512 sampled assistant positions.',
              'No GPU feature extraction or classifier training has been launched.',
              f'Existing feature cache references: {len(reuse_ids)} samples; fresh extraction needed: {len(fresh_ids)} samples.',
              'reuse/*.jsonl preserves original sampled positions and points to immutable old tensors; needs_extraction/*.jsonl lists only missing records.',
              'See manifest.json for exclusions, benchmark-overlap scope, checksums, selection and limitations.']
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n')
    (STUDY / 'summary.md').write_text('\n'.join(lines) + '\n')
    log('complete', total=len(seen), counts=counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['init', 'prepare_reuse', 'scan', 'select', 'export', 'finalize'])
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    if args.stage in ('scan', 'export'):
        assert 0 <= args.index < SHARDS
        globals()[args.stage](args.index)
    else:
        globals()[args.stage]()

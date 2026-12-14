"""Freeze disjoint 400/40 routing splits after complete versioned screening."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from scripts.screen_gsm8k import POLICY, SUFFIX, gold_answer, read_rows, sha256, write_json
from comb_jellies.data import validate_row


def normalize_question(text):
    return re.sub(r'\s+', ' ', text).strip().casefold()


def convert(row):
    index = row['index']
    result = dict(id=hashlib.sha256(('gsm8k:train:'+str(index)+':'+row['question']).encode()).hexdigest(),
                  task='gsm8k', domain='math', problem=row['question'],
                  verifier=dict(kind='exact_scalar', gold=gold_answer(row['answer'])),
                  source=dict(dataset='openai/grade-school-math', split='train', index=index),
                  screening_policy=POLICY)
    validate_row(result)
    return result


def write_identical(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f'Existing split differs: {path}')
    path.write_text(content)


def write_rows(path, rows):
    write_identical(path, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def prepare(screening, run, test_path, *, train_count=400, test_count=40, seed=42,
            report_name='filtered_relaxed_v4'):
    source = screening / report_name
    manifest = json.loads((source/'manifest.json').read_text())
    raw = read_rows(screening/'input/train.jsonl')
    if (manifest['complete'] is not True or manifest['questions'] != 7473
            or manifest['policy'] != POLICY or manifest['max_output_tokens'] != 2048
            or manifest['temperature'] != 0 or manifest['thinking'] is not True
            or manifest['input_sha256'] != sha256(screening/'input/train.jsonl')
            or any(m['evaluated'] != 7473 for m in manifest['models'].values())):
        raise ValueError('Screening is incomplete or has incompatible decoding/grading')
    for name in ['train.jsonl', 'decisions.jsonl']:
        if sha256(source/name) != manifest['artifact_sha256'][name]:
            raise ValueError('Filtered artifact checksum mismatch')
    decisions_list = read_rows(source/'decisions.jsonl')
    decisions = {r['index']: r for r in decisions_list}
    if len(decisions_list) != 7473 or set(decisions) != set(range(7473)):
        raise ValueError('Incomplete screening decisions')
    retained = read_rows(source/'train.jsonl')
    if len(retained) != manifest['retained'] or len({r['index'] for r in retained}) != len(retained):
        raise ValueError('Invalid retained coverage')
    test_questions = {normalize_question(r['question']) for r in read_rows(test_path)}
    candidates, seen, excluded = [], set(), []
    for r in retained:
        i = r['index']; d = decisions[i]
        if ({k:r[k] for k in ['question','answer']} != raw[i] or not d['retained']
                or d['small_grade']['status'] != 'incorrect' or d['large_grade']['status'] != 'correct'
                or d['small_finish_reason'] not in ('stop', 'length')
                or d['large_finish_reason'] not in ('stop', 'length')
                or not 0 < d['small_tokens'] <= 2048 or not 0 < d['large_tokens'] <= 2048):
            raise ValueError('Retained row failed strict audit')
        question = normalize_question(r['question'])
        if question in seen or question in test_questions:
            excluded.append(dict(index=i, reason='duplicate_or_official_test_overlap'))
            continue
        seen.add(question)
        candidates.append(convert(r))
    candidates.sort(key=lambda r: hashlib.sha256((str(seed)+':'+r['id']).encode()).digest())
    required = train_count + test_count
    if len(candidates) < required:
        status = dict(status='insufficient_eligible_questions', available=len(candidates), required=required,
                      requested_train=train_count, requested_test=test_count,
                      retained_before_dedup=manifest['retained'], exclusions=excluded,
                      source_manifest_sha256=sha256(source/'manifest.json'),
                      note='No replacement, no train/test overlap, no further grading changes; routing training not started.')
        write_json(run/'preparation_status.json', status)
        raise ValueError(f'Need {required} eligible unique questions, only {len(candidates)} available')
    train, test = candidates[:train_count], candidates[train_count:required]
    assert not {r['id'] for r in train} & {r['id'] for r in test}
    inputs = run/'input'
    write_rows(inputs/'train.jsonl', train)
    write_rows(inputs/'validation.jsonl', test)
    for shard in range(2):
        write_rows(inputs/'validation'/f'shard-{shard:03d}.jsonl', test[shard::2])
    selected = {r['source']['index'] for r in train+test}
    write_rows(inputs/'screening_decisions.jsonl', [decisions[i] for i in sorted(selected)])
    result = dict(status='ready', train_questions=len(train), test_questions=len(test), seed=seed,
                  draw='SHA256(seed:question_id) order without replacement', pool_questions=len(candidates),
                  test_scope='Held-out subset of screened GSM8K TRAIN; not the official GSM8K test benchmark',
                  source_manifest=str(source/'manifest.json'), source_manifest_sha256=sha256(source/'manifest.json'),
                  train_sha256=sha256(inputs/'train.jsonl'), validation_sha256=sha256(inputs/'validation.jsonl'),
                  official_test_sha256=sha256(test_path), exclusions=excluded,
                  task='gsm8k', grading=POLICY, prompt_suffix=SUFFIX)
    write_identical(inputs/'manifest.json', json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    write_json(run/'preparation_status.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--screening',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--official-test',type=Path,required=True)
    a=p.parse_args();prepare(a.screening,a.run,a.official_test)


if __name__=='__main__': main()

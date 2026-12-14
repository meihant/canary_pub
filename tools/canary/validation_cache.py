"""Content-bound shared SLM validation responses; teacher identity is irrelevant."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from tools.canary.data import sha256
from tools.canary.release_io import atomic_json, object_sha
from tools.canary.development_prefix import POLICY, encode_prefix


def cache_binding(config, model_files, release_sha256):
    """Only generation inputs identify the cache; exclude teacher/training settings."""
    return dict(cache_version=1,slm_files=model_files,family=config['family'],
        runtime={name:version(name) for name in ('torch','transformers')},
        context_window=config['context_window'],release_sha256=release_sha256,
        seed=42,do_sample=False,repetition_penalty=1.1,generation_policy=POLICY,
        budget='context_window-prompt_tokens-8',chat_template='native_add_generation_prompt',
        implementation_sha256={name:sha256(Path(__file__).parent/name)
                               for name in ('development_prefix.py','model_pair.py')})


def model_files(path):
    """Hash actual local model/tokenizer files, excluding mutable download bookkeeping."""
    path=Path(path)
    files={str(p.relative_to(path)):sha256(p) for p in sorted(path.rglob('*'))
           if p.is_file() and '.cache' not in p.parts and p.suffix in ('.json','.safetensors','.model','.jinja')}
    if not any(name.endswith('.safetensors') for name in files):raise ValueError('Local SLM weights required')
    return files


def record_path(output, question):
    return output/(object_sha([question['benchmark'],question['id']])[:24]+'.json')


def read_response(path, binding, question, vocab_size):
    """Reject stale identities and changed token/text records before cache reuse."""
    saved=json.loads(path.read_text())
    if saved['binding']!=binding or saved['question_sha256']!=object_sha(question):
        raise ValueError('Changed shared validation inputs')
    row=saved['record']
    if saved['record_sha256']!=object_sha(row):raise ValueError('Changed cached validation record')
    if row['question_id']!=question['id'] or row['benchmark_release_sha256']!=binding['release_sha256']:
        raise ValueError('Cached question identity mismatch')
    encode_prefix(row['generation'],binding['context_window'],vocab_size)
    return row


def write_response(path,binding,question,row,provenance=None):
    if path.exists():raise FileExistsError('Never overwrite a frozen response')
    atomic_json(path,dict(binding=binding,question_sha256=object_sha(question),record=row,
                          record_sha256=object_sha(row),provenance=provenance))


def finish(output,binding,questions,records,smoke):
    """Publish full immutable populations only after every expected question is present."""
    receipt=output/('smoke_passed.json' if smoke else 'passed.json')
    value=dict(binding=binding,records=len(records),question_order_sha256=object_sha(questions),
        record_files={record_path(output,q).name:sha256(record_path(output,q)) for q in questions},
        stop_reasons=dict(Counter(row['generation']['stop_reason'] for row in records)),
        length_fraction=sum(row['generation']['stop_reason']=='length' for row in records)/len(records))
    if not smoke:
        text=''.join(json.dumps(row)+'\n' for row in records)
        path=output/'development_messages.jsonl'
        if path.exists() and path.read_text()!=text:raise ValueError('Frozen validation JSONL changed')
        if not path.exists():path.write_text(text)
        value['messages_sha256']=sha256(path)
    if receipt.exists():
        if json.loads(receipt.read_text())!=value:raise ValueError('Frozen validation receipt changed')
    else:atomic_json(receipt,value)
    return value


def link_work(work,output):
    """Both Qwen runs point at the exact same frozen JSONL and per-question receipts."""
    link=work/'development_responses'
    if link.is_symlink():
        if link.resolve()!=output.resolve():raise ValueError('Work already bound to another cache')
    elif link.exists():raise FileExistsError('Use a fresh work root for shared validation')
    else:link.symlink_to(output.resolve(),target_is_directory=True)
    atomic_json(work/'development_cache.json',dict(path=str(output.resolve()),cache_key=output.name))


def import_response(source_work,question,binding,tokenizer,source_config_hash):
    """Reuse canonical saved answers, with explicit provenance and identical SLM inputs."""
    identifier=object_sha([question['benchmark'],question['id']])[:24]
    for stage in ('development_responses','development_response_smoke'):
        path=source_work/stage/(identifier+'.json')
        if not path.exists():continue
        saved=json.loads(path.read_text());old=saved['binding'];row=saved['record']
        if old['config_sha256']!=source_config_hash or saved['question_sha256']!=object_sha(question):
            raise ValueError('Imported validation identity mismatch')
        for key in ('release_sha256','seed','do_sample','repetition_penalty','generation_policy'):
            if old[key]!=binding[key]:raise ValueError('Imported decoding policy mismatch')
        if row['question_id']!=question['id'] or row['benchmark_release_sha256']!=binding['release_sha256']:
            raise ValueError('Imported question mismatch')
        generation=row['generation']
        encode_prefix(generation,binding['context_window'],len(tokenizer))
        rendered=tokenizer.apply_chat_template([dict(role='user',content=question['problem'])],tokenize=False,add_generation_prompt=True)
        prompt=tokenizer(rendered,add_special_tokens=False)['input_ids']
        if generation['prompt_token_ids']!=prompt or generation['max_new_tokens']!=binding['context_window']-len(prompt)-8:
            raise ValueError('Imported generation prompt/budget mismatch')
        return row,dict(kind='imported_canonical_response',path=str(path.resolve()),sha256=sha256(path),binding=old)
    return None

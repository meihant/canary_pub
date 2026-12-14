"""Exercise the real corpus builder with a real tokenizer and frozen heldout release."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

TRAIN=Path(__file__).resolve().parents[2]/'train'
sys.path.insert(0,str(TRAIN.parent))
from tools.canary.release_io import atomic_json
from tools.canary.data import sha256,read_jsonl


def main():
    """Verify clean retention and validation/test removal through the public CLI."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True)
    p.add_argument('--benchmark-root',type=Path,required=True);p.add_argument('--slm',required=True)
    p.add_argument('--family',choices=['qwen3','gemma3'],default='qwen3')
    args=p.parse_args();args.work.mkdir(parents=True,exist_ok=True)
    validation=next(read_jsonl(args.benchmark_root/'development_questions.jsonl'))['question']
    test=next(read_jsonl(args.benchmark_root/'test_questions.jsonl'))['question']
    response='<think>'+('I examine each condition and check the calculation carefully. '*40)+'</think>\n42'
    sources=[];downloads={'slm':{'files':{}}}
    for i,key in enumerate(('stratos','nvidia','mixture')):
        questions=[f'Invent a tale about fictional planet Qzxorb{i} with lantern number {719+i}.',validation,test]
        rows=[dict(instruction=q,response=response) if key=='mixture' else
              dict(conversations=[dict(from_='human',value=q),dict(from_='gpt',value=response)]) for q in questions]
        short_question=f'What is the invented code Zqxshort{i}?'
        short_response='<think>Read the supplied code.</think>\nZqxshort'
        rows.append(dict(instruction=short_question,response=short_response) if key=='mixture' else
                    dict(conversations=[dict(from_='human',value=short_question),dict(from_='gpt',value=short_response)]))
        for suffix,structural in [('implicit','Reason carefully.</think>42'),
                                  ('heading','Reason carefully.\nFinal answer: 42'),
                                  ('answer','Reason carefully.\n<answer>42</answer>'),
                                  ('ambiguous','Reason carefully, so 42.')]:
            question=f'Unique synthetic format {key} {suffix} Zqx.'
            rows.append(dict(instruction=question,response=structural) if key=='mixture' else
                        dict(conversations=[dict(from_='human',value=question),dict(from_='gpt',value=structural)]))
        if key!='mixture':
            for row in rows:
                row['conversations']=[{'from':r['from_'],'value':r['value']} for r in row['conversations']]
        path=args.work/key/'fixture.parquet';path.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows),path)
        sources.append(dict(key=key,repository='smoke/'+key,revision='fixture',files=['fixture.parquet']))
        downloads[key]=dict(status='complete',revision='fixture',path=str(path.parent),files={'fixture.parquet':sha256(path)})
    atomic_json(args.work/'sources.json',dict(sources=sources))
    atomic_json(args.work/'downloads.json',downloads)
    atomic_json(args.work/'model_config.json',dict(slm=args.slm,family=args.family,context_window=32768))
    subprocess.run([sys.executable,'-P',str(TRAIN/'preprocessing.py'),'build','--work',str(args.work),
                    '--benchmark-root',str(args.benchmark_root),'--sources',str(args.work/'sources.json')],check=True)
    kept=list(read_jsonl(args.work/'corpus/train.jsonl'));audit=list(read_jsonl(args.work/'corpus/audit.jsonl'))
    assert len(kept)==15
    assert sum(row['full_sequence_tokens']<128 for row in kept)==12
    assert sum(row['response_format']['category']=='structural' for row in kept)==9
    assert sum(row['reason']=='format_rejected' for row in audit)==3
    matches=[m for row in audit for m in row['matches']]
    assert {m['split'] for m in matches}=={'validation','test'}
    manifest=json.loads((args.work/'corpus/manifest.json').read_text())
    assert manifest['development_excluded'] is True
    atomic_json(args.work/'passed.json',dict(status='passed',retained=len(kept),removed=len(audit),
        protected_splits=['validation','test'],code_sha256=sha256(TRAIN/'preprocessing.py'),
        benchmark_release_sha256=sha256(args.benchmark_root/'release.json')))
    print('PASS: actual tokenizer and public builder retain all three clean sources including short conversations and exclude validation/test')


if __name__=='__main__':main()

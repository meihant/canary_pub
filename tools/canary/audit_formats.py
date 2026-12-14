"""Bounded prefix sample from every pinned source file; not population estimates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.canary.native_corpus import raw_pair, normalize_training_response
from tools.canary.reasoning_format_rules import classify_response


def main():
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--rows-per-file',type=int,default=64)
    a=p.parse_args()
    if a.rows_per_file<1: p.error('rows-per-file must be positive')
    counts=Counter(); examples={}
    downloads=json.loads((a.work/'downloads.json').read_text())
    for key in ('stratos','nvidia','mixture'):
        asset=downloads[key]
        for relative in sorted(asset['files']):
            if not relative.endswith('.parquet'):continue
            for batch in pq.ParquetFile(Path(asset['path'])/relative).iter_batches(batch_size=a.rows_per_file):
                for i,raw in enumerate(batch.to_pylist()):
                    response=''
                    try:
                        question,response=raw_pair(key,raw)
                        classified=classify_response(response)
                        reason=classified['category']+':'+classified['reason']
                        try: normalized=normalize_training_response(response)['assistant']
                        except ValueError: normalized=None
                    except ValueError as error:
                        reason='invalid_pair:'+str(error);normalized=None
                    counts[key+':'+reason]+=1
                    if reason not in examples:
                        examples[reason]=dict(source=key,file=relative,row=i,
                            response_prefix=response[:1200],response_suffix=response[-1200:],
                            normalized_prefix=normalized[:1200] if normalized else None)
                break
    result=dict(sampling='first N rows of each file; NOT random or full-population counts',
                rows_per_file=a.rows_per_file,counts=dict(counts),examples=examples)
    (a.work/'format_sample.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(counts=counts,sampling=result['sampling'])))


if __name__=='__main__': main()

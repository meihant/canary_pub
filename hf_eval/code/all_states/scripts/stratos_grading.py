"""Grade final answers, with official executable tests isolated by bubblewrap."""
import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import resource
import shutil
import subprocess
import tempfile

from scripts.stratos_assets import DATA,STUDY
from scripts.extract_dolci_five_domains import ROOT,WORK,read,rows,save,sha
from scripts.cross_task_grading import final_section,last_box,grade

ENV=WORK/'environments/stratos_grading_py311'


def short_answer(final, multiple_choice=False):
    boxed=last_box(final)
    if multiple_choice:
        pattern=r'(?i)\b(?:final\s+)?answer\s*(?::|is\b)\s*\(?([A-J])\)?\b'
        found=list(re.finditer(pattern,final.replace('**','').replace('$','')))
        if found:return found[-1].group(1).upper()
        if boxed and re.fullmatch(r'\(?[A-J]\)?',boxed.strip(),re.I):return boxed.strip('() ').upper()
        single=re.fullmatch(r'\s*\(?([A-J])\)?[.!]?\s*',final,re.I)
        return single.group(1).upper() if single else None
    found=list(re.finditer(r'(?im)(?:^|\b)(?:final\s+)?answer\s*(?::|is\b)\s*([^\n]+)',final.replace('**','')))
    return found[-1].group(1).strip() if found else boxed or (final.strip() if '\n' not in final.strip() else None)


def normalize_short(value):
    if value is None:return None
    value=value.strip().rstrip('.').strip().strip('$').strip()
    if re.fullmatch(r'\([A-Za-z]\)',value):value=value[1:-1]
    return ' '.join(value.casefold().split())


def solution(final, prompt=None, entry_point=None):
    blocks=re.findall(r'```(?:python(?:3)?|py)?[ \t]*\n(.*?)```',final,re.S|re.I)
    if len(blocks)>1:
        if not entry_point:return None
        blocks=[x for x in blocks if re.search(r'\bdef\s+'+re.escape(entry_point)+r'\s*\(',x)]
        if len(blocks)!=1:return None
    code=blocks[0] if blocks else final
    if not code.strip():return None
    if entry_point:
        try:tree=ast.parse(code)
        except SyntaxError:tree=None
        if tree is None or not any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==entry_point for n in tree.body):
            code=prompt+code
    try:ast.parse(code)
    except SyntaxError:return None
    return code


def limits():
    resource.setrlimit(resource.RLIMIT_CPU,(1200,1205))
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))


def code_grade(task, code, gold):
    if not shutil.which('bwrap'):raise RuntimeError('bubblewrap is required')
    scratch=STUDY/'artifacts/code_scratch';scratch.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root=Path(directory);inp=root/'job';out=root/'out';inp.mkdir();out.mkdir()
        (inp/'input.json').write_text(json.dumps(dict(task=task,code=code,gold=gold)))
        cmd=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv',
            '--setenv','PATH','/env/bin:/usr/bin:/bin','--setenv','LANG','C.UTF-8',
            '--setenv','OMP_NUM_THREADS','1','--setenv','OPENBLAS_NUM_THREADS','1',
            '--setenv','PYTHONDONTWRITEBYTECODE','1']
        for p in ('/usr','/lib','/lib64'):
            if Path(p).exists():cmd+=['--ro-bind',p,p]
        cmd+=['--symlink','usr/bin','/bin','--proc','/proc','--dev','/dev','--tmpfs','/dev/shm',
            '--tmpfs','/tmp','--ro-bind',str(ENV),'/env','--ro-bind',str(inp),'/job',
            '--bind',str(out),'/out','--ro-bind',str(DATA/'evalplus'),'/vendor/evalplus',
            '--ro-bind',str(DATA/'lcb_official'),'/vendor/lcb_official',
            '--ro-bind',str(Path(__file__).with_name('stratos_code_worker.py')),'/runner.py',
            '--chdir','/tmp','/env/bin/python','-I','-B','/runner.py']
        try:
            with (root/'stdout').open('w') as stdout,(root/'stderr').open('w') as stderr:
                result=subprocess.run(cmd,stdout=stdout,stderr=stderr,timeout=1800,preexec_fn=limits)
        except subprocess.TimeoutExpired:
            raise RuntimeError('Outer code-grader timeout; preserve generation and retry, do not label incorrect')
        if result.returncode or not (out/'result.json').exists():
            raise RuntimeError('Official grader failed: '+(root/'stderr').read_text()[-3000:])
        return read(out/'result.json')


def grade_row(row,text,finish):
    task=row['task'];final=final_section(text)
    if task=='aime2026':return grade(dict(row,task='aime2025'),text,finish)
    if task in ('math500','aime2025','gpqa'):return grade(row,text,finish)
    if task in ('humanevalplus','livecodebench'):
        v=row['verifier'];code=solution(final,v.get('prompt'),v.get('entry_point'))
        if code is None:return dict(status='incorrect',reason='missing_or_invalid_final_code')
        assert sha(v['gold_file'])==v['gold_sha256']
        gold=read(v['gold_file'])
        if gold.get('format')=='canary_parquet_gold_v1':
            import pyarrow.parquet as pq
            from pathlib import Path
            source=(Path(v['gold_file']).parent/gold['parquet']).resolve()
            if sha(source)!=gold['parquet_sha256']: raise ValueError('LCB source Parquet changed')
            cursor=0; found=None
            for batch in pq.ParquetFile(source).iter_batches(batch_size=1,use_threads=False):
                if cursor==gold['row_index']:
                    found=batch.to_pylist()[0];break
                cursor+=1
            if found is None or str(found['question_id'])!=gold['question_id'] or found['platform']!=gold['platform']:
                raise ValueError('LCB source row mismatch')
            gold={k:(str(v) if hasattr(v,'isoformat') else v) for k,v in found.items()}
        return code_grade(task,code,gold)
    if task=='mmlu_pro':
        prediction=short_answer(final,True)
        return dict(status='correct' if prediction==row['verifier']['answer'] else 'incorrect',prediction=prediction)
    if task=='bbh':
        prediction=short_answer(final)
        return dict(status='correct' if normalize_short(prediction)==normalize_short(row['verifier']['answer']) else 'incorrect',prediction=prediction)
    if task=='zebralogic':
        from scripts.safety_reasoning_grading import zebra_grade
        solution_gold=row['verifier'].get('solution')
        if not solution_gold: raise ValueError('ZebraLogic requires authorized gold in the frozen input verifier')
        if any(value=='___' for values in solution_gold['rows'] for value in values):
            raise ValueError('ZebraLogic public placeholders are not gold answers')
        def parse(text):
            decoder=json.JSONDecoder(); result=None
            for index,char in enumerate(text):
                if char=='{':
                    try:
                        value,_=decoder.raw_decode(text[index:])
                        if isinstance(value,dict) and 'solution' in value: result=value
                    except ValueError:
                        pass
            return result
        return zebra_grade(text,solution_gold,parse)
    raise ValueError(task)


def run(index):
    suite=read(STUDY/'evaluation_suite.json');entry=suite['jobs'][index]
    task,shard,policy=entry['task'],entry['shard'],entry['policy']
    folder=Path(entry['study']);plan=read(folder/'plan.json')
    data=list(rows(folder/f'input/{task}/test.jsonl'))[shard::plan['shards']]
    for row in data:
        path=folder/f'artifacts/evaluation/{task}/{policy}-42/shard-{shard:02d}/{row["id"]}.json'
        result=read(path);dest=folder/f'artifacts/grades/{task}/{row["id"]}.json'
        if dest.exists():assert read(dest)['generation_sha256']==sha(path);continue
        save(dest,dict(id=row['id'],generation_sha256=sha(path),grade=grade_row(row,result['output'],result['finish_reason'])))
    save(folder/f'grading/shard-{shard:02d}.json',dict(status='complete',questions=len(data)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);run(p.parse_args().index)

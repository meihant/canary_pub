"""Task-specific grading, separate from GPU generation and count calibration."""
import argparse
import ast
import json
from pathlib import Path
import re
import random
from scripts.run_comb_jellies_persistent import atomic_json

POLICY='cross-task-final-section-mathverify-humaneval-ifeval-v1'


def final_section(text):
    # All prompts open Qwen thinking. No closing tag means no final response.
    return text.rsplit('</think>',1)[1].strip() if '</think>' in text else ''


def last_box(text):
    matches=list(re.finditer(r'\\boxed\s*\{',text))
    if not matches:return None
    start=matches[-1].end();depth=1
    for i in range(start,len(text)):
        if text[i]=='{':depth+=1
        elif text[i]=='}':
            depth-=1
            if depth==0:return text[start:i].strip()
    return None


def python_program(final,problem):
    blocks=re.findall(r'```(?:python(?:3)?|py)?[ \t]*\n(.*?)```',final,re.S|re.I)
    if len(blocks)>1:
        matching=[b for b in blocks if re.search(r'\bdef\s+'+re.escape(problem['entry_point'])+r'\s*\(',b)]
        if len(matching)!=1:return None
        code=matching[0]
    elif blocks:code=blocks[0]
    else:code=final
    try:
        tree=ast.parse(code)
        if not any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==problem['entry_point'] for n in tree.body):
            code=problem['prompt']+code
            ast.parse(code)
    except (SyntaxError,ValueError):
        code=problem['prompt']+code
        try:ast.parse(code)
        except (SyntaxError,ValueError):return None
    return code+'\n'+problem['test']+'\ncheck('+problem['entry_point']+')\n'


def grade(row,text,finish_reason,scratch=None):
    final=final_section(text);base=dict(policy=POLICY,finish_reason=finish_reason,final_present=bool(final))
    if row['task']=='gsm8k':
        from scripts.screen_gsm8k import grade as gsm8k_grade
        return gsm8k_grade(text,row['verifier']['answer'],finish_reason)
    if row['task']=='aime2025':
        from math_verify import LatexExtractionConfig,parse
        answer=last_box(final)
        base.update(policy='aime-completed-final-box-exact-integer-v1',prediction=answer)
        if finish_reason!='stop' or answer is None:
            return dict(base,status='incorrect',reason='unfinished_or_missing_final_box')
        parsed=parse('$'+answer+'$',extraction_config=[LatexExtractionConfig()],
            extraction_mode='first_match',fallback_mode='first_match',parsing_timeout=5)
        values=[v for v in parsed if not isinstance(v,str)]
        correct=bool(len(values)==1 and getattr(values[0],'is_number',False)
            and (values[0]-int(row['verifier']['answer'])).is_zero is True)
        return dict(base,status='correct' if correct else 'incorrect')
    if row['task']=='gpqa':
        from scripts.gpqa_dataset import extract_answer
        answer=extract_answer(final)
        return dict(base,status='correct' if answer==row['verifier']['answer'] else 'incorrect',
                    prediction=answer,reason=None if answer else 'missing_final_answer_marker')
    if row['task']=='math500':
        from math_verify import LatexExtractionConfig,parse,verify
        answer=last_box(final)
        if answer is None:return dict(base,status='incorrect',reason='missing_final_box',prediction=None)
        gold=parse('$'+row['verifier']['answer']+'$',extraction_config=[LatexExtractionConfig()],parsing_timeout=5)
        if not gold:raise ValueError('Unparseable MATH gold')
        pred=parse('$'+answer+'$',extraction_config=[LatexExtractionConfig()],parsing_timeout=5)
        correct=bool(pred and verify(gold,pred,timeout_seconds=5))
        return dict(base,status='correct' if correct else 'incorrect',prediction=answer)
    if row['task']=='humaneval':
        from comb_jellies.grading import OT114Grader
        program=python_program(final,row['verifier']) if final else None
        if program is None:return dict(base,status='incorrect',reason='missing_or_invalid_code')
        out,error=OT114Grader(scratch).execute(program,'')
        return dict(base,status='correct' if error is None else 'incorrect',reason=error or 'all_original_tests_passed')
    if row['task']=='ifeval':
        from instruction_following_eval import evaluation_lib
        import langdetect
        langdetect.DetectorFactory.seed=0;random.seed(42)
        inp=evaluation_lib.InputExample(**row['verifier'])
        strict=evaluation_lib.test_instruction_following_strict(inp,{inp.prompt:final})
        random.seed(42)
        loose=evaluation_lib.test_instruction_following_loose(inp,{inp.prompt:final})
        return dict(base,status='correct' if strict.follow_all_instructions else 'incorrect',
            strict_prompt=bool(strict.follow_all_instructions),loose_prompt=bool(loose.follow_all_instructions),
            strict_instructions=[bool(v) for v in strict.follow_instruction_list],
            loose_instructions=[bool(v) for v in loose.follow_instruction_list])
    raise ValueError('Unknown benchmark')


def preflight():
    row=dict(task='gpqa',verifier={'answer':'C'})
    assert grade(row,'Answer: A</think>Answer: C','stop')['status']=='correct'
    assert grade(row,'Answer: C','length')['status']=='incorrect'
    from scripts.ot114_codecheck import preflight as sandbox_preflight
    sandbox_preflight()
    math=dict(task='math500',verifier={'answer':r'\frac{1}{2}'})
    assert grade(math,'reason</think> Answer: \\boxed{0.5}','stop')['status']=='correct'
    problem=dict(prompt='def add(a,b):\n    """Return sum."""\n',entry_point='add',test='def check(candidate):\n    assert candidate(2,3)==5')
    row=dict(task='humaneval',verifier=problem)
    assert grade(row,'reason</think>```python\ndef add(a,b):\n    return a+b\n```','stop')['status']=='correct'
    assert grade(row,'reason</think>```python\ndef add(a,b):\n    return 0\n```','stop')['status']=='incorrect'
    row=dict(task='ifeval',verifier=dict(key=1,prompt='Say apple',instruction_id_list=['keywords:existence'],kwargs=[{'keywords':['apple']}]))
    assert grade(row,'reason</think>apple','stop')['strict_prompt']
    assert not grade(row,'reason</think>pear','stop')['strict_prompt']
    from instruction_following_eval import instructions_util
    assert instructions_util.count_words('One two three.')==3
    assert instructions_util.count_sentences('First sentence. Second sentence.')==2
    print('CROSS_TASK_GRADING_PREFLIGHT_PASSED',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path);p.add_argument('--preflight',action='store_true');p.add_argument('--index',type=int,default=0)
    a=p.parse_args()
    if a.preflight:preflight();return
    from scripts.gsm8k_official_baselines import verify
    from comb_jellies.data import read_jsonl,sha256
    plan=verify(a.study);task=plan['tasks'][a.index]
    expected={r['id']:r for r in read_jsonl(a.study/f'input/{task}/test.jsonl')}
    for policy,seed in plan['variants']:
        variant=f'{policy}-{seed}';folder=a.study/f'artifacts/evaluation/{task}/{variant}'
        records=[json.loads(f.read_text()) for f in folder.glob('shard-*/*.json')]
        assert len(records)==len(expected) and {r['id'] for r in records}==set(expected)
        for record in records:
            dest=a.study/f'artifacts/grades/{task}/{variant}/{record["id"]}.json'
            source=folder/f'shard-{record["shard"]:02d}/{record["id"]}.json'
            if dest.exists():
                assert json.loads(dest.read_text())['generation_sha256']==sha256(source);continue
            result=grade(expected[record['id']],record['output'],record['finish_reason'],a.study/'artifacts/code_scratch')
            atomic_json(dest,dict(id=record['id'],grade=result,generation_sha256=sha256(source)))
        print(json.dumps(dict(event='graded',task=task,variant=variant,questions=len(records))),flush=True)
    atomic_json(a.study/f'grading/{task}.json',dict(status='complete',questions=len(expected),policy=POLICY))


if __name__=='__main__':main()

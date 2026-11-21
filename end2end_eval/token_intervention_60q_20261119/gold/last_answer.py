"""User-approved last-candidate selection; never select by verifier outcome."""
import re

POLICY = 'last_final_candidate_v1'
FENCES = re.compile(r'^\s*```([^\n`]*)\n(.*?)^\s*```[ \t]*$', re.S | re.M)

def select(output, is_code):
    from verifier_common import final_answer, boxes
    final, error = final_answer(output['output'], output['finish_reason'])
    metadata = dict(policy=POLICY, changed=False, candidate_count=0)
    if error:
        return output, dict(metadata, selection_skipped=error)
    if is_code:
        fences = FENCES.findall(final)
        explicit = [body for lang, body in fences if lang.strip().lower() in ('python', 'python3', 'py')]
        candidates = explicit if explicit else [body for lang, body in fences if not lang.strip()]
        kind = 'last_python_code_block' if explicit else 'last_unlabeled_code_block'
    else:
        candidates = boxes(final)
        kind = 'last_boxed_final_answer'
    metadata.update(candidate_count=len(candidates), kind=kind)
    if len(candidates) <= 1:
        return output, metadata
    last = candidates[-1]
    replacement = '```python\n' + last.rstrip('\n') + '\n```' if is_code else '\\boxed{' + last + '}'
    metadata.update(changed=True, selected_index=len(candidates)-1, selected_candidate=last)
    return dict(output, output='<think></think>' + replacement), metadata

def selftest():
    def out(s):return dict(output='<think>\\boxed{999}</think>'+s,finish_reason='stop')
    r,m=select(out(r'First \boxed{2}. Final \boxed{3}.'),False)
    assert r['output']=='<think></think>\\boxed{3}' and m['candidate_count']==2
    r,m=select(out('```python\nprint(2)\n```\n```python\nprint(\n```'),True)
    assert 'print(\n' in r['output'] and m['selected_index']==1  # Invalid last code is still selected.
    r,m=select(out('```python\nprint(2)\n```\n```text\nsample output\n```'),True)
    assert not m['changed'] and m['candidate_count']==1
    original=out(r'\boxed{2}');r,m=select(original,False)
    assert r==original and not m['changed'] and m['candidate_count']==1
    original=dict(output='<think></think>\\boxed{2} \\boxed{3}',finish_reason='length')
    r,m=select(original,False);assert r==original and not m['changed']
    original=out(r'\boxed{2} then \boxed{');r,m=select(original,False)
    assert r==original and not m['changed']  # Do not silently skip a malformed final box.


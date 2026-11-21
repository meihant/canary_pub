"""Extract an explicit numeric RHS without changing the model's claimed answer."""
import re

POLICY = 'boxed_arithmetic_numeric_rhs_v1'

def candidate(output, grade):
    if grade.get('reason') != 'scalar_parse_failed':
        return None
    from verifier_common import final_answer, boxes
    final, error = final_answer(output['output'], output['finish_reason'])
    if error:
        return None
    values = boxes(final)
    if not values or values[-1].count('=') != 1:
        return None
    lhs, rhs = (s.strip() for s in values[-1].split('='))
    # Only a purely numeric arithmetic expression followed by a claimed number.
    # Do not solve equations, add missing code, or select by reference correctness.
    if not re.fullmatch(r'[0-9\s+*/().\-]+', lhs) or not re.search(r'\d', lhs):
        return None
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:\s*/\s*[+-]?\d+)?', rhs):
        return None
    return dict(output, output='<think></think>\\boxed{' + rhs + '}')

def assess_with_repair(assessor, row, output, ctx):
    grade = assessor(row, output, ctx)
    fixed = candidate(output, grade)
    if fixed is None:
        if grade.get('reason') == 'scalar_parse_failed':
            grade = dict(grade, answer_extraction_repair_checked=POLICY)
        return grade
    repaired = assessor(row, fixed, ctx)
    return dict(repaired, answer_extraction_repair_checked=POLICY,
                answer_extraction_rule=POLICY, extracted_answer=fixed['output'],
                grade_before_answer_repair=grade)


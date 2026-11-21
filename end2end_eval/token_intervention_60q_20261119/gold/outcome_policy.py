"""Three outcome classes; only verified correct is binary positive."""
POLICY = 'three_outcomes_verified_correct_positive_v2'
EXTRACTION_REASONS = frozenset({
    'no_single_python_code_block', 'no_unambiguous_single_final_answer',
    'no_single_final_box', 'scalar_parse_failed', 'no_final_answer',
    'missing_final_answer', 'missing_think_close',
})

def apply(grade):
    result = dict(grade)
    reason = result.get('reason', '')
    if reason == 'generation_context_limit':
        status, category = 'unknown', 'context_limit'
    elif result['status'] == 'correct':
        status, category = 'correct', 'correct'
    else:
        status, category = 'incorrect', 'incorrect'
    if result['status'] != status:
        result.setdefault('status_before_outcome_policy', result['status'])
    result.update(status=status, outcome_class=category, useful_label=int(category=='correct'),
                  outcome_policy=POLICY)
    return result

def selftest():
    cases = [('correct','exact_scalar_equivalence','correct'),
             ('incorrect','generation_context_limit','context_limit'),
             ('unknown','no_single_python_code_block','incorrect'),
             ('incorrect','scalar_parse_failed','incorrect'),
             ('unknown','dependency_or_environment_error','incorrect'),
             ('incorrect','candidate_exception_SyntaxError','incorrect')]
    for status, reason, expected in cases:
        old = dict(status=status, reason=reason)
        new = apply(old)
        assert new['outcome_class'] == expected and new['useful_label'] == int(expected=='correct')
        assert apply(new) == new and old == dict(status=status, reason=reason)

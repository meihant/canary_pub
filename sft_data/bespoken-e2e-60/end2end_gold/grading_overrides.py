"""Explicit user decision for two previously unclassified failure reasons."""
POLICY = 'parse_failure_and_nonzero_exit_incorrect_v1'
REASONS = frozenset({'scalar_parse_failed', 'unclassified_nonzero_exit'})

def apply(grade):
    result = dict(grade)
    if result.get('status') == 'unknown' and result.get('reason') in REASONS:
        result.update(status='incorrect', original_status_before_failure_policy='unknown',
                      explicit_failure_policy=POLICY)
    return result

def selftest():
    for reason in REASONS:
        old = dict(status='unknown', reason=reason)
        new = apply(old)
        assert old['status'] == 'unknown' and new['status'] == 'incorrect'
        assert new['reason'] == reason and new['explicit_failure_policy'] == POLICY
        assert apply(new) == new
    for reason in ['no_single_python_code_block', 'grader_timeout', 'grader_exception']:
        old = dict(status='unknown', reason=reason)
        assert apply(old) == old


"""Prompt and grading identities shared by screening, routing, and evaluation."""


def grading_policy(task):
    if task == 'gsm8k':
        from scripts.screen_gsm8k import POLICY
        return POLICY
    if task != 'ot114':
        raise ValueError('Unknown routing task')
    return 'ot114-strict-scalar-stdio-v2'


def prompt_suffix(task, row):
    if row.get('task', 'ot114') != task:
        raise ValueError('Question task does not match decoder task')
    if task == 'gsm8k':
        from scripts.screen_gsm8k import SUFFIX
        return SUFFIX
    return ('\nPut your final answer in a single \\boxed{...}.' if row['domain'] == 'math'
            else '\nSolve using Python 3. Read from standard input and write to standard output. '
                 'Return the complete program in one ```python code block.')

"""General deterministic grading: final validated rules and extraction policy.

Input references/tests are data, never hard-coded question IDs. See ../README.md.
"""
import argparse
import ast
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation

POLICY_VERSION = 'deterministic-engineering-last-answer-three-outcomes-v1'

PROOF = re.compile(r'\b(prove|proof|show that|demonstrate|justify|explain|derive|construction|construct|draw|sketch)\b|证明|说明理由', re.I)


MULTIPART = re.compile(r'\([a-d1-4]\)|(?:^|\n)\s*[a-d1-4][.)]\s|\\(?:text|mathrm)\{[a-d1-4]\}', re.I)


FLEXIBLE_CODE = re.compile(r'\b(interactive|output (?:any|one of)|print (?:any|one of)|any (?:valid|correct|suitable)|(?:absolute|relative) error|(?:print|output|return)[^.\n]{0,100}in any order|special judge)\b', re.I)


NONUNIQUE_CODE = re.compile(
    r'\b(?:multiple|several|many) (?:possible |correct |valid )?(?:answers|solutions)\b'
    r'|\b(?:print|output|return)[^.\n]{0,160}\bany\b'
    r'|\bany (?:one|of them|of the possible)[^.\n]{0,100}(?:accept|solution|path|answer)'
    r'|\b(?:answer|solution|output) (?:is |are )?not unique\b', re.I)


CASE_VARIANTS = re.compile(
    r'case[ -]insensitive|(?:print|output|answer)[^.\n]{0,100}(?:upper[ -]?case.{0,15}lower[ -]?case|lower[ -]?case.{0,15}upper[ -]?case)'
    r'|\bany case\b|\bregardless of (?:the )?case\b|\bcase does not matter\b', re.I)


FUNCTION_TASK = re.compile(
    r"\byou (?:do not|don't|don’t) need to (?:read|take) input\b"
    r'|\bcomplete (?:the|a) function\b|\bfunction only\b|\bdo not write (?:the )?main\b', re.I)


MISSING_IMAGE = re.compile(r'<image>|!\[[^\]]*\]\([^)]+\)|\\includegraphics', re.I)


def boxes(text):
    found = []
    for match in re.finditer(r'\\boxed\s*\{', text):
        start = match.end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if not depth:
                    found.append(text[start:i].strip())
                    break
        else:
            return []
    return found


def scalar(value):
    """Parse only finite, real, closed scalar expressions. Never extract a last number."""
    from math_verify import LatexExtractionConfig, parse
    import sympy
    if not value or len(value) > 256:
        return None
    # No prose, units, variables, relations, sets or multiple answers.
    commands = re.findall(r'\\([a-zA-Z]+)', value)
    allowed = {'frac', 'dfrac', 'tfrac', 'sqrt', 'pi', 'cdot', 'times', 'div',
               'left', 'right', 'log', 'ln', 'sin', 'cos', 'tan', 'exp', 'binom'}
    if set(commands) - allowed:
        return None
    rest = re.sub(r'\\[a-zA-Z]+', '', value)
    rest = re.sub(r'\\[,!; ]', '', rest)
    if not re.fullmatch(r'[\d\s{}().+*/^_!\-]+', rest):
        return None
    try:
        parsed = parse('$' + value + '$', extraction_config=[LatexExtractionConfig()],
                       fallback_mode='no_fallback', parsing_timeout=2)
        if len(parsed) != 1:
            return None
        result = parsed[0]
        if (not isinstance(result, sympy.Expr) or result.free_symbols
                or result.is_real is not True or result.is_finite is not True):
            return None
        return result
    except Exception:
        return None


def text_fixture(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return '\n'.join(value) + '\n'
    return None


CASE_PERMISSION = re.compile(
    r'\bYou can print each letter in any case\s*\(upper or lower\)\.?'
    r'|\b(?:The )?(?:output|answer)(?: comparison)? is case[ -]insensitive\.?', re.I)


def eligibility(row):
    """Return (verifier metadata, exclusion reason), without using teacher answers."""
    domain, question = row['domain'], row['problem']
    if domain in ('math', 'code') and MISSING_IMAGE.search(question):
        return None, 'requires_image_not_in_text_input'
    if domain == 'math':
        if PROOF.search(question):
            return None, 'proof_or_explanation'
        if MULTIPART.search(question) or question.count('?') > 1:
            return None, 'multipart_or_ambiguous_request'
        answers = boxes(row.get('ground_truth_solution') or '')
        if len(answers) != 1:
            return None, 'no_single_explicit_gold_box'
        parsed = scalar(answers[0])
        if parsed is None:
            return None, 'gold_not_supported_closed_scalar'
        return {'kind': 'exact_scalar', 'gold': answers[0], 'canonical_gold': str(parsed)}, None
    if domain == 'code':
        case_insensitive = bool(CASE_PERMISSION.search(question))
        # Remove only an explicit output-case permission before checking for
        # arbitrary/multiple valid outputs. Do not relax other "any" clauses.
        checker_question = CASE_PERMISSION.sub('', question)
        if FLEXIBLE_CODE.search(checker_question):
            return None, 'interactive_or_nonunique_or_float_output'
        if NONUNIQUE_CODE.search(checker_question):
            return None, 'possible_nonunique_output'
        if CASE_VARIANTS.search(checker_question):
            return None, 'case_rules_need_source_checker'
        if (row.get('starter_code') or '').strip() or FUNCTION_TASK.search(question):
            return None, 'function_fixture_needs_source_adapter'
        try:
            tests = json.loads(row.get('test_cases') or '')
        except (ValueError, TypeError):
            return None, 'invalid_tests'
        if not isinstance(tests, dict) or tests.get('fn_name'):
            # Function-call fixtures mix literal and JSON-encoded arguments.
            # Exclude until a source-specific adapter has been validated.
            return None, 'function_fixture_needs_source_adapter'
        inputs, outputs = tests.get('inputs'), tests.get('outputs')
        if (not isinstance(inputs, list) or not isinstance(outputs, list)
                or not inputs or len(inputs) != len(outputs)):
            return None, 'empty_or_misaligned_tests'
        normalized = []
        for inp, out in zip(inputs, outputs):
            inp, out = text_fixture(inp), text_fixture(out)
            if inp is None or out is None or not out.strip():
                return None, 'unsupported_io_fixture'
            if re.search(r'(?<!\w)[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)(?!\w)', out):
                return None, 'float_output_without_explicit_checker'
            normalized.append({'input': inp, 'output': out,
                               'case_insensitive': case_insensitive})
        return {'kind': 'stdio_tests', 'tests': normalized,
                'comparison': ('case-insensitive' if case_insensitive else 'case-sensitive')
                              + ' whitespace-token equality; all supplied tests'}, None
    return None, 'outside_math_code_or_missing_gold'


def final_answer(output, finish_reason):
    if finish_reason != 'stop':
        return None, 'generation_not_finished'
    if '</think>' not in output:
        return None, 'missing_thinking_end'
    final = re.sub(r'<\|[^>]+\|>', '', output.rsplit('</think>', 1)[1]).strip()
    return (final, None) if final else (None, 'empty_final')


def grade_math(final, gold):
    from math_verify.utils import timeout
    answers = boxes(final)
    if len(answers) != 1:
        return {'status': 'unknown', 'reason': 'no_single_final_box'}
    prediction, expected = scalar(answers[0]), scalar(gold)
    if prediction is None or expected is None:
        return {'status': 'unknown', 'reason': 'scalar_parse_failed'}
    try:
        same = timeout(timeout_seconds=3)(lambda: (prediction - expected).equals(0))()
    except Exception:
        same = None
    status = 'correct' if same is True else ('incorrect' if same is False else 'unknown')
    return {'status': status, 'reason': 'exact_scalar_equivalence',
            'prediction': answers[0], 'gold': gold}


def math_grade(row):
    from math_verify import parse,verify,LatexExtractionConfig
    import sympy as s
    unknown=lambda reason:dict(status='unknown',method='math_verify',reason=reason)
    if row['category'] in ('proof','open_ended'):
        return unknown('requires_semantic_or_proof_review')
    # Do not align multiple boxed equations or subanswers by positional guessing.
    gold=boxes(row['reference']);pred=boxes(row['answer'])
    if row.get('control_gold'):
        gold=[row['control_gold']]
    if len(gold)!=1 or len(pred)!=1:
        return unknown('no_unambiguous_single_final_answer')
    if row['category']=='multipart':
        return unknown('subpart_answer_alignment_required')
    if len(gold[0])>4000 or len(pred[0])>4000:
        return unknown('oversize_answer')
    parsed=[]
    for text in [gold[0],pred[0]]:
        value=parse('$'+text+'$',extraction_config=[LatexExtractionConfig()],fallback_mode='no_fallback',parsing_timeout=3)
        if len(value)!=1 or isinstance(value[0],str):return unknown('symbolic_parse_failed')
        parsed.append(value[0])
    a,b=parsed
    evidence=dict(gold=gold[0],prediction=pred[0],reference_kind='independent_scalar_gold' if row.get('control_gold') else 'source_teacher_final_answer')
    if verify([a],[b],strict=True,timeout_seconds=5):
        return dict(status='correct',method='math_verify',reason='symbolic_equivalence',**evidence)
    # A generic verify(False) is not a proof of inequality. Require a decisive
    # symbolic result for supported scalar/set cases; otherwise let judge inspect.
    unequal=False
    if isinstance(a,s.Expr) and isinstance(b,s.Expr) and not a.free_symbols and not b.free_symbols:
        unequal=(a-b).equals(0) is False
    elif isinstance(a,s.Set) and isinstance(b,s.Set) and not a.free_symbols and not b.free_symbols:
        diff=s.SymmetricDifference(a,b)
        unequal=diff.is_empty is False
    if unequal:
        return dict(status='incorrect',method='math_verify',reason='decisive_symbolic_inequality',**evidence)
    return dict(**unknown('equivalence_not_established'),**evidence)


def normalize_choice(text):
    # Formatting only: do not extract a letter from prose or combined answers.
    for _ in range(4):
        text = re.sub(r'\\(?:textbf|text|mathrm|mathbf)\s*\{([^{}]*)\}', r'\1', text)
    text = text.strip()
    m = re.fullmatch(r'([A-E])|\(\s*([A-E])\s*\)', text)
    return (m[1] or m[2]) if m else None


def option_labels(question):
    question = re.sub(r'\[asy\].*?\[/asy\]', '', question, flags=re.S)
    matches = re.findall(r'(?<![A-Za-z])\(\s*([A-E])\s*\)|(?<![A-Za-z])([A-E])[.:)]\s', question)
    labels = [a or b for a, b in matches]
    return labels if labels in [list('ABC'), list('ABCD'), list('ABCDE')] else None


def matrix_compare(gold, prediction):
    from math_verify import parse, LatexExtractionConfig
    import sympy as s
    matrices = []
    for text in (gold, prediction):
        if len(text) > 4000:
            return None
        values = parse('$' + text + '$', extraction_config=[LatexExtractionConfig()],
                       fallback_mode='no_fallback', parsing_timeout=3)
        if len(values) != 1 or not isinstance(values[0], s.MatrixBase):
            return None
        value = values[0]
        if value.free_symbols or not all(x.is_finite is True for x in value):
            return None
        matrices.append(value)
    a, b = matrices
    if a.shape != b.shape:
        return dict(status='incorrect', reason='closed_matrix_shape_mismatch')
    equalities = [(x - y).equals(0) for x, y in zip(a, b)]
    if False in equalities:
        i = equalities.index(False)
        return dict(status='incorrect', reason='closed_matrix_unequal_entry',
                    entry=[i // a.cols, i % a.cols], gold_entry=str(a[i]), prediction_entry=str(b[i]))
    if all(x is True for x in equalities):
        return dict(status='correct', reason='closed_matrix_equal_entries')
    return None


def unwrap(text):
    for _ in range(5):
        text = re.sub(r'\\(?:textbf|text|mathrm|mathbf)\s*\{([^{}]*)\}', r'\1', text)
    return text


def answer_region(text):
    # A labelled final-answer section must be the last such section.
    matches = list(re.finditer(r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:the\s+)?final\s+answer\b[^\n]*', text))
    return text[matches[-1].start():] if matches else None


def math_adapter(row):
    question, answer, reference = row['problem'], row['answer'], row['reference']
    pred, gold = boxes(answer), boxes(reference)
    labels = option_labels(unwrap(question))
    if labels:
        option_values = numeric_options(question, labels)
        # The final boxed letter must agree with every other boxed letter. Numeric
        # intermediate boxes are not competing option labels.
        def final_option(values):
            letters = {normalize_choice(unwrap(v)) for v in values} & set(labels)
            last = normalize_choice(unwrap(values[-1])) if values else None
            if len(letters) == 1 and last in letters:
                return last
            if not letters and values and option_values:
                value = scalar(values[-1])
                if value is not None:
                    matched = [label for label, option in option_values.items() if (value-option).equals(0) is True]
                    if len(matched) == 1:
                        return matched[0]
            return None
        a, b = final_option(pred), final_option(gold)
        if a and b:
            return dict(status='correct' if a == b else 'incorrect',
                        reason='unique_final_option_letter', prediction=a, gold=b,
                        method='explicit_choice_format_adapter')
        return None
    # Do not interpret a multi-part response as a single scalar answer.
    if re.search(r'\b(prove|show that|justify|explain)\b', question, re.I):
        return None
    if len(re.findall(r'\([a-d1-4]\)|(?:^|\n)\s*[a-d1-4][.)]\s', question, re.I)) >= 2:
        return None
    if re.search(r'enter (?:all|the possible|the) [^.\n]{0,100}separated by commas', question, re.I):
        # Only accept final paragraphs consisting entirely of boxes and separators.
        # Collecting every intermediate box in a derivation would invent answers.
        def final_set(text):
            paragraph = text.strip().split('\n\n')[-1]
            values = boxes(paragraph)
            if not values:
                return None
            residue = paragraph
            for value in values:
                residue = residue.replace('\\boxed{' + value + '}', '')
            residue = re.sub(r'\\(?:\[|\]|\(|\)|,|;|!|quad|qquad|text\{(?:and|or)\})|\b(?:and|or)\b', '', residue)
            if residue.strip(' \n\t,$.*:'):
                return None
            parsed = []
            for value in values:
                for part in value.split(','):
                    v = scalar(part.strip())
                    if v is None:
                        return None
                    parsed.append(v)
            import sympy as s
            return s.FiniteSet(*parsed)
        a, b = final_set(answer), final_set(reference)
        if a is not None and b is not None:
            diff = a.symmetric_difference(b)
            if diff.is_empty in (True, False):
                return dict(status='correct' if diff.is_empty else 'incorrect',
                            reason='explicit_final_solution_set', method='closed_finite_set',
                            prediction=str(a), gold=str(b))
        return None
    p, g = list(dict.fromkeys(pred)), list(dict.fromkeys(gold))
    if len(p) != 1:
        final = answer_region(answer) or terminal_box(answer)
        p = list(dict.fromkeys(boxes(final))) if final else []
    if len(g) != 1:
        final = answer_region(reference) or terminal_box(reference)
        g = list(dict.fromkeys(boxes(final))) if final else []
    if len(p) != 1 or len(g) != 1:
        return None
    witness = modular_inequality(g[0], p[0])
    if row['old_grade']['reason'] == 'rule_timeout_or_error' and witness:
        return dict(status='incorrect', reason='exact_integer_modular_inequality',
                    method='integer_expression_modular_witness', gold=g[0], prediction=p[0], **witness)
    result = math_grade(dict(category='scalar_expression', answer='\\boxed{' + p[0] + '}',
                             reference='\\boxed{' + g[0] + '}'))
    if result['status'] != 'unknown':
        result['method'] = 'explicit_final_math_verify'
        return result
    return None


def terminal_box(text):
    paragraph = text.strip().split('\n\n')[-1]
    values = boxes(paragraph)
    if len(values) != 1:
        return None
    rest = paragraph.replace('\\boxed{' + values[0] + '}', '')
    rest = re.sub(r'\\[\[\]()]', '', rest)
    return paragraph if not rest.strip(' \n\t$.*') else None


def numeric_options(question, labels):
    text = unwrap(question)
    matches = list(re.finditer(r'(?<![A-Za-z])\(\s*([A-E])\s*\)|(?<![A-Za-z])([A-E])[.:)]\s', text))
    if len(matches) != len(labels):
        return None
    values = {}
    for i, m in enumerate(matches):
        value = text[m.end():matches[i+1].start() if i+1 < len(matches) else len(text)]
        value = re.sub(r'\\(?:qquad|quad|,|;|:|!)', '', value).strip(' \n\t$~')
        parsed = scalar(value)
        if parsed is None:
            return None
        values[labels[i]] = parsed
    return values


def modular_inequality(gold, prediction):
    # Exact unequal residues prove integer expressions differ, without expanding
    # enormous powers. Euler reduction is used only for coprime bases.
    def tree(text):
        if not re.fullmatch(r'[\d\s{}()^+*\-]+', text) or len(text) > 300:
            raise ValueError('not supported integer arithmetic')
        return ast.parse(text.replace('^', '**').replace('{', '(').replace('}', ')'), mode='eval').body
    def small(n):
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value if abs(n.value) <= 10000 else None
        if isinstance(n, ast.BinOp):
            a, b = small(n.left), small(n.right)
            if a is None or b is None:
                return None
            if isinstance(n.op, ast.Add): v = a+b
            elif isinstance(n.op, ast.Sub): v = a-b
            elif isinstance(n.op, ast.Mult): v = a*b
            elif isinstance(n.op, ast.Pow) and 0 <= b <= 20 and abs(a) <= 10000: v = a**b
            else: return None
            return v if abs(v) <= 10000 else None
        return None
    def nonnegative(n):
        value = small(n)
        if value is not None:
            return value >= 0
        return isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Mult, ast.Pow)) and nonnegative(n.left) and nonnegative(n.right)
    def residue(n, modulus):
        if modulus == 1:
            return 0
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value % modulus
        if not isinstance(n, ast.BinOp):
            raise ValueError('unsupported integer expression')
        a = residue(n.left, modulus)
        if isinstance(n.op, ast.Pow):
            if not nonnegative(n.right):
                raise ValueError('exponent not a known nonnegative integer')
            exponent = small(n.right)
            if exponent is not None:
                return pow(a, exponent, modulus)
            if math.gcd(a, modulus) != 1:
                raise ValueError('Euler reduction not applicable')
            phi = sum(math.gcd(i, modulus) == 1 for i in range(1, modulus))
            return pow(a, residue(n.right, phi), modulus)
        b = residue(n.right, modulus)
        if isinstance(n.op, ast.Add): return (a+b) % modulus
        if isinstance(n.op, ast.Sub): return (a-b) % modulus
        if isinstance(n.op, ast.Mult): return (a*b) % modulus
        raise ValueError('unsupported arithmetic operator')
    try:
        a, b = tree(gold), tree(prediction)
        for modulus in (2, 3, 5, 7, 11, 13, 17, 19, 23):
            try:
                x, y = residue(a, modulus), residue(b, modulus)
            except ValueError:
                continue
            if x != y:
                return dict(modulus=modulus, gold_residue=x, prediction_residue=y)
    except (ValueError, SyntaxError, RecursionError):
        pass
    return None


FENCES = re.compile(r'^\s*(`{3,}|~{3,})([^\n`~]*)\n(.*?)^\s*\1[ \t]*$', re.S | re.M)


def code_adapter(answer):
    blocks = [(m, m[3]) for m in FENCES.finditer(answer)
              if m[2].strip().lower() in ('python', 'python3', 'py', '')]
    if not blocks:
        try:
            tree = ast.parse(answer)
        except SyntaxError:
            return None, 'no_executable_python_extracted'
        if any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)) for n in tree.body):
            return answer, 'raw_complete_python'
        return None, 'no_executable_python_extracted'
    explicit = [(m, b) for m, b in blocks if m[2].strip()]
    if explicit:
        blocks = explicit
    unique = {b.strip(): b for _, b in blocks}
    if len(unique) == 1:
        return next(iter(unique.values())), 'unique_or_identical_code_blocks'
    def independent(body):
        def bindings(tree):
            result = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            result.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
            result.update(n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)))
            for n in ast.walk(tree):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    result.update(a.asname or a.name.split('.')[0] for a in n.names)
            return result
        try:
            tree = ast.parse(body)
        except SyntaxError:
            return True
        loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        missing = loads - bindings(tree)
        for _, other in blocks:
            if other == body:
                continue
            try:
                other_bindings = bindings(ast.parse(other))
            except SyntaxError:
                continue
            if missing & other_bindings:
                return False
        return True
    labelled = []
    for m, body in blocks:
        before = answer[:m.start()]
        headings = list(re.finditer(r'(?im)^\s*#{1,6}\s+([^\n]+)', before))
        if headings and re.search(r'\bfinal (?:answer|code|implementation|solution)\b', headings[-1][1], re.I):
            try:
                tree = ast.parse(body)
            except SyntaxError:
                # Preserve syntax errors if this is explicitly the final program.
                labelled.append(body)
                continue
            if tree.body:
                labelled.append(body)
    if len(labelled) == 1:
        return (labelled[0], 'explicit_final_program') if independent(labelled[0]) else (None, 'selected_program_depends_on_other_blocks')
    # A unique full program with both input and a top-level invocation can be
    # distinguished from examples/formulas. No concatenation of separate blocks.
    programs = []
    for _, body in blocks:
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue
        reads = any(isinstance(n, ast.Call) and
                    (isinstance(n.func, ast.Name) and n.func.id == 'input' or
                     isinstance(n.func, ast.Attribute) and n.func.attr in ('read', 'readline', 'readlines'))
                    for n in ast.walk(tree))
        invoked = any(isinstance(n, (ast.If, ast.For, ast.While, ast.With)) or
                      isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) for n in tree.body)
        if reads and invoked:
            programs.append(body)
    if len(programs) == 1:
        return (programs[0], 'unique_complete_stdio_program') if independent(programs[0]) else (None, 'selected_program_depends_on_other_blocks')
    return None, 'multiple_programs_or_fragmented_solution'


def output_section(question):
    m = re.search(r'(?im)^\s*[-# ]*Output(?: Format)?\s*[-: ]*$', question)
    if not m:
        return None
    tail = question[m.end():]
    return re.split(r'(?im)^\s*[-# ]*(?:Examples?|Sample|Constraints|Input|Note)\b', tail)[0]


def comparison_policy(question, outputs):
    section = output_section(question)
    if not section:
        return None
    lower = section.lower()
    if re.search(r'\binteractive\b', question, re.I):
        return None
    insensitive = bool(re.search(r'case[ -]insensitive|(?:uppercase|upper case).{0,45}(?:lowercase|lower case)|(?:lowercase|lower case).{0,45}(?:uppercase|upper case)|in any case', lower))
    tokens = [v for output in outputs for v in output.split()]
    binary = bool(tokens) and set(v.upper() for v in tokens) <= {'YES', 'NO'} and re.search(r'\byes\b', lower) and re.search(r'\bno\b', lower)
    if not binary and (NONUNIQUE_CODE.search(question) or re.search(r'in any order|any (?:valid|correct|suitable)|multiple (?:possible )?(?:answers|solutions)', question, re.I)):
        return None
    policy = dict(mode='tokens', case_insensitive=insensitive)
    # Tolerance must be explicitly stated, never infer a default epsilon.
    compact = re.sub(r'\\(?:mathbf|text|mathrm)\{([^{}]*)\}', r'\1', section)
    compact = compact.replace('$', '').replace('{', '').replace('}', '')
    eps = re.findall(r'(?:10\^\s*-(\d+)|1[eE]-(\d+))', compact)
    if eps and len(set(a or b for a, b in eps)) == 1 and ('error' in lower or 'differ' in lower or 'within' in lower):
        mode = 'absolute_relative' if re.search(r'absolute (?:or|and) relative', lower) else 'absolute' if 'relative' not in lower else None
        if mode:
            policy.update(mode=mode, epsilon=str(Decimal(10) ** -int(eps[0][0] or eps[0][1])))
            return policy
    has_float = any(re.search(r'(?<!\w)[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)(?!\w)', token) for token in tokens)
    if has_float:
        return None
    if FLEXIBLE_CODE.search(question) and not binary:
        return None
    return policy


def compare_output(actual, expected, policy):
    a, b = actual.split(), expected.split()
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if policy['mode'] == 'tokens':
            if (x.casefold() if policy.get('case_insensitive') else x) != (y.casefold() if policy.get('case_insensitive') else y):
                return False
            continue
        try:
            xv, yv = Decimal(x), Decimal(y)
        except InvalidOperation:
            if x != y:
                return False
            continue
        if not xv.is_finite() or not yv.is_finite():
            return False
        epsilon = Decimal(policy['epsilon'])
        bound = epsilon * max(Decimal(1), abs(yv)) if policy['mode'] == 'absolute_relative' else epsilon
        if abs(xv-yv) > bound:
            return False
    return True


def source_fixture(source, prompt):
    raw = source['input_output']
    raw = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(raw, dict) or not raw.get('inputs') or len(raw['inputs']) != len(raw.get('outputs', [])):
        return None, 'invalid_original_tests'
    question = source['question']
    if MISSING_IMAGE.search(question):
        return None, 'original_prompt_requires_image'
    if raw.get('fn_name'):
        return function_fixture(source, raw)
    if FUNCTION_TASK.search(question):
        return named_function_fixture(source, raw)
    inputs, outputs = [text_fixture(v) for v in raw['inputs']], [text_fixture(v) for v in raw['outputs']]
    if any(v is None for v in inputs + outputs):
        return None, 'original_io_encoding_unsupported'
    verifier, _ = eligibility(dict(domain='code', problem=question, starter_code='', test_cases=json.dumps(raw)))
    policy = dict(mode='tokens', case_insensitive=verifier['tests'][0].get('case_insensitive', False)) if verifier else comparison_policy(question, outputs)
    if policy is None:
        return None, 'special_checker_or_precision_spec_required'
    return dict(kind='stdio', policy=policy, tests=[dict(input=i, output=o) for i, o in zip(inputs, outputs)]), None


def function_fixture(source, raw):
    # Use source function tests only when corroborated by a literal example in the
    # statement. This avoids ambiguous JSON-in-string and singleton-list encodings.
    starter = source.get('starter_code') or ''
    sig = re.search(r'def\s+' + re.escape(raw['fn_name']) + r'\s*\(([^)]*)\)', starter)
    if not sig:
        return None, 'function_signature_missing'
    names = re.findall(r'(?:^|,)\s*([A-Za-z_]\w*)\s*(?=:|,|$)', sig[1])
    names = [name for name in names if name != 'self']
    tests = []
    examples = re.findall(r'Input:\s*([^\n]+)\s*\nOutput:\s*([^\n]+)', source['question'])
    for inp, out in examples:
        try:
            call = ast.parse('_f(' + inp + ')', mode='eval').body
            if not isinstance(call, ast.Call) or call.args or set(k.arg for k in call.keywords) != set(names):
                continue
            vals = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            args = [vals[name] for name in names]
            expected = ast.literal_eval(re.sub(r'\btrue\b', 'True', re.sub(r'\bfalse\b', 'False', out)))
        except (SyntaxError, ValueError, TypeError):
            continue
        if type(expected) not in (int, bool, str):
            continue
        if any(i == args and type(o) is type(expected) and o == expected for i, o in zip(raw['inputs'], raw['outputs'])):
            tests.append(dict(args=args, expected=expected))
    if not tests:
        return None, 'function_tests_not_corroborated_by_literal_examples'
    return dict(kind='function', fn_name=raw['fn_name'], tests=tests,
                original_tests_total=len(raw['inputs']), coverage='original tests corroborated by statement examples'), None


def named_function_fixture(source, raw):
    signatures = re.findall(r'def\s+(\w+)\s*\(([^)]*)\)', source.get('starter_code') or '')
    if len(signatures) != 1:
        return None, 'function_signature_or_argument_parser_required'
    fn, signature = signatures[0]
    names = [part.split(':')[0].strip() for part in signature.split(',')]
    names = [name for name in names if name != 'self']
    if not names or not all(re.fullmatch(r'[A-Za-z_]\w*', name) for name in names):
        return None, 'unsupported_function_signature'
    def named_args(text):
        if not isinstance(text, str):
            return None
        text = text.replace('\\r', '\r').replace('\\n', '\n')
        matches = list(re.finditer(r'\b([A-Za-z_]\w*)\s*(?:\[\s*\])*\s*=', text))
        if not matches or text[:matches[0].start()].strip():
            return None
        values = {}
        for i, match in enumerate(matches):
            fragment = text[match.end():matches[i+1].start() if i+1 < len(matches) else len(text)].strip().rstrip(',').strip()
            try:
                value = ast.literal_eval(fragment)
            except (SyntaxError, ValueError, TypeError):
                return None
            # Sets/tuples/custom objects need their own source adapter.
            def supported(v):
                return type(v) in (str, int, bool) or isinstance(v, list) and all(supported(a) for a in v)
            if not supported(value) or match[1].casefold() in values:
                return None
            values[match[1].casefold()] = value
        if set(values) != {n.casefold() for n in names}:
            return None
        return [values[name.casefold()] for name in names]
    tests = []
    for inp, out in zip(raw['inputs'], raw['outputs']):
        args = named_args(inp)
        if args is None or not isinstance(out, str):
            continue
        try:
            expected = ast.literal_eval(out.strip())
        except (SyntaxError, ValueError, TypeError):
            continue
        if type(expected) not in (int, str, bool):
            continue
        # Require the named input to occur literally (modulo whitespace) in the
        # source statement. The source fixture supplies its expected return value.
        normalized = lambda v: re.sub(r'\s+', '', v.replace('\\r', '\r').replace('\\n', '\n'))
        if normalized(inp) not in normalized(source['question']):
            continue
        tests.append(dict(args=args, expected=expected))
    if not tests:
        return None, 'named_function_examples_need_specific_adapter'
    return dict(kind='function', fn_name=fn, tests=tests,
                original_tests_total=len(raw['inputs']), coverage='original named-argument examples with exact signature mapping'), None


def merge_fixtures(fixtures):
    if not fixtures:
        return None, 'no_supported_original_fixture'
    configs = {json.dumps({k: v for k, v in f.items() if k not in ('tests', 'original_tests_total')}, sort_keys=True) for f in fixtures}
    if len(configs) != 1:
        return None, 'conflicting_original_interfaces'
    result = dict(fixtures[0]); merged = {}
    for f in fixtures:
        for test in f['tests']:
            key = json.dumps(test.get('input', test.get('args')), sort_keys=True)
            if key in merged:
                old = merged[key]
                same = compare_output(old['output'], test['output'], f['policy']) if f['kind'] == 'stdio' else old['expected'] == test['expected']
                if not same:
                    return None, 'conflicting_original_expected_outputs'
            merged[key] = test
    result['tests'] = list(merged.values())
    return result, None


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
    resource.setrlimit(resource.RLIMIT_AS, (1024 ** 3, 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 ** 2, 1024 ** 2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def sandbox_command(directory):
    if not shutil.which('bwrap'):
        raise RuntimeError('bubblewrap is required; there is no unsandboxed fallback')
    command = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session',
               '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
               '--setenv', 'LANG', 'C.UTF-8', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1']
    for path in ('/usr', '/lib', '/lib64'):
        if Path(path).exists():
            command += ['--ro-bind', path, path]
    command += ['--symlink', 'usr/bin', '/bin', '--proc', '/proc', '--dev', '/dev',
                '--tmpfs', '/tmp', '--ro-bind', str(directory), '/solution',
                '--chdir', '/tmp', os.environ.get('CANARY_CODE_PYTHON', '/usr/bin/python3.11'), '-I', '-B', '/solution/main.py']
    return command


def execute(code, inp, evidence=None):
    evidence = evidence if evidence is not None else {}
    started = time.monotonic()
    temp = Path(os.environ.get('CANARY_GRADE_SCRATCH', tempfile.gettempdir())) / 'canary-codecheck'
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        directory = Path(directory)
        (directory / 'main.py').write_text(code)
        with (directory / 'stdout').open('w+b') as out, (directory / 'stderr').open('w+b') as err:
            try:
                result = subprocess.run(sandbox_command(directory), input=inp.encode(), stdout=out,
                                        stderr=err, timeout=10, preexec_fn=limits)
            except subprocess.TimeoutExpired:
                err.seek(0)
                evidence.update(returncode=None, elapsed_seconds=time.monotonic()-started, stderr=err.read().decode(errors='replace')[-16000:])
                return None, 'execution_timeout'
            err.seek(0)
            error = err.read().decode(errors='replace')[-16000:]
            evidence.update(returncode=result.returncode, elapsed_seconds=time.monotonic()-started, stderr=error)
            if 'bwrap:' in error:
                raise RuntimeError('Code sandbox failed: ' + error)
            if result.returncode != 0:
                if result.returncode < 0:
                    evidence['signal'] = -result.returncode
                    return None, 'resource_or_signal_termination'
                # Only classify native exception-shaped diagnostics. Preserve evidence
                # for auditing; environment and resource failures never imply wrong.
                matches = re.findall(r'^([A-Za-z]+Error|StopIteration)(?::(?: (.*))?)?$', error, re.M)
                if matches:
                    kind, message = matches[-1]
                    evidence['exception_type'] = kind
                    if kind in ('MemoryError', 'RecursionError'):
                        return None, 'memory_or_recursion_limit'
                    if kind in ('ImportError', 'ModuleNotFoundError', 'FileNotFoundError', 'PermissionError', 'OSError'):
                        return None, 'dependency_or_environment_error'
                    if kind in ('SyntaxError', 'IndentationError', 'TabError', 'IndexError', 'KeyError',
                                'ZeroDivisionError', 'NameError', 'UnboundLocalError', 'TypeError',
                                'ValueError', 'AttributeError', 'AssertionError', 'OverflowError',
                                'EOFError', 'StopIteration') and '/solution/main.py' in error:
                        return None, 'candidate_exception_' + kind
                return None, 'unclassified_nonzero_exit'
            out.seek(0)
            try:
                return out.read().decode('utf-8'), None
            except UnicodeDecodeError:
                return None, 'non_utf8_output'


def execution_failure(error, evidence, index, candidate_lines=None):
    wrong = error.startswith('candidate_exception_')
    if wrong and candidate_lines is not None:
        # Exceptions raised by our appended function harness are not candidate faults.
        locations = re.findall(r'File "/solution/main.py", line (\d+)', evidence.get('stderr', ''))
        wrong = bool(locations) and int(locations[-1]) <= candidate_lines
    return dict(status='incorrect' if wrong else 'unknown', reason=error,
                test_index=index, tests_passed=index, execution=evidence)


def sandbox_preflight():
    out, error = execute('print(input())', 'sandbox-ok\n')
    if error or out != 'sandbox-ok\n':
        raise RuntimeError('Sandbox preflight failed: ' + str((out, error)))
    code = '''import os, socket
assert not os.path.exists('/cluster')
assert not os.path.exists('/home')
assert not os.path.exists('/root')
s = socket.socket()
s.settimeout(0.1)
try:
    s.connect(('1.1.1.1', 443))
except OSError:
    print('isolated')
else:
    raise RuntimeError('Network unexpectedly available')
'''
    out, error = execute(code, '')
    if error or out != 'isolated\n':
        raise RuntimeError('Sandbox isolation preflight failed')


def output_tokens(text, case_insensitive=False):
    return (text.casefold() if case_insensitive else text).split()


def code_grade(row, fixture):
    code, extraction = code_adapter(row['answer'])
    if code is None:
        return dict(status='unknown', reason=extraction)
    evidence_base = dict(method='original_tests_engineering_adapter', extraction=extraction,
                         selected_code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                         fixture_sha256=hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest(),
                         tests_total=len(fixture['tests']), interface=fixture['kind'])
    if fixture['kind'] == 'function':
        import re
        if not re.search(r'\bdef\s+' + re.escape(fixture['fn_name']) + r'\s*\(', code):
            return dict(evidence_base, status='unknown', reason='required_function_not_present_in_selected_code')
        if 'from __future__ import' in code:
            return dict(evidence_base, status='unknown', reason='future_import_needs_template_adapter')
        # The standard typing namespace is part of the source template environment.
        # Candidate code remains unchanged. Traceback accounting excludes harness lines.
        prelude = 'from typing import *\n'
        harness = '''
import json as _bj_json, sys as _bj_sys
_bj_args = _bj_json.loads(_bj_sys.stdin.read())
_bj_f = getattr(Solution(), FN) if 'Solution' in globals() else globals()[FN]
_bj_result = _bj_f(*_bj_args)
print('__BESPOKE_RETURN__'+_bj_json.dumps(_bj_result))
'''.replace('FN', repr(fixture['fn_name']))
        program = prelude + code + '\n' + harness
    else:
        program = code
    for i, test in enumerate(fixture['tests']):
        evidence = {}
        inp = test['input'] if fixture['kind'] == 'stdio' else json.dumps(test['args'])
        actual, error = execute(program, inp, evidence)
        if error:
            result = execution_failure(error, evidence, i,
                                       candidate_lines=1+len(code.splitlines()) if fixture['kind'] == 'function' else None)
            return dict(evidence_base, **result)
        if fixture['kind'] == 'stdio':
            same = compare_output(actual, test['output'], fixture['policy'])
        else:
            lines = [line for line in actual.splitlines() if line.startswith('__BESPOKE_RETURN__')]
            if len(lines) != 1:
                return dict(evidence_base, status='unknown', reason='function_result_capture_failed')
            result = json.loads(lines[0][len('__BESPOKE_RETURN__'):])
            same = result == test['expected']
        if not same:
            return dict(evidence_base, status='incorrect', reason='original_test_mismatch',
                        test_index=i, tests_passed=i, actual_prefix=actual[:1000],
                        expected=test.get('output', test.get('expected')))
    return dict(evidence_base, status='correct', reason='all_adapted_original_tests_passed',
                tests_passed=len(fixture['tests']), coverage=fixture.get('coverage', 'all merged original tests'))


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def select_final(text, is_code):
    """Last candidate by textual order, before parsing or checking correctness."""
    if is_code:
        matches = list(FENCES.finditer(text))
        explicit = [m[3] for m in matches if m[2].strip().lower() in ('python', 'python3', 'py')]
        candidates = explicit or [m[3] for m in matches if not m[2].strip()]
        if candidates:
            return '```python\n' + candidates[-1].rstrip('\n') + '\n```', len(candidates)
        return text, 0  # The engineering adapter also accepts a complete raw program.
    values = boxes(text)
    return ('\\boxed{' + values[-1] + '}', len(values)) if values else (text, 0)


def outcome(grade):
    grade = dict(grade)
    category = ('context_limit' if grade.get('reason') == 'generation_context_limit'
                else 'correct' if grade['status'] == 'correct' else 'incorrect')
    grade.update(status='unknown' if category == 'context_limit' else category,
                 outcome_class=category, useful_label=int(category == 'correct'),
                 outcome_policy=POLICY_VERSION)
    return grade


def prepare_verifier(question, supplied=None):
    """Validate explicit verifiers or derive conservative adapters from source data."""
    prompt = question.get('question', question.get('problem'))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Question text is required')
    verifier = dict(supplied or question.get('verifier') or {})
    if not verifier:
        tests = question.get('test_cases')
        if tests:
            source = dict(question=prompt, input_output=tests, starter_code=question.get('starter_code', ''))
            fixture, error = source_fixture(source, prompt)
            if not fixture:
                raise ValueError('Unsupported original tests: ' + str(error))
            if fixture.get('policy', {}).get('mode') in ('absolute', 'absolute_relative'):
                fixture['policy']['source_specification'] = output_section(prompt)
            verifier = dict(kind='code', fixture=fixture)
        else:
            reference = question.get('reference') or question.get('source_response')
            if not isinstance(reference, str):
                raise ValueError('Provide a verifier, original tests, or a reference answer')
            for delimiter in ['</think>', '<|end_of_thought|>', '<|begin_of_solution|>']:
                if delimiter in reference:
                    reference = reference.rsplit(delimiter, 1)[-1]
            reference = re.sub(r'<\|[^>]+\|>', '', reference).strip()
            reference, _ = select_final(reference, False)
            if not boxes(reference):
                raise ValueError('Automatic reference extraction requires a final boxed answer')
            if re.search(r'\b(prove|proof|show that|justify|explain|derive|construct|draw|sketch)\b', prompt, re.I):
                raise ValueError('Proof/open-ended tasks need a task-specific deterministic verifier')
            if len(re.findall(r'\([a-d1-4]\)|(?:^|\n)\s*[a-d1-4][.)]\s', prompt, re.I)) >= 2:
                raise ValueError('Multipart alignment requires an explicit verifier')
            labels = (option_labels(prompt) or option_labels(unwrap(prompt)))
            verifier = dict(kind='choice' if labels else 'symbolic', gold=boxes(reference)[-1])
            if labels:
                verifier['labels'] = labels
    expected_hash = verifier.get('problem_sha256')
    if expected_hash and expected_hash != hash_text(prompt):
        raise ValueError('Verifier belongs to a different question')
    verifier['problem_sha256'] = hash_text(prompt)
    kind = verifier.get('kind')
    if kind not in ('exact_scalar', 'symbolic', 'choice', 'exact_text', 'code'):
        raise ValueError('Unsupported verifier kind: ' + str(kind))
    if kind == 'code':
        fixture = verifier.get('fixture', {})
        if fixture.get('kind') not in ('stdio', 'function', 'assertions') or not fixture.get('tests'):
            raise ValueError('A nonempty original test fixture is required')
        if fixture.get('problem_sha256', hash_text(prompt)) != hash_text(prompt):
            raise ValueError('Code fixture belongs to a different question')
        if fixture['kind'] == 'stdio':
            policy = fixture.get('policy', {})
            if policy.get('mode') not in ('tokens', 'absolute', 'absolute_relative'):
                raise ValueError('An explicit comparison policy is required')
            if policy['mode'] != 'tokens' and ('epsilon' not in policy or not policy.get('source_specification')):
                raise ValueError('Float tolerance must cite the original source specification')
            if policy['mode'] != 'tokens' and (not Decimal(policy['epsilon']).is_finite() or Decimal(policy['epsilon']) <= 0):
                raise ValueError('Tolerance must be finite and positive')
            if any(not isinstance(t.get('input'), str) or not isinstance(t.get('output'), str) for t in fixture['tests']):
                raise ValueError('STDIO tests require string inputs and outputs')
        if fixture['kind'] == 'function' and not re.fullmatch(r'[A-Za-z_]\w*', fixture.get('fn_name', '')):
            raise ValueError('A source function name is required')
        if fixture['kind'] == 'assertions' and any(not isinstance(t.get('code'), str) or not t['code'].strip() for t in fixture['tests']):
            raise ValueError('Original assertion/property tests require executable harness code')
    else:
        if not isinstance(verifier.get('gold'), str) or not verifier['gold'].strip():
            raise ValueError('A nonempty reference answer is required')
        if kind == 'exact_scalar' and scalar(verifier['gold']) is None:
            raise ValueError('Invalid scalar reference')
        if kind == 'symbolic':
            from math_verify import parse, LatexExtractionConfig
            parsed = parse('$' + verifier['gold'] + '$', extraction_config=[LatexExtractionConfig()], fallback_mode='no_fallback', parsing_timeout=3)
            if len(parsed) != 1 or isinstance(parsed[0], str):
                raise ValueError('Invalid symbolic reference')
        if kind == 'choice':
            labels = verifier.get('labels') or (option_labels(prompt) or option_labels(unwrap(prompt)))
            gold = normalize_choice(verifier['gold'])
            if not labels or gold not in labels:
                raise ValueError('Choice verifier needs valid labels and one reference label')
            verifier.update(labels=labels, gold=gold)
    return verifier


def _assess(question, output, verifier):
    if output.get('finish_reason') == 'length':
        return outcome(dict(status='unknown', reason='generation_context_limit'))
    text, error = final_answer(output['output'], output.get('finish_reason'))
    if error:
        return outcome(dict(status='incorrect', reason=error))
    kind = verifier['kind']
    text, count = select_final(text, kind == 'code')
    selection = dict(policy='last_final_candidate_v1', candidate_count=count)
    if kind == 'code':
        fixture = verifier['fixture']
        if fixture['kind'] == 'assertions':
            code, extraction = code_adapter(text)
            if code is None:
                grade = dict(status='incorrect', reason=extraction)
            else:
                grade = dict(status='correct', reason='all_original_assertions_passed', tests_passed=len(fixture['tests']))
                for i, test in enumerate(fixture['tests']):
                    evidence = {}
                    import secrets
                    marker = '__CANARY_TEST_COMPLETE_' + secrets.token_hex(16)
                    program = code + '\n' + test['code'] + '\nprint(' + repr(marker) + ')\n'
                    actual, error = execute(program, test.get('input', ''), evidence)
                    if error:
                        grade = execution_failure(error, evidence, i)
                        break
                    if marker not in actual.splitlines():
                        grade = dict(status='incorrect', reason='original_test_harness_not_completed', test_index=i)
                        break
        else:
            grade = code_grade(dict(answer=text), fixture)
    elif kind == 'exact_scalar':
        grade = grade_math(text, verifier['gold'])
        # Only normalize an explicit numeric RHS; never solve the candidate equation.
        values = boxes(text)
        if grade.get('reason') == 'scalar_parse_failed' and values and values[-1].count('=') == 1:
            lhs, rhs = (s.strip() for s in values[-1].split('='))
            if (re.fullmatch(r'[0-9\s+*/().\-]+', lhs) and re.search(r'\d', lhs)
                and re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:\s*/\s*[+-]?\d+)?', rhs)):
                grade = dict(grade_math('\\boxed{' + rhs + '}', verifier['gold']), extraction_rule='boxed_arithmetic_numeric_rhs_v1')
    elif kind == 'choice':
        values = boxes(text)
        prediction = normalize_choice(unwrap(values[-1])) if values else None
        if prediction not in verifier['labels'] and values:
            options = numeric_options(question.get('question', question.get('problem')), verifier['labels'])
            value = scalar(values[-1])
            if options and value is not None:
                matches = [label for label, v in options.items() if (value-v).equals(0) is True]
                prediction = matches[0] if len(matches) == 1 else None
        grade = dict(status='correct' if prediction == verifier['gold'] else 'incorrect',
                     reason='explicit_final_choice_comparison', prediction=prediction, gold=verifier['gold'])
    elif kind == 'exact_text':
        values = boxes(text)
        prediction = values[-1] if values else text.strip()
        grade = dict(status='correct' if prediction == verifier['gold'] else 'incorrect', reason='exact_text_comparison', prediction=prediction)
    else:
        row = dict(problem=question.get('question', question.get('problem')), answer=text,
                   reference='\\boxed{' + verifier['gold'] + '}', category='scalar_expression',
                   old_grade=dict(reason='rule_timeout_or_error'))
        grade = math_grade(row)
        if grade['status'] == 'unknown':
            adapted = math_adapter(row)
            if adapted:
                grade = adapted
        values = boxes(text)
        if grade['status'] == 'unknown' and len(values) == 1:
            compared = matrix_compare(verifier['gold'], values[0])
            if compared:
                grade = compared
    return dict(outcome(grade), answer_selection=selection,
                verifier_sha256=hash_text(json.dumps(verifier, sort_keys=True)))


def assess(question, output, verifier):
    """Bound symbolic parsers in a separate process; sandbox all candidate code."""
    context = multiprocessing.get_context('fork')
    receiver, sender = context.Pipe(duplex=False)
    def child():
        resource.setrlimit(resource.RLIMIT_CPU, (300, 310) if verifier['kind'] == 'code' else (30, 35))
        try:
            sender.send(_assess(question, output, verifier))
        except BaseException as exc:
            # Missing libraries/sandbox setup are pipeline errors, not model failures.
            infrastructure = isinstance(exc, (ImportError, ModuleNotFoundError)) or 'sandbox' in str(exc).lower() or 'bubblewrap' in str(exc).lower()
            sender.send(dict(infrastructure_error=True, error=repr(exc)) if infrastructure else
                        outcome(dict(status='unknown', reason='rule_error_or_timeout', error=repr(exc))))
        finally:
            sender.close()
    process = context.Process(target=child)
    process.start()
    sender.close()
    try:
        if receiver.poll(330 if verifier['kind'] == 'code' else 40):
            try:
                result = receiver.recv()
            except EOFError:
                result = outcome(dict(status='unknown', reason='grader_process_terminated'))
        else:
            result = outcome(dict(status='unknown', reason='grader_timeout'))
    finally:
        if process.is_alive():
            process.kill()
        process.join()
        receiver.close()
    if result.get('infrastructure_error'):
        raise RuntimeError(result['error'])
    return result


def load_inputs(questions_path, verifiers_path=None):
    questions = {}
    for q in read_rows(questions_path):
        qid = q.get('question_id', q.get('id'))
        if not qid or qid in questions:
            raise ValueError('Question IDs must be unique and nonempty')
        questions[qid] = q
    supplied = json.loads(Path(verifiers_path).read_text()) if verifiers_path else {}
    supplied = supplied.get('verifiers', supplied)
    verifiers = {qid: prepare_verifier(q, supplied.get(qid)) for qid, q in questions.items()}
    if any(v['kind'] == 'code' for v in verifiers.values()):
        sandbox_preflight()
    return questions, verifiers


def check_baselines(questions, verifiers, destination):
    identity = hash_text(json.dumps(dict(questions=questions, verifiers=verifiers, policy=POLICY_VERSION,
        grader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), sort_keys=True))
    destination = Path(destination)
    if destination.exists():
        prior = json.loads(destination.read_text())
        if prior['identity'] != identity or not prior['passed']:
            raise ValueError('Baseline cache does not match these inputs')
        return prior
    checks = []
    for qid, q in questions.items():
        for phase, expected in [('original_slm', 'incorrect'), ('original_llm', 'correct')]:
            result = assess(q, q[phase], verifiers[qid])
            checks.append(dict(question_id=qid, phase=phase, expected=expected, grade=result))
    passed = all(r['grade']['outcome_class'] == r['expected'] for r in checks)
    result = dict(identity=identity, passed=passed, checks=checks)
    atomic_json(destination, result)
    if not passed:
        raise ValueError('Input pool must have a verified incorrect original SLM and correct original LLM response')
    return result


def grade_directory(questions, verifiers, rollout_dir, output_dir, workers=8):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks = sorted(Path(rollout_dir).glob('*.jsonl.gz'))
    seen, totals = set(), collections.Counter()
    # Each pool worker bounds its own grader in a child process.
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork'),
            initializer=_initialize_grading, initargs=(questions, verifiers)) as pool:
        for chunk in chunks:
            dest = output_dir / chunk.name
            identity = hash_text(hashlib.sha256(chunk.read_bytes()).hexdigest() + json.dumps(verifiers, sort_keys=True) + POLICY_VERSION + hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            receipt_path = dest.with_suffix('.receipt.json')
            records = list(read_rows(chunk))
            if dest.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt['identity'] != identity or receipt['sha256'] != hashlib.sha256(dest.read_bytes()).hexdigest():
                    raise ValueError('Grading resume inputs changed')
                grades = list(read_rows(dest))
            else:
                grades = list(pool.map(_grade_worker, records))
                tmp = dest.with_suffix('.tmp')
                with gzip.open(tmp, 'wt', encoding='utf-8') as stream:
                    for row in grades:
                        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                tmp.replace(dest)
                atomic_json(receipt_path, dict(identity=identity, sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
            if [r['request_id'] for r in grades] != [r['request_id'] for r in records]:
                raise ValueError('Grade/rollout mismatch')
            for row in grades:
                if row['request_id'] in seen:
                    raise ValueError('Duplicate intervention')
                seen.add(row['request_id'])
                totals[row['outcome_class']] += 1
            print('GRADED', chunk.name, len(grades), flush=True)
    atomic_json(output_dir / 'summary.json', dict(rows=len(seen), counts=dict(totals), policy=POLICY_VERSION))


def _initialize_grading(questions, verifiers):
    global _QUESTIONS, _VERIFIERS
    _QUESTIONS, _VERIFIERS = questions, verifiers


def _grade_worker(row):
    qid = row['question_id']
    grade = assess(_QUESTIONS[qid], dict(output=row['full_response'], finish_reason=row['finish_reason']), _VERIFIERS[qid])
    return dict(request_id=row['request_id'], question_id=qid, grade=grade,
                useful_label=grade['useful_label'], outcome_class=grade['outcome_class'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--verifiers', type=Path)
    parser.add_argument('--rollouts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    questions, verifiers = load_inputs(args.questions, args.verifiers)
    grade_directory(questions, verifiers, args.rollouts, args.output, args.workers)


if __name__ == '__main__':
    main()

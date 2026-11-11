"""Conservative, judge-free eligibility and three-way answer grading."""
from portable_paths import portable_text
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(portable_text('__CANARY_WORK__/mht/corpora/canary_local'))
PYTHON = Path(portable_text('__CANARY_WORK__/mht/envs/ot114_annotation_py311/bin/python'))
SHARDS = 64
POLICY_VERSION = 'strict-scalar-stdio-v2'
PROOF = re.compile(r'\b(prove|proof|show that|demonstrate|justify|explain|derive|construction|construct|draw|sketch)\b|\u8bc1\u660e|\u8bf4\u660e\u7406\u7531', re.I)
MULTIPART = re.compile(r'\([a-d1-4]\)|(?:^|\n)\s*[a-d1-4][.)]\s|\\(?:text|mathrm)\{[a-d1-4]\}', re.I)
FLEXIBLE_CODE = re.compile(r'\b(interactive|output (?:any|one of)|print (?:any|one of)|any (?:valid|correct|suitable)|(?:absolute|relative) error|in any order|special judge)\b', re.I)
NONUNIQUE_CODE = re.compile(
    r'\b(?:multiple|several|many) (?:possible |correct |valid )?(?:answers|solutions)\b'
    r'|\b(?:print|output|return)[^.\n]{0,160}\bany\b'
    r'|\bany (?:one|of them|of the possible)[^.\n]{0,100}(?:accept|solution|path|answer)'
    r'|\b(?:answer|solution|output) (?:is |are )?not unique\b', re.I)
CASE_VARIANTS = re.compile(
    r'case[ -]insensitive|(?:upper[ -]?case.{0,15}lower[ -]?case|lower[ -]?case.{0,15}upper[ -]?case)'
    r'|\bany case\b|\bregardless of (?:the )?case\b|\bcase does not matter\b', re.I)
FUNCTION_TASK = re.compile(
    r"\byou (?:do not|don't|don’t) need to (?:read|take) input\b"
    r'|\bcomplete (?:the|a) function\b|\bfunction only\b|\bdo not write (?:the )?main\b', re.I)
MISSING_IMAGE = re.compile(r'<image>|!\[[^\]]*\]\([^)]+\)|\\includegraphics', re.I)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def question_id(question):
    # Preserve indentation and internal whitespace (significant in code prompts).
    normalized = unicodedata.normalize('NFC', question.replace('\r\n', '\n').replace('\r', '\n'))
    normalized = '\n'.join(line.rstrip() for line in normalized.splitlines()).strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def read_jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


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
        if FLEXIBLE_CODE.search(question):
            return None, 'interactive_or_nonunique_or_float_output'
        if NONUNIQUE_CODE.search(question):
            return None, 'possible_nonunique_output'
        if CASE_VARIANTS.search(question):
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
            normalized.append({'input': inp, 'output': out})
        return {'kind': 'stdio_tests', 'tests': normalized,
                'comparison': 'case-sensitive whitespace-token equality; all supplied tests'}, None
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

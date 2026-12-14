"""Frozen native-message normalization and exact question identity."""

import hashlib, re, unicodedata

from tools.canary.reasoning_format_rules import classify_response, STRATOS, OPENO1

KNOWN_PREFIX = re.compile(r'\AReturn your final response within\s*\\boxed\{\}\.?(?=\s|$)\s*')

def canonical_question(text: str, domain: str | None = None) -> str:
    """Conservative, domain-independent exact identity; never case-fold code."""
    if not isinstance(text, str):
        raise TypeError('Question must be a string')
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()
    return KNOWN_PREFIX.sub('', text, count=1).strip()

def question_group_id(text: str) -> str:
    canonical = canonical_question(text)
    if not canonical:
        raise ValueError('Empty canonical question')
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

def normalize_native_response(text: str) -> dict:
    """Replace validated control markers without stripping or rebuilding text.

    In particular, Stratos is byte-for-byte identical to stratos_router.messages.
    The unchanged text between delimiters is never interpreted or corrected.
    """
    result = classify_response(text)
    if result['category'] != 'native':
        raise ValueError('Response is not native: ' + result['reason'])
    reason = result['reason']
    if reason in ('stratos_markers', 'openo1_markers'):
        tags = STRATOS if reason == 'stratos_markers' else OPENO1
        assistant = (text.replace(tags[0], '<think>').replace(tags[1], '</think>')
                     .replace(tags[2], '').replace(tags[3], ''))
    elif reason == 'think_tags':
        assistant = text
        boundary = text.index('</think>') + len('</think>')
        final = text[boundary:]
        if final.strip().startswith('<answer>'):
            # The shared classifier already validated this exact final wrapper.
            final = final.replace('<answer>', '', 1).replace('</answer>', '', 1)
            assistant = text[:boundary] + final
    else:
        raise ValueError('Unsupported native marker reason: ' + reason)
    return dict(assistant=assistant, format_reason=reason,
                thought_chars=result['thought_chars'], final_chars=result['final_chars'])

def normalize_training_response(text: str, policy: str = 'native_or_structural') -> dict:
    """Normalize explicit boundaries; never infer a final answer from prose or numbers."""
    if policy not in ('native_only', 'native_or_structural'):
        raise ValueError('Unknown response format policy: ' + policy)
    result = classify_response(text)
    if result['category'] == 'native':
        return dict(normalize_native_response(text), format_category='native', format_policy=policy)
    if policy == 'native_only' or result['category'] != 'structural':
        raise ValueError('Unsupported response format: ' + result['reason'])
    reason = result['reason']
    if reason == 'closing_think_with_implicit_start':
        assistant = '<think>' + text
    elif reason == 'answer_tags_with_unlabeled_reasoning':
        boundary = text.index('<answer>')
        assistant = '<think>' + text[:boundary] + '</think>' + text[boundary:].replace('<answer>', '', 1).replace('</answer>', '', 1)
    elif reason == 'explicit_final_heading':
        # Keep the heading and every content character; insert only delimiters.
        boundary = result['final_start']
        assistant = '<think>' + text[:boundary] + '</think>' + text[boundary:]
    else:
        raise ValueError('Unsupported structural boundary: ' + reason)
    validated = normalize_native_response(assistant)
    return dict(validated, format_reason=reason, format_category='structural', format_policy=policy)


def raw_pair(source_key: str, row: dict) -> tuple[str, str]:
    if source_key == 'mixture':
        pair = row.get('instruction'), row.get('response')
    else:
        turns = row.get('conversations')
        if (not isinstance(turns, list) or len(turns) != 2 or
                not all(isinstance(turn, dict) for turn in turns) or
                turns[0].get('from') not in ('user', 'human') or
                turns[1].get('from') not in ('assistant', 'gpt')):
            raise ValueError('Expected one complete user/assistant pair; refusing to discard turns')
        pair = turns[0].get('value'), turns[1].get('value')
    if any(not isinstance(value, str) for value in pair):
        raise ValueError('Non-string question or response')
    return pair

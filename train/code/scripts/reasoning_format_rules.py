"""Conservative format audit; no correctness or reasoning-quality verdicts.

The categories distinguish native delimiters from inferred final-section headings.
A missing boundary is not evidence that a response is incomplete.
"""
import re

STRATOS = ('<|begin_of_thought|>', '<|end_of_thought|>',
           '<|begin_of_solution|>', '<|end_of_solution|>')
OPENO1 = ('<Thought>', '</Thought>', '<Output>', '</Output>')


def _result(category, reason, thinking='', final=''):
    return dict(category=category, reason=reason,
                thought_chars=len(thinking), final_chars=len(final))


def classify_response(text):
    """Return native / structural / unresolved, with a diagnostic reason."""
    if not isinstance(text, str) or not text.strip():
        return _result('unresolved', 'empty_response')
    if any(tag in text for tag in OPENO1):
        if any(text.count(tag) != 1 for tag in OPENO1):
            return _result('unresolved', 'openo1_missing_or_duplicate_marker')
        a, b, c, d = (text.index(tag) for tag in OPENO1)
        if not a < b < c < d:
            return _result('unresolved', 'openo1_misordered_marker')
        thought, final = text[a+len(OPENO1[0]):b], text[c+len(OPENO1[2]):d]
        outside = text[:a] + text[b+len(OPENO1[1]):c] + text[d+len(OPENO1[3]):]
        if outside.strip():
            return _result('unresolved', 'openo1_content_outside_markers')
        if not thought.strip() or not final.strip():
            return _result('unresolved', 'openo1_empty_segment')
        return _result('native', 'openo1_markers', thought, final)
    if any(tag in text for tag in STRATOS):
        if any(text.count(tag) != 1 for tag in STRATOS):
            return _result('unresolved', 'stratos_missing_or_duplicate_marker')
        a, b, c, d = (text.index(tag) for tag in STRATOS)
        if not a < b < c < d:
            return _result('unresolved', 'stratos_misordered_marker')
        thought, final = text[a+len(STRATOS[0]):b], text[c+len(STRATOS[2]):d]
        outside = text[:a] + text[b+len(STRATOS[1]):c] + text[d+len(STRATOS[3]):]
        if outside.strip():
            return _result('unresolved', 'stratos_content_outside_markers')
        if not thought.strip() or not final.strip():
            return _result('unresolved', 'stratos_empty_segment')
        return _result('native', 'stratos_markers', thought, final)
    if text.count('<think>') == 0 and text.count('</think>') == 1:
        a = text.index('</think>')
        thought, final = text[:a], text[a+8:]
        if thought.strip() and final.strip():
            return _result('structural', 'closing_think_with_implicit_start', thought, final)
        return _result('unresolved', 'implicit_think_empty_segment')
    if '<think>' in text or '</think>' in text:
        if text.count('<think>') != 1 or text.count('</think>') != 1:
            return _result('unresolved', 'think_missing_or_duplicate_marker')
        a, b = text.index('<think>'), text.index('</think>')
        if a >= b or text[:a].strip():
            return _result('unresolved', 'think_misordered_or_prefix_content')
        thought, final = text[a+7:b], text[b+8:]
        if not thought.strip() or not final.strip():
            return _result('unresolved', 'think_empty_segment')
        if final.strip().startswith('<answer>'):
            if final.count('<answer>') != 1 or final.count('</answer>') != 1:
                return _result('unresolved', 'answer_missing_or_duplicate_marker')
            x, y = final.index('<answer>'), final.index('</answer>')
            if x >= y or final[:x].strip() or final[y+9:].strip():
                return _result('unresolved', 'answer_misordered_or_outside_content')
            final = final[x+8:y]
            if not final.strip():
                return _result('unresolved', 'answer_empty_segment')
        return _result('native', 'think_tags', thought, final)
    if '<answer>' in text or '</answer>' in text:
        if text.count('<answer>') != 1 or text.count('</answer>') != 1:
            return _result('unresolved', 'answer_missing_or_duplicate_marker')
        a, b = text.index('<answer>'), text.index('</answer>')
        if a >= b or text[b+9:].strip():
            return _result('unresolved', 'answer_misordered_or_suffix_content')
        thought, final = text[:a], text[a+8:b]
        if thought.strip() and final.strip():
            return _result('structural', 'answer_tags_with_unlabeled_reasoning', thought, final)
        return _result('unresolved', 'answer_empty_segment')
    # Only explicitly named final sections; do not infer from a final boxed
    # expression, a concluding sentence, or the last number in the response.
    matches, offset, fence = [], 0, None
    for line in text.splitlines(True):
        stripped = line.strip()
        fence_match = re.match(r'^(`{3,}|~{3,})', stripped)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        elif fence is None:
            title = re.sub(r'^#{1,6}\s*', '', stripped)
            title = title.replace('**', '').replace('__', '')
            title = re.sub(r'^\d+[.)]\s+', '', title)
            match = re.match(r'^(?:final\s+(?:answers?|responses?|solutions?|formulas?|results?)|最终答案|最终回答)'
                             r'(?:\s*[:：]\s*(.*)|\s*)$', title, re.I)
            if match:
                inline = match.group(1) or ''
                matches.append((offset, offset+len(line), inline))
        offset += len(line)
    if len(matches) != 1:
        return _result('unresolved', 'multiple_final_headings' if matches else 'no_explicit_boundary')
    begin, end, inline = matches[0]
    thought, final = text[:begin], inline + '\n' + text[end:]
    if not thought.strip() or not final.strip():
        return _result('unresolved', 'heading_empty_segment')
    return dict(_result('structural', 'explicit_final_heading', thought, final), final_start=begin)

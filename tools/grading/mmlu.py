"""MMLU-Pro option extraction from the final section, independent of the key."""

import re

from .short import clean

POLICY = "mmlu-pro-explicit-choice-v4"
FIELD = re.compile(
    r"(?i)\b(?:(?:final|correct)\s+)?(?:answer|choice|(?:correct|final)\s+option)\s*(?:is\b\s*[:：]?|[:：])\s*\.?\s*"
)
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{\s*")
OPTION = r"(?:(?:option|choice)\s+)?"
LABEL = re.compile(rf"(?i)^{OPTION}(?:\(\s*{OPTION}([a-j])\s*\)|([a-j])\b)")
PLACEHOLDER = re.compile(
    r"(?i)^X\b\s*(?:\(\s*a single (?:option )?letter\s*\))?[\s.:：-]*"
)
ALTERNATIVE = re.compile(
    rf"(?i)^\s*(?:[.)!]+\s*)?(?:(?:[,;/&+|]|or\b|and\b|versus\b|vs\.?)\s*)+"
    rf"\(?\s*{OPTION}[a-z]\b"
)
SECOND_LINE = re.compile(
    rf"(?i)^[ \t]*[.!]?[ \t]*\n\s*{OPTION}\(?\s*[a-j]\s*\)?[.!]?(?:\s*$|\s*\n)"
)


def options(problem, question=""):
    """Read the actual A) ... J) labels outside the question stem."""
    block = problem.removeprefix(question)
    return set(re.findall(r"(?m)^([A-J])\)", block)) or set("ABCDEFGHIJ")


def parse(final):
    """Return one explicit label. Never mine the rationale for a likely answer."""
    text = clean(final)
    fields = list(FIELD.finditer(text))
    if len(fields) > 1:
        prior = text[fields[-2].end() : fields[-1].start()]
        if re.search(
            r"(?i)(?:\bor|\band|[/,&+|])\s*(?:\\(?:boxed|fbox)\s*\{)?\s*$", prior
        ):
            return None
    tail = text[fields[-1].end() :] if fields else text
    boxes = list(BOX.finditer(tail))
    if not fields and not boxes and "\n" in tail:
        return None
    if not boxes:
        return _label(tail)

    # Check the last box against any explicit label in the same field.
    # Intermediate numeric boxes in a calculation do not imply a choice.
    before = tail[: boxes[-1].start()].strip()
    if re.search(r"(?i)(?:\bor|\band|[/,&+|])\s*$", before):
        return None
    boxed = _label(tail[boxes[-1].end() :])
    for b in boxes[:-1]:
        other = _label(tail[b.end() :].split("}", 1)[0])
        if other and other != boxed:
            return None
    if not before:
        return boxed
    first = _label(before)
    if first and boxed and first != boxed:
        return None
    if fields and not first and LABEL.match(before) and "\n" not in before:
        return None
    return boxed or (first if fields else None)


def _label(tail):
    flat = BOX.sub("", tail).replace("}", " ")
    flat = re.sub(r"\\(?:q?quad\b|,|;|!)|~", " ", flat)
    flat = re.sub(r"^(?:✅|[-•])\s*", "", flat.strip())
    value = PLACEHOLDER.sub("", flat).strip()
    match = LABEL.match(value)
    if not match:
        return None
    letter = (match[1] or match[2]).upper()
    rest = value[match.end() :]
    repeated = re.match(rf"(?i)^\s*\(\s*{OPTION}{letter}\s*\)", rest)
    if repeated:
        rest = rest[repeated.end() :]
    if ALTERNATIVE.match(rest) or SECOND_LINE.match(rest):
        return None
    if re.search(r"\n\s*(?:\([A-J]\)|[A-J]\))\s+", rest):
        return None
    suffix = rest.split("\n", 1)[0].strip().rstrip(".!").strip()
    if not suffix:
        return letter
    if re.match(rf"(?i)^(?:\(\s*{OPTION}[a-z]\b\s*\)|{OPTION}[a-j]\s*$)", suffix):
        return None
    if re.fullmatch(r"(?i)[.:]\s*\(?[a-j]\)?", suffix):
        return None
    if suffix.startswith("("):
        suffix = suffix.rstrip(":")
        body = suffix[1:].strip()
        if re.match(r"(?i)^(?:or\b|and\b|[a-z]\b\s*(?:[,/]|or\b|and\b))", body):
            return None
        if not suffix.endswith(")"):
            return None
        return letter
    if re.match(r"(?i)^\s*(?:option\s+)?\(?[a-j]\)?\s*\}", tail):
        return letter
    if match[1] or repeated or suffix.startswith((")", ".", ":", ",", "–", "—", "-")):
        return letter
    return None

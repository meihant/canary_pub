"""Frozen GPQA Diamond questions, with non-Diamond development calibration."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.request
import zipfile


def extract_answer(final):
    """Read explicit final choices, including Markdown and LaTeX formatting.

    Callers pass only text after </think>. No inference from the gold answer,
    option descriptions, or an arbitrary last letter. Latest explicit choice wins.
    """
    text = re.sub(r'\\(?:textbf|mathbf|text|mathrm)\s*\{([^{}]*)\}', r'\1', final)
    # Also allow an option description or a missing closing brace after an
    # otherwise explicit boxed choice (a common malformed-LaTeX response).
    text = re.sub(r'\\(?:boxed|fbox)\s*\{\s*\(?([A-D])\)?(?=\s|[}).,]|$)',
                  r' Answer: \1 ', text, flags=re.I)
    text = text.replace('**', '').replace('`', '').replace('$', '')
    matches = list(re.finditer(r'(?i)\b(?:final\s+)?answer\s*(?::|is\b)\s*\(?([A-D])\)?\b', text))
    if matches:
        match = matches[-1]
        # A list of possible choices is not a final decision.
        if re.match(r'\s*(?:,|/|\bor\b|\band\b)\s*[A-D]\b', text[match.end():], flags=re.I):
            return None
        return match.group(1).upper()
    match = re.fullmatch(r'\s*\(?([A-D])\)?[.!]?\s*', text, flags=re.I)
    return match.group(1).upper() if match else None


def normalized(question):
    return ''.join(question.casefold().split())


def build(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    manifest=directory/'source.json'
    if manifest.exists(): return json.loads(manifest.read_text())
    def get(url):
        request=urllib.request.Request(url,headers={'User-Agent':'comb-jellies-research'})
        with urllib.request.urlopen(request,timeout=90) as response:return response.read()
    revision=json.loads(get('https://api.github.com/repos/idavidrein/gpqa/commits/main'))['sha']
    url=f'https://raw.githubusercontent.com/idavidrein/gpqa/{revision}/dataset.zip'
    blob=get(url);(directory/'dataset.zip').write_bytes(blob)
    archive=zipfile.ZipFile(io.BytesIO(blob));groups={}
    for variant in ['main','diamond']:
        name=next(n for n in archive.namelist() if n.endswith(f'gpqa_{variant}.csv'))
        groups[variant]=list(csv.DictReader(io.StringIO(archive.read(name,pwd=b'deserted-untie-orchid').decode('utf-8-sig'))))
    assert len(groups['diamond'])==198
    heldout={normalized(r['Question']) for r in groups['diamond']}
    dev=[r for r in groups['main'] if normalized(r['Question']) not in heldout]
    random.Random(42).shuffle(dev);dev=dev[:40]
    assert len(dev)==40
    def convert(row):
        key=hashlib.sha256(normalized(row['Question']).encode()).hexdigest()[:24]
        choices=[row['Correct Answer']]+[row[f'Incorrect Answer {i}'] for i in [1,2,3]]
        order=list(range(4));random.Random('gpqa42:'+key).shuffle(order)
        answer='ABCD'[order.index(0)]
        prompt=(row['Question']+'\n\n'+'\n'.join(f'{"ABCD"[i]}) {choices[j]}' for i,j in enumerate(order))+
                '\n\nReason through the question, then put your final choice on a separate line as Answer: A, B, C, or D.')
        return dict(id=key,source_id=key,task='gpqa',domain='science',problem=prompt,
            verifier=dict(answer=answer),question_sha256=hashlib.sha256(normalized(row['Question']).encode()).hexdigest())
    for split,rows in [('test',groups['diamond']),('calibration',dev)]:
        converted=[convert(r) for r in rows]
        assert len({r['id'] for r in converted})==len(converted)
        (directory/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in converted))
    value=dict(repository='https://github.com/idavidrein/gpqa',revision=revision,url=url,
        archive_sha256=hashlib.sha256(blob).hexdigest(),test=198,calibration=40,
        subset='Diamond',choices='fixed per-question seed42 permutation',
        calibration_rule='40 shuffled main questions excluding every normalized Diamond question',
        grading='Answer: A/B/C/D regex on final section only; no answer => incorrect',
        repeats=1,local_only=True)
    manifest.write_text(json.dumps(value,indent=2)+'\n')
    return value


if __name__=='__main__':
    import sys
    print(json.dumps(build(sys.argv[1]),indent=2))

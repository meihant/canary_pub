"""Original test-only nonempty word-5gram Jaccard >= 0.8 matcher."""
from tools.canary.overlap import CandidateOverlap
from tools.canary.question_identity import grams
from tools.canary.native_corpus import canonical_question as clean_question

class HeldoutMatcher(CandidateOverlap):
    """Reuse CandidateOverlap's gram index with exact Jaccard-prefix retrieval.

    The legacy exact fingerprint and >=10-gram guard are intentionally unused.
    Prefix pruning is lossless: J>=4/5 requires intersection>=ceil(4*n/5),
    so every hit shares one of ANY n-ceil(4*n/5)+1 query grams. Rare grams
    minimize common-template postings while retaining the exact threshold.
    """
    def __init__(self, records, canonicalizer=None, allowed_splits=('test',)):
        self.clean = canonicalizer or clean_question
        merged = {}
        for row in records:
            if row['split'] not in allowed_splits:
                raise ValueError('Only full test-pool questions are allowed')
            text = self.clean(row['question'])
            merged.setdefault(text, []).append({k: row[k] for k in ('benchmark', 'split', 'heldout_id', 'question_variant') if k in row})
        self.provenance = {i: merged[text] for i, text in enumerate(merged)}
        super().__init__([dict(id=i, raw_problem=text) for i, text in enumerate(merged)])
        self.exact.clear()  # Never apply CandidateOverlap's legacy exact rule.
        self.stats = dict(unique_question_variants=len(merged), gram_keys=len(self.inverse),
                          empty_gram_variants=sum(not value for value in self.gs.values()))

    def match(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            return []
        query = grams(self.clean(prompt))
        n = len(query)
        if not n:
            return []
        prefix_size = n - (4 * n + 4) // 5 + 1
        prefix = sorted(query, key=lambda g: (len(self.inverse.get(g, ())), g))[:prefix_size]
        candidates = set()
        for g in prefix:
            candidates.update(self.inverse.get(g, ()))
        result = []
        for key in sorted(candidates):
            m = len(self.gs[key])
            if not m or 5 * m < 4 * n or 4 * m > 5 * n:
                continue
            overlap = len(query & self.gs[key])
            union = n + m - overlap
            if 5 * overlap >= 4 * union:
                result.extend(dict(meta, method='word5gram_jaccard_ge_0.8', score=overlap / union)
                              for meta in self.provenance[key])
        return result

    def matches(self, prompt):
        return {r['heldout_id'] for r in self.match(prompt)}


class ProtectedMatcher(HeldoutMatcher):
    """Exclude validation and test questions by normalized exact or 5-gram Jaccard."""
    def __init__(self, records):
        import re
        def normalize(text):
            return re.sub(r'\s+', ' ', clean_question(text)).strip().casefold()
        super().__init__(records, canonicalizer=normalize, allowed_splits=('test', 'validation'))
        self.exact_provenance = {}
        for row in records:
            key = self.clean(row['question'])
            if key:
                self.exact_provenance.setdefault(key, []).append({k:row[k] for k in
                    ('benchmark','split','heldout_id','question_variant') if k in row})

    def match(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            return []
        exact = self.exact_provenance.get(self.clean(prompt), [])
        if exact:
            return [dict(row, method='normalized_exact', score=1.0) for row in exact]
        return super().match(prompt)

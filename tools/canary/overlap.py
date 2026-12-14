"""Original exact and 5-gram question overlap matcher."""
from collections import defaultdict, Counter
from tools.canary.question_identity import fingerprint, grams

class CandidateOverlap:
    """Find which candidate dev questions collide with any training user turn."""
    def __init__(self, candidates):
        self.exact = defaultdict(set); self.inverse = defaultdict(set); self.gs = {}
        for r in candidates:
            key = r['id']; text = r['raw_problem']
            self.exact[fingerprint(text)].add(key)
            self.gs[key] = grams(text)
            for g in self.gs[key]: self.inverse[g].add(key)

    def matches(self, text):
        hits = set(self.exact.get(fingerprint(text), ()))
        query = grams(text)
        if len(query) >= 10:
            counts = Counter(k for g in query for k in self.inverse.get(g, ()))
            hits.update(k for k, n in counts.items() if n/(len(query)+len(self.gs[k])-n) >= .8)
        return hits

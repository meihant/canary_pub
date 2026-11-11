"""Original question identity and overlap shingles."""
import re
import hashlib

def canonical(text):
    # Same question identity as the existing Dolci training/validation split.
    return re.sub(r'\s+', '', text).casefold()

def fingerprint(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()

def grams(text):
    words = re.findall(r'\w+', text.casefold())
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}

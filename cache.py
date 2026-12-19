"""An online SafeMinCache (Algorithms 1 and 2 of the paper).

Thresholds lambda_1..3 come from offline calibration (see crc.py and
experiments/03_run_trials.py). The cache itself is a plain in-memory
store; swap the FAISS flat index for HNSW (faiss.IndexHNSWFlat) at scale.

Example
-------
>>> from sentence_transformers import SentenceTransformer, CrossEncoder
>>> cache = SafeMinCache(SentenceTransformer("sentence-transformers/paraphrase-albert-small-v2"),
...                      scorer=clf, cross_encoder=CrossEncoder("cross-encoder/stsb-distilroberta-base"),
...                      thresholds=(np.inf, 0.83, 0.71), p_lo=0.2)
>>> cache.insert("How do I learn Python?", "Start with ...")
>>> response, stage = cache.lookup("What is the best way to learn Python?")
"""
import numpy as np
import pandas as pd

from .candidates import FEATURES
from .guard import guard_pass, slots_en
from .minhash import LSHIndex, MinHasher
from .text import normalise_en, shingles, word_set


class SafeMinCache:
    def __init__(self, encoder, scorer, cross_encoder=None, thresholds=(np.inf, np.inf, np.inf),
                 p_lo=0.2, slot_fn=slots_en, normalise=normalise_en, lang="en",
                 k=128, bands=16, rows=8, topk=5, max_lsh=20):
        self.encoder, self.scorer, self.cross_encoder = encoder, scorer, cross_encoder
        self.l1, self.l2, self.l3 = thresholds
        self.p_lo, self.slot_fn, self.normalise, self.lang = p_lo, slot_fn, normalise, lang
        self.hasher = MinHasher(k)
        self.lsh = LSHIndex(bands, rows)
        self.topk, self.max_lsh = topk, max_lsh
        self.exact = {}
        self.prompts, self.responses, self.sigs, self.embs, self.words, self.slots = [], [], [], [], [], []

    # ------------------------------------------------------------------ insert
    def insert(self, prompt: str, response: str) -> None:
        key = self.normalise(prompt)
        sh = shingles(prompt, self.lang)
        sig = self.hasher.signature(sh)
        self.exact.setdefault(key, len(self.prompts))
        self.lsh.add(sig)
        self.prompts.append(prompt); self.responses.append(response); self.sigs.append(sig)
        self.embs.append(self.encoder.encode([prompt], normalize_embeddings=True)[0])
        self.words.append(word_set(sh)); self.slots.append(self.slot_fn(prompt))

    # ------------------------------------------------------------------ lookup
    def _features(self, j, sig, emb, words, n_words, slots, in_lsh):
        lj = len(self.normalise(self.prompts[j]).split())
        return [float((self.sigs[j] == sig).mean()), float(self.embs[j] @ emb),
                len(self.words[j] & words) / max(1, len(self.words[j] | words)),
                min(lj, n_words) / max(1, max(lj, n_words)),
                float(self.slots[j]["n"] == slots["n"]), float(self.slots[j]["neg"] == slots["neg"]),
                float(in_lsh)]

    def lookup(self, prompt: str):
        """Return (response or None, stage). stage is 0-3 for a hit, 'miss' otherwise."""
        key = self.normalise(prompt)
        if key in self.exact:                                      # stage 0
            return self.responses[self.exact[key]], 0
        if not self.prompts:
            return None, "miss"
        sh = shingles(prompt, self.lang)
        sig = self.hasher.signature(sh)
        slots = self.slot_fn(prompt)
        lsh_c = [j for j in self.lsh.query(sig, self.max_lsh) if guard_pass(slots, self.slots[j])]
        if lsh_c:                                                  # stage 1
            j1 = max(lsh_c, key=lambda j: (self.sigs[j] == sig).mean())
            if (self.sigs[j1] == sig).mean() > self.l1:
                return self.responses[j1], 1
        emb = self.encoder.encode([prompt], normalize_embeddings=True)[0]
        E = np.stack(self.embs)
        nn = list(np.argsort(-(E @ emb))[:self.topk])
        cand = [j for j in set(lsh_c) | set(int(j) for j in nn) if guard_pass(slots, self.slots[j])]
        if not cand:
            return None, "miss"
        words, n_words, lsh_set = word_set(sh), len(key.split()), set(lsh_c)
        X = pd.DataFrame([self._features(j, sig, emb, words, n_words, slots, j in lsh_set) for j in cand],
                         columns=FEATURES)
        p = self.scorer.predict_proba(X)[:, 1]
        j2, p2 = cand[int(p.argmax())], float(p.max())
        if p2 > self.l2:                                           # stage 2
            return self.responses[j2], 2
        if self.cross_encoder is not None and p2 >= self.p_lo:    # stage 3
            if float(self.cross_encoder.predict([(prompt, self.prompts[j2])])[0]) > self.l3:
                return self.responses[j2], 3
        return None, "miss"

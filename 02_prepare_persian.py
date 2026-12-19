"""Prepare the Persian medical stress test: generate the data, sign, encode,
build candidate pairs, score them with the QQP-trained scorer (no retraining),
and compute stage tables, cross-encoder scores and baselines.

Needs artifacts/qqp_scorer.pkl from 01_prepare_qqp.py. About 5 minutes.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find common.py

import pickle

import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer

from common import ART, CROSS_ENCODER, DATA, ENCODER_FA
from safemincache.candidates import (FEATURES, add_verifier_scores, build_pairs,
                                     charset_jaccard_top1, cosine_top1, stage_table)
from safemincache.guard import PersianSlotExtractor, guard_pass
from safemincache.minhash import MinHasher
from safemincache.persian_medical import LEXICONS, generate
from safemincache.text import normalise_fa, shingles, word_set

q1, k1, q2, k2 = generate()
k1, k2 = np.array(k1), np.array(k2)
out = DATA / "persian_medical"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"cached_prompt": q1, "cache_key": k1}).to_csv(out / "cache.csv", index=False)
pd.DataFrame({"query": q2, "query_key": k2, "key_in_cache": np.isin(k2, k1)}).to_csv(out / "queries.csv", index=False)
print("cache", len(q1), "requests", len(q2), "answerable", np.isin(k2, k1).mean().round(3))

hasher = MinHasher(128, seed=7)
enc = SentenceTransformer(ENCODER_FA, device="cpu")
sh1, sh2 = [shingles(s, "fa") for s in q1], [shingles(s, "fa") for s in q2]
mh1, mh2 = np.stack([hasher.signature(s) for s in sh1]), np.stack([hasher.signature(s) for s in sh2])
e1 = enc.encode(q1, batch_size=256, normalize_embeddings=True)
e2 = enc.encode(q2, batch_size=256, normalize_embeddings=True)
slots = PersianSlotExtractor(LEXICONS)


def correct(i, j):
    return bool(k1[j] == k2[i])


CF = build_pairs(mh1, mh2, e1, e2, [word_set(s) for s in sh1], [word_set(s) for s in sh2],
                 [len(normalise_fa(s).split()) for s in q1], [len(normalise_fa(s).split()) for s in q2],
                 [slots(s) for s in q1], [slots(s) for s in q2], correct, guard_pass)
clf = pickle.load(open(ART / "qqp_scorer.pkl", "rb"))
CF["p"] = clf.predict_proba(CF[FEATURES].astype(float))[:, 1]
print("guard keeps correct:", CF[CF.correct].guard.mean().round(4),
      " guard rejects wrong:", (~CF[~CF.correct].guard).mean().round(4))

n = len(q2)
FG, FN = stage_table(CF, n, True), stage_table(CF, n, False)
print("verifier pairs", add_verifier_scores([FG, FN], q2, q1, CrossEncoder(CROSS_ENCODER, device="cpu")))
cos, wcos = cosine_top1(CF, n)
cj, wcj = charset_jaccard_top1(q1, q2, correct)
FB = pd.DataFrame({"cos": cos, "wcos": wcos, "cj": cj, "wcj": wcj})
pickle.dump(dict(STG=FG, STN=FN, BL=FB, answerable=np.isin(k2, k1)), open(ART / "fa_tables.pkl", "wb"))
print("done")

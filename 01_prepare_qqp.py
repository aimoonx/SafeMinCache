"""Prepare the QQP workload: splits, MinHash signatures, embeddings, candidate
pairs, the stage-2 scorer, stage tables, cross-encoder scores and baselines.

Output: artifacts/qqp_*.pkl  (about 35 minutes on a two-core CPU; most of it
is sentence encoding and the cross-encoder).
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find common.py

import pickle
import time

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.ensemble import HistGradientBoostingClassifier

from common import ART, CROSS_ENCODER, ENCODER_EN, QQP_POOL, QQP_SPLIT_SEED, QQP_TRAIN
from safemincache.candidates import (FEATURES, add_verifier_scores, build_pairs,
                                     charset_jaccard_top1, cosine_top1, stage_table)
from safemincache.guard import guard_pass, slots_en
from safemincache.minhash import MinHasher
from safemincache.text import normalise_en, shingles, word_set

t0 = time.time()
path = hf_hub_download("nyu-mll/glue", "qqp/validation-00000-of-00001.parquet",
                       repo_type="dataset", local_dir=ART / "hf")
qqp = pd.read_parquet(path).dropna()
qqp = qqp[(qqp.question1.str.strip() != "") & (qqp.question2.str.strip() != "")]
qqp = qqp[qqp.question1.str.strip().str.lower() != qqp.question2.str.strip().str.lower()]
idx = np.random.default_rng(QQP_SPLIT_SEED).permutation(len(qqp))
splits = {"train": qqp.iloc[idx[:QQP_TRAIN]].reset_index(drop=True),
          "pool": qqp.iloc[idx[QQP_TRAIN:QQP_TRAIN + QQP_POOL]].reset_index(drop=True)}
print({k: (len(v), round(v.label.mean(), 3)) for k, v in splits.items()})

hasher = MinHasher(128, seed=7)
encoder = SentenceTransformer(ENCODER_EN, device="cpu")
data = {}
for name, df in splits.items():
    q1, q2 = df.question1.tolist(), df.question2.tolist()
    sh1, sh2 = [shingles(s) for s in q1], [shingles(s) for s in q2]
    data[name] = dict(
        q1=q1, q2=q2, y=df.label.values,
        mh1=np.stack([hasher.signature(s) for s in sh1]), mh2=np.stack([hasher.signature(s) for s in sh2]),
        w1=[word_set(s) for s in sh1], w2=[word_set(s) for s in sh2],
        e1=encoder.encode(q1, batch_size=256, normalize_embeddings=True),
        e2=encoder.encode(q2, batch_size=256, normalize_embeddings=True))
    print(name, "signed and encoded", round(time.time() - t0), "s")


def pairs_for(d):
    q1n = [normalise_en(s) for s in d["q1"]]

    def correct(i, j):   # labelled duplicate, and the entry is the request's own first question
        return bool(d["y"][i] == 1 and (j == i or q1n[j] == q1n[i]))

    return build_pairs(d["mh1"], d["mh2"], d["e1"], d["e2"], d["w1"], d["w2"],
                       [len(s.split()) for s in q1n], [len(normalise_en(s).split()) for s in d["q2"]],
                       [slots_en(s) for s in d["q1"]], [slots_en(s) for s in d["q2"]],
                       correct, guard_pass), correct


CT, _ = pairs_for(data["train"])
CP, correct_pool = pairs_for(data["pool"])
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
clf.fit(CT[FEATURES].astype(float), CT.correct)
CP["p"] = clf.predict_proba(CP[FEATURES].astype(float))[:, 1]
print("candidate pairs: train", len(CT), "pool", len(CP))

d = data["pool"]
n = len(d["q2"])
STG, STN = stage_table(CP, n, True), stage_table(CP, n, False)
ce = CrossEncoder(CROSS_ENCODER, device="cpu")
print("verifier pairs", add_verifier_scores([STG, STN], d["q2"], d["q1"], ce))

cos, wcos = cosine_top1(CP, n)
cj, wcj = charset_jaccard_top1(d["q1"], d["q2"], correct_pool)
BL = pd.DataFrame({"cos": cos, "wcos": wcos, "cj": cj, "wcj": wcj})

cache_norm = {normalise_en(s) for s in d["q1"]}
exact = np.array([normalise_en(s) in cache_norm for s in d["q2"]])
pickle.dump(dict(STG=STG, STN=STN, BL=BL, y=d["y"], exact=exact), open(ART / "qqp_tables.pkl", "wb"))
pickle.dump(clf, open(ART / "qqp_scorer.pkl", "wb"))
CP.to_pickle(ART / "qqp_pool_pairs.pkl")
print("done in", round(time.time() - t0), "s;", int(exact.sum()), "requests identical to a cached prompt")

"""Micro-benchmark of lookup operations against cache size (Fig. 5a) and the
expected cost per request at N = 100k (Fig. 5b).

Vector indices hold random unit vectors (timing only); MinHash signatures
come from real QQP training questions. About 10 minutes; needs ~4 GB RAM at
N = 300k.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find common.py

import pickle
import time

import faiss
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder, SentenceTransformer

from common import ART, CROSS_ENCODER, ENCODER_EN, QUICK, RESULTS
from safemincache.candidates import FEATURES
from safemincache.minhash import LSHIndex, MinHasher
from safemincache.text import normalise_en, shingles


def timed(fn, reps):
    out = []
    for r in range(reps):
        t = time.perf_counter(); fn(r); out.append(time.perf_counter() - t)
    return np.array(out) * 1000


tr = pd.read_parquet(hf_hub_download("nyu-mll/glue", "qqp/train-00000-of-00001.parquet",
                                     repo_type="dataset", local_dir=ART / "hf"))
texts = pd.unique(pd.concat([tr.question1, tr.question2]).dropna())
texts = texts[np.random.default_rng(3).permutation(len(texts))]
val = pd.read_parquet(hf_hub_download("nyu-mll/glue", "qqp/validation-00000-of-00001.parquet",
                                      repo_type="dataset", local_dir=ART / "hf"))
queries = val.question2.dropna().tolist()[:300]

hasher = MinHasher(128, seed=7)
enc = SentenceTransformer(ENCODER_EN, device="cpu")
ce = CrossEncoder(CROSS_ENCODER, device="cpu")
clf = pickle.load(open(ART / "qqp_scorer.pkl", "rb"))
feat = pd.DataFrame(np.random.default_rng(0).random((25, len(FEATURES))), columns=FEATURES)

fixed = {"encode_albert": timed(lambda r: enc.encode([queries[r]], normalize_embeddings=True), 300),
         "cross_encoder": timed(lambda r: ce.predict([(queries[r], queries[(r + 1) % 300])]), 200),
         "minhash_sign": timed(lambda r: hasher.signature(shingles(queries[r])), 300),
         "farmhash_dict": timed(lambda r: hash(normalise_en(queries[r])) in {}, 300),
         "classifier_25cands": timed(lambda r: clf.predict_proba(feat), 300)}
pd.DataFrame([dict(op=k, p50=np.median(v), p99=np.quantile(v, 0.99)) for k, v in fixed.items()]
             ).round(4).to_csv(RESULTS / "latency_fixed_ops.csv", index=False)

qsig = np.stack([hasher.signature(shingles(q)) for q in queries])
qemb = enc.encode(queries, normalize_embeddings=True).astype(np.float32)
rows = []
for N in ([1000, 10000] if QUICK else [1000, 10000, 100000, 300000]):
    lsh = LSHIndex(16, 8)
    for s in texts[:N]:
        lsh.add(hasher.signature(shingles(s)))
    E = np.random.default_rng(3).standard_normal((N, 768)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    flat = faiss.IndexFlatIP(768); flat.add(E)
    hnsw = faiss.IndexHNSWFlat(768, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 80; hnsw.add(E); hnsw.hnsw.efSearch = 64
    chars = sorted(set("".join(texts[:N]))); ci = {c: k for k, c in enumerate(chars)}
    CB = np.zeros((N, len(chars)), np.float32)
    for r, s in enumerate(texts[:N]):
        CB[r, [ci[c] for c in set(s)]] = 1
    nC = CB.sum(1)

    def charscan(r):
        v = np.zeros(len(chars), np.float32)
        v[[ci[c] for c in set(queries[r]) if c in ci]] = 1
        I = CB @ v
        (I / (v.sum() + nC - I)).argmax()

    for name, fn in [("lsh_lookup", lambda r: lsh.query(qsig[r])), ("faiss_flat", lambda r: flat.search(qemb[r:r + 1], 5)),
                     ("faiss_hnsw", lambda r: hnsw.search(qemb[r:r + 1], 5)), ("charset_scan_v1", charscan)]:
        x = timed(fn, 200)
        rows.append(dict(N=N, op=name, p50=np.median(x), p99=np.quantile(x, 0.99)))
    print(N, "done")
    del E, flat, hnsw, CB
pd.DataFrame(rows).round(4).to_csv(RESULTS / "latency_scaling.csv", index=False)

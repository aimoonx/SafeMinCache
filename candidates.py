"""Candidate generation, pair features and per-request stage tables.

Used offline by the experiment scripts: every request (a "query" q2) is
compared with a fixed cache of prompts (q1). Candidates are the union of
MinHash-LSH candidates (at most 20) and the top-5 nearest neighbours by
cosine similarity of normalised sentence embeddings.
"""
import numpy as np
import pandas as pd

from .minhash import LSHIndex
from .text import word_set

FEATURES = ["jmh", "cos", "wjac", "lenr", "num_ok", "neg_ok", "in_lsh"]


def build_pairs(cache_sigs, query_sigs, cache_emb, query_emb, cache_words, query_words,
                cache_len, query_len, slot_cache, slot_query, correct_fn,
                guard_fn, bands=16, rows=8, topk=5, max_lsh=20):
    """Return one row per (request, candidate) with features, guard decision and correctness.

    correct_fn(i, j) -> bool : whether cached entry j answers request i.
    guard_fn(slots_a, slots_b) -> bool : True when the candidate passes the guard.
    """
    import faiss
    lsh = LSHIndex(bands, rows)
    for s in cache_sigs:
        lsh.add(s)
    index = faiss.IndexFlatIP(cache_emb.shape[1])
    index.add(cache_emb.astype(np.float32))
    _, nn = index.search(query_emb.astype(np.float32), topk)
    rows_out = []
    for i in range(len(query_sigs)):
        lsh_c = lsh.query(query_sigs[i], max_lsh)
        lsh_set = set(lsh_c)
        for j in lsh_set | set(nn[i].tolist()):
            rows_out.append((
                i, j, j in lsh_set,
                float((cache_sigs[j] == query_sigs[i]).mean()),
                float(cache_emb[j] @ query_emb[i]),
                len(cache_words[j] & query_words[i]) / max(1, len(cache_words[j] | query_words[i])),
                min(cache_len[j], query_len[i]) / max(1, max(cache_len[j], query_len[i])),
                slot_cache[j]["n"] == slot_query[i]["n"],
                slot_cache[j]["neg"] == slot_query[i]["neg"],
                guard_fn(slot_cache[j], slot_query[i]),
                correct_fn(i, j)))
    return pd.DataFrame(rows_out, columns=["q", "c", "in_lsh", "jmh", "cos", "wjac", "lenr",
                                           "num_ok", "neg_ok", "guard", "correct"])


def stage_table(pairs: pd.DataFrame, n_requests: int, use_guard: bool) -> pd.DataFrame:
    """Per-request stage-1 and stage-2 scores, wrong flags and the stage-2 candidate."""
    G = pairs[pairs.guard] if use_guard else pairs
    out = pd.DataFrame(index=range(n_requests))
    L = G[G.in_lsh].sort_values("jmh", ascending=False).drop_duplicates("q").set_index("q")
    out["s1"] = L.jmh.reindex(out.index).fillna(-1)
    out["w1"] = (~L.correct).reindex(out.index).fillna(True).astype(bool)
    P = G.sort_values("p", ascending=False).drop_duplicates("q").set_index("q")
    out["s2"] = P.p.reindex(out.index).fillna(-1)
    out["w2"] = (~P.correct).reindex(out.index).fillna(True).astype(bool)
    out["c2"] = P.c.reindex(out.index).fillna(-1).astype(int)
    return out


def add_verifier_scores(tables, query_texts, cache_texts, cross_encoder, min_p=0.05, batch_size=64):
    """Cross-encoder score of each request's stage-2 candidate (only where p >= min_p)."""
    keys = sorted({(i, int(c)) for T in tables for i, c, s in zip(T.index, T.c2, T.s2)
                   if c >= 0 and s >= min_p})
    scores = cross_encoder.predict([(query_texts[i], cache_texts[j]) for i, j in keys],
                                   batch_size=batch_size) if keys else []
    sc = dict(zip(keys, scores))
    for T in tables:
        T["s3"] = [sc.get((i, int(c)), -1) for i, c in zip(T.index, T.c2)]
    return len(keys)


def charset_jaccard_top1(cache_texts, query_texts, correct_fn, chunk=2000):
    """MinCache v1 resemblance: exact Jaccard of distinct-character sets, best over the cache."""
    chars = sorted(set("".join(cache_texts + query_texts)))
    ci = {c: k for k, c in enumerate(chars)}

    def bits(lst):
        M = np.zeros((len(lst), len(chars)), np.float32)
        for r, s in enumerate(lst):
            M[r, [ci[c] for c in set(s)]] = 1
        return M

    C1, C2 = bits(cache_texts), bits(query_texts)
    n1 = C1.sum(1)
    best = np.zeros(len(query_texts))
    wrong = np.zeros(len(query_texts), bool)
    for s in range(0, len(query_texts), chunk):
        I = C2[s:s + chunk] @ C1.T
        J = I / (C2[s:s + chunk].sum(1)[:, None] + n1[None, :] - I)
        a = J.argmax(1)
        best[s:s + chunk] = J[np.arange(len(a)), a]
        for k, j in enumerate(a):
            wrong[s + k] = not correct_fn(s + k, j)
    return best, wrong


def cosine_top1(pairs: pd.DataFrame, n_requests: int):
    """GPTCache baseline: best cosine candidate per request and whether it is wrong."""
    top = pairs.sort_values("cos", ascending=False).drop_duplicates("q").set_index("q").reindex(range(n_requests))
    return top.cos.values, (~top.correct.astype(bool)).values

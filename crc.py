"""Conformal risk control for the SafeMinCache cascade (Algorithms 3 and 4).

Per-request stage tables hold, for every request:
  s1, w1 : stage-1 score (best MinHash resemblance among guarded LSH candidates)
           and whether that candidate is wrong;
  s2, w2 : stage-2 score (best fused score p among guarded candidates) and
           whether that candidate is wrong;
  s3     : cross-encoder score of the stage-2 candidate (-1 when not computed).
A missing candidate is encoded as score -1 and wrong = True.
"""
import numpy as np


def crc_threshold(scores, wrong, reach, eps):
    """Smallest lambda with (#{wrong reached proposals with s > lambda} + 1)/(n + 1) <= eps.

    Exits use the strict rule s > lambda (right-continuous loss). Returns +inf
    (stage off) when the budget is below 1/(n + 1).
    """
    n = len(scores)
    if 1.0 / (n + 1) > eps:
        return np.inf
    bad = np.sort(scores[reach & wrong])
    cand = np.concatenate([[-np.inf], np.nextafter(bad, np.inf)])   # s >= nextafter(b)  <=>  s > b
    cnt = len(bad) - np.searchsorted(bad, cand, side="left")
    ok = (cnt + 1) / (n + 1) <= eps
    return cand[ok].min() if ok.any() else np.inf


def run_cascade(T, idx, lam, p_lo, use=(1, 1, 1)):
    """Apply thresholds lam = (l1, l2, l3) to the requests idx of stage table T."""
    s1, w1, s2, w2, s3 = [T[c].values[idx] for c in ("s1", "w1", "s2", "w2", "s3")]
    h1 = (s1 >= lam[0]) & bool(use[0])
    r2 = ~h1
    h2 = r2 & (s2 >= lam[1]) & bool(use[1])
    r3 = r2 & ~h2 & (s2 >= p_lo) & (s3 > -1) & bool(use[2])
    h3 = r3 & (s3 >= lam[2])
    hit = h1 | h2 | h3
    wrong = (h1 & w1) | ((h2 | h3) & w2)
    return dict(hit=hit, wrong=wrong, h1=h1, h2=h2, h3=h3, r3=r3)


def calibrate(T, folds, eps_vec, p_lo, use=(1, 1, 1)):
    """Stage-wise conformal risk control on disjoint folds (Algorithm 3)."""
    lam = [np.inf, np.inf, np.inf]
    for k in range(3):
        if not use[k] or eps_vec[k] <= 0:
            continue
        f = folds[k]
        s1, w1, s2, w2, s3 = [T[c].values[f] for c in ("s1", "w1", "s2", "w2", "s3")]
        if k == 0:
            s, w, reach = s1, w1, np.ones(len(f), bool)
        else:
            h1 = (s1 >= lam[0]) & bool(use[0])
            if k == 1:
                s, w, reach = s2, w2, ~h1
            else:
                h2 = ~h1 & (s2 >= lam[1]) & bool(use[1])
                reach = ~h1 & ~h2 & (s2 >= p_lo) & (s3 > -1)
                s, w = s3, w2
        lam[k] = crc_threshold(s, w, reach, eps_vec[k])
    return lam


def single_stage(scores, wrong, cal, test, eps):
    """A single calibrated threshold (the 'calibrated cosine' and 'fused only' baselines)."""
    lam = crc_threshold(scores[cal], wrong[cal], np.ones(len(cal), bool), eps)
    h = scores[test] >= lam
    z = np.zeros_like(h)
    return dict(hit=h, wrong=h & wrong[test], h1=z, h2=h, h3=z, r3=z)


def metrics(out, answerable):
    """FHR, hit rate, precision, recall (correct hits / answerable requests), stage shares."""
    correct = out["hit"] & ~out["wrong"]
    return dict(FHR=out["wrong"].mean(), hit=out["hit"].mean(),
                prec=correct.sum() / max(1, out["hit"].sum()),
                recall=correct.sum() / max(1, answerable.sum()),
                st1=np.mean(out["h1"]), st2=np.mean(out["h2"]), st3=np.mean(out["h3"]),
                ver=np.mean(out["r3"]))


BUDGET_GRID = [(a / 10, b / 10, round(1 - a / 10 - b / 10, 1))
               for a in range(11) for b in range(11) if a + b <= 10]


def select_budget_split(T, dev, answerable, eps, p_lo, digits):
    """Algorithm 4: maximise recall rounded to `digits`, then prefer the largest stage-1 share."""
    folds = np.array_split(dev, 3)
    best = None
    for g in BUDGET_GRID:
        lam = calibrate(T, folds, [eps * x for x in g], p_lo)
        m = metrics(run_cascade(T, dev, lam, p_lo), answerable[dev])
        key = (round(m["recall"], digits), m["st1"])
        if best is None or key > best[0]:
            best = (key, g)
    return best[1]

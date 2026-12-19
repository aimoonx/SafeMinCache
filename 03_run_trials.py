"""Calibration/test trials for all methods (Tables 3-5, Figs. 3-4).

Reads artifacts/qqp_tables.pkl and artifacts/fa_tables.pkl and writes
results/results_summary.csv, results/budget_split.csv,
results/crc_validity_qqp_2000trials.csv and the per-trial files used by the
figures (results/trials_qqp.csv, results/trials_fa.csv). About 2 minutes.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find common.py

import pickle

import numpy as np
import pandas as pd

from common import (ART, EPS_FA, EPS_QQP, FA_DEV, FA_DEV_SEED, P_LO, QQP_DEV, QQP_DEV_SEED,
                    RESULTS, TRIALS, VALIDITY_TRIALS)
from safemincache.crc import calibrate, metrics, run_cascade, select_budget_split, single_stage


def static_rows(BL, te, ans):
    h = BL.cos.values[te] >= 0.70
    z = np.zeros_like(h)
    gpt = metrics(dict(hit=h, wrong=h & BL.wcos.values[te], h1=z, h2=h, h3=z, r3=z), ans)
    h1 = BL.cj.values[te] >= 0.75
    h2 = ~h1 & (BL.cos.values[te] >= 0.70)
    mc = metrics(dict(hit=h1 | h2, wrong=(h1 & BL.wcj.values[te]) | (h2 & BL.wcos.values[te]),
                      h1=h1, h2=h2, h3=np.zeros_like(h1), r3=np.zeros_like(h1)), ans)
    return [("GPTCache (cos≥0.70)", gpt), ("MinCache (char-set J≥0.75, cos≥0.70)", mc)]


def trials(tab, ans_all, pool, n_cal, eps_list, alloc, seed0, n_trials, extra=True):
    STG, STN, BL = tab["STG"], tab["STN"], tab["BL"]
    cos, wcos = BL.cos.values, BL.wcos.values.astype(bool)
    rows = []
    for t in range(n_trials):
        r = np.random.default_rng(seed0 + t).permutation(pool)
        cal, te = r[:n_cal], r[n_cal:]
        folds = np.array_split(cal, 3)
        ans = ans_all[te]
        for name, m in static_rows(BL, te, ans):
            rows.append(dict(trial=t, eps=np.nan, method=name, **m))
        for e in eps_list:
            rows.append(dict(trial=t, eps=e, method="CRC-cosine", **metrics(single_stage(cos, wcos, cal, te, e), ans)))
            if extra:
                rows.append(dict(trial=t, eps=e, method="CRC-fused (stage 2 only)",
                                 **metrics(single_stage(STG.s2.values, STG.w2.values, cal, te, e), ans)))
            g = alloc[e]
            for name, T, use in [("SafeMinCache", STG, (1, 1, 1)), ("SafeMinCache w/o guard", STN, (1, 1, 1)),
                                 ("SafeMinCache w/o verifier", STG, (1, 1, 0))]:
                gg = list(g) if use[2] else [g[0], g[1] + g[2], 0]
                lam = calibrate(T, folds, [e * x for x in gg], P_LO, use)
                rows.append(dict(trial=t, eps=e, method=name, **metrics(run_cascade(T, te, lam, P_LO, use), ans)))
            if extra:
                lam = calibrate(STG, folds, [e / 3] * 3, P_LO)
                rows.append(dict(trial=t, eps=e, method="SafeMinCache (equal split)",
                                 **metrics(run_cascade(STG, te, lam, P_LO), ans)))
    return pd.DataFrame(rows)


AGG = dict(FHR=("FHR", "mean"), FHR_se=("FHR", lambda x: x.std() / np.sqrt(len(x))),
           FHR_q90=("FHR", lambda x: x.quantile(0.9)), hit=("hit", "mean"), recall=("recall", "mean"),
           precision=("prec", "mean"), stage1=("st1", "mean"), stage2=("st2", "mean"),
           stage3=("st3", "mean"), verifier_calls=("ver", "mean"))

# ------------------------------------------------------------------ QQP
q = pickle.load(open(ART / "qqp_tables.pkl", "rb"))
ans_q = q["y"].astype(int)
perm = np.random.default_rng(QQP_DEV_SEED).permutation(len(q["STG"]))
dev = np.array([i for i in perm[:QQP_DEV] if not q["exact"][i]])      # stage-0 hits are error-free: removed
rest = np.array([i for i in perm[QQP_DEV:] if not q["exact"][i]])
alloc_q = {e: select_budget_split(q["STG"], dev, ans_q, e, P_LO, digits=3) for e in EPS_QQP}
print("QQP: dev", len(dev), "evaluation pool", len(rest), "budget split", alloc_q)
RQ = trials(q, ans_q, rest, len(rest) // 2, EPS_QQP, alloc_q, 1000, TRIALS)
RQ.to_csv(RESULTS / "trials_qqp.csv", index=False)

chk = []
for e in EPS_QQP:
    o = []
    for t in range(VALIDITY_TRIALS):
        r = np.random.default_rng(50000 + t).permutation(rest)
        cal, te = r[:len(rest) // 2], r[len(rest) // 2:]
        lam = calibrate(q["STG"], np.array_split(cal, 3), [e * x for x in alloc_q[e]], P_LO)
        o.append(run_cascade(q["STG"], te, lam, P_LO)["wrong"].mean())
    o = np.array(o)
    chk.append(dict(eps=e, mean_FHR=o.mean(), se=o.std() / np.sqrt(len(o)),
                    share_trials_above_eps=(o > e).mean(), q90=np.quantile(o, 0.9)))
pd.DataFrame(chk).round(5).to_csv(RESULTS / "crc_validity_qqp_2000trials.csv", index=False)

# ------------------------------------------------------------------ Persian
f = pickle.load(open(ART / "fa_tables.pkl", "rb"))
ans_f = f["answerable"].astype(int)
perm = np.random.default_rng(FA_DEV_SEED).permutation(len(f["STG"]))
dev_f, rest_f = perm[:FA_DEV], perm[FA_DEV:]
alloc_f = {e: select_budget_split(f["STG"], dev_f, ans_f, e, P_LO, digits=2) for e in EPS_FA}
print("Persian budget split", alloc_f)
RF = trials(f, ans_f, rest_f, len(rest_f) // 2, EPS_FA, alloc_f, 7000, TRIALS, extra=False)
RF.to_csv(RESULTS / "trials_fa.csv", index=False)

TQ = RQ.groupby(["method", "eps"], dropna=False).agg(**AGG).reset_index(); TQ.insert(0, "dataset", "QQP")
TF = RF.groupby(["method", "eps"], dropna=False).agg(**AGG).reset_index(); TF.insert(0, "dataset", "Persian medical (synthetic)")
TQ["trials"] = TF["trials"] = TRIALS
pd.concat([TQ, TF]).round(5).to_csv(RESULTS / "results_summary.csv", index=False)
pd.DataFrame([dict(dataset="QQP", eps=e, eps1=g[0], eps2=g[1], eps3=g[2]) for e, g in alloc_q.items()] +
             [dict(dataset="Persian", eps=e, eps1=g[0], eps2=g[1], eps3=g[2]) for e, g in alloc_f.items()]
             ).to_csv(RESULTS / "budget_split.csv", index=False)
print(pd.concat([TQ, TF])[["dataset", "method", "eps", "FHR", "recall", "precision"]].round(4).to_string())

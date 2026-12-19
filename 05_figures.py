"""Draw Figs. 1, 3, 4 and 5 of the paper (vector PDF) and the cost model table.

Reads artifacts/*_tables.pkl and the CSV files written by scripts 03 and 04.
Fonts: Liberation Sans (metric-compatible with Helvetica), falling back to
any available sans serif.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find common.py

import pickle

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from common import ART, FIGURES, RESULTS

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.linewidth": 0.7, "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400, "axes.titlelocation": "left"})
PAL = dict(safe="#1F4E9C", fused="#7A8BA6", cos="#A3A3A3", noguard="#E08E2B", nover="#5FA8D3",
           equal="#8E6CC9", ok="#2E9E6A", bad="#C8453C", fa="#0F8B8D")


def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


q = pickle.load(open(ART / "qqp_tables.pkl", "rb"))
f = pickle.load(open(ART / "fa_tables.pkl", "rb"))
RQ = pd.read_csv(RESULTS / "trials_qqp.csv")
RF = pd.read_csv(RESULTS / "trials_fa.csv")

# ---------------------------------------------------------------- Fig. 1
B = q["BL"][~q["exact"]]
panels = [("QQP · ALBERT cosine", B.cos.values, B.wcos.values.astype(bool), 0.70, "cosine similarity"),
          ("QQP · character-set Jaccard", B.cj.values, B.wcj.values.astype(bool), 0.75, "Jaccard index of character sets"),
          ("Persian medical · MiniLM cosine", f["BL"].cos.values, f["BL"].wcos.values.astype(bool), 0.70, "cosine similarity")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=0.30))
for i, (ax, (t, s, w, thr, xl)) in enumerate(zip(axs, panels)):
    lo = 0.5 if i == 1 else 0.3
    bins = np.linspace(lo, 1.0, 36)
    for mask, col, lab in [(~w, PAL["ok"], "reusable"), (w, PAL["bad"], "not reusable")]:
        h, _ = np.histogram(np.clip(s[mask], lo, 1), bins=bins, density=True)
        ax.stairs(h, bins, fill=True, color=col, alpha=0.25, lw=0)
        ax.stairs(h, bins, color=col, lw=1.1, label=lab)
    ax.axvline(thr, color="#222222", lw=0.9, ls=(0, (4, 2)))
    ax.text(lo + 0.015 * (1 - lo) / 0.7, ax.get_ylim()[1] * 0.97,
            f"threshold {thr:.2f}:\n{(s[w] >= thr).mean() * 100:.0f}% of wrong\nneighbours pass",
            ha="left", va="top", fontsize=7, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BBBBBB", lw=0.5))
    ax.set_xlim(lo, 1.0); ax.set_ylim(bottom=0); ax.set_xlabel(xl); ax.set_title(t)
    if i == 0:
        ax.set_ylabel("density of requests")
    letter(ax, "abc"[i], -0.16 if i == 0 else -0.12)
axs[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.70), title="nearest entry", title_fontsize=7, fontsize=7)
fig.savefig(FIGURES / "fig_score_overlap.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.30))
ax = axs[0]
ax.plot([0, 0.11], [0, 0.11], color="#555555", lw=0.8, ls=(0, (4, 2)), zorder=1, label="realised = target")
for D, col, mk, lab, dx in [(RQ, PAL["safe"], "o", "QQP", -0.0016), (RF, PAL["fa"], "s", "Persian medical", 0.0016)]:
    s = D[D.method == "SafeMinCache"]; E = sorted(s.eps.unique())
    vp = ax.violinplot([s[s.eps == e].FHR.values for e in E], positions=np.array(E) + dx, widths=0.006, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(col); b.set_alpha(0.25); b.set_edgecolor("none")
    m = s.groupby("eps").FHR.mean()
    ax.plot(np.array(E) + dx, m.values, color=col, marker=mk, ms=4.2, label=lab, zorder=3, mec="white", mew=0.6)
ax.set_xlim(-0.003, 0.112); ax.set_ylim(-0.004, 0.122)
ax.set_xlabel("target risk ε"); ax.set_ylabel("realised false-hit rate"); ax.set_title("Realised risk tracks the target")
ax.legend(loc="upper left"); letter(ax, "a")
ax = axs[1]
meth = [("SafeMinCache", "SafeMinCache", PAL["safe"], "o", 1.6), ("SafeMinCache w/o verifier", "without verifier", PAL["nover"], "D", 1.1),
        ("CRC-fused (stage 2 only)", "fused score only", PAL["fused"], "^", 1.1), ("CRC-cosine", "calibrated cosine", PAL["cos"], "s", 1.1)]
for m_, lab, c, mk, lw in meth:
    g = RQ[RQ.method == m_].groupby("eps").recall; mu = g.mean() * 100
    if m_ == "SafeMinCache":
        ax.fill_between(mu.index, g.quantile(0.1) * 100, g.quantile(0.9) * 100, color=c, alpha=0.15, lw=0)
    ax.plot(mu.index, mu.values, color=c, marker=mk, ms=3.8, lw=lw, mec="white", mew=0.5, label=lab)
ax.set_xlim(0.004, 0.106); ax.set_ylim(0, 42); ax.legend(loc="lower right")
ax.set_xlabel("target risk ε"); ax.set_ylabel("correct hits (% of answerable)")
ax.set_title("More correct hits at equal risk (QQP)")
ax.text(0.02, 0.97, "↑ higher = better", transform=ax.transAxes, fontsize=7, color="#6B6B6B", va="top")
letter(ax, "b")
fig.savefig(FIGURES / "fig_risk_control.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.55, width_ratios=[1.15, 1]))
ax = axs[0]
var = [("SafeMinCache", "SafeMinCache (full)", PAL["safe"]), ("SafeMinCache w/o guard", "without slot guard", PAL["noguard"]),
       ("SafeMinCache w/o verifier", "without verifier", PAL["nover"]), ("SafeMinCache (equal split)", "equal budget split", PAL["equal"]),
       ("CRC-fused (stage 2 only)", "fused score only", PAL["fused"]), ("CRC-cosine", "calibrated cosine", PAL["cos"])]
for k, (m_, lab, c) in enumerate(var):
    y = len(var) - 1 - k
    for e, fc in [(0.01, "white"), (0.05, c)]:
        r = RQ[(RQ.method == m_) & (RQ.eps == e)].recall * 100
        ax.plot([r.quantile(.1), r.quantile(.9)], [y, y], color=c, lw=1.2, solid_capstyle="round")
        ax.plot(r.mean(), y, marker="o", ms=5.5, mfc=fc, mec=c, mew=1.2, ls="none")
ax.set_yticks(range(len(var))); ax.set_yticklabels([v[1] for v in var][::-1]); ax.set_ylim(-0.6, len(var) - 0.4)
ax.set_xlabel("correct hits (% of answerable)"); ax.set_xlim(0, 30)
ax.plot([], [], marker="o", mfc="white", mec="#444444", ls="none", label="ε = 0.01")
ax.plot([], [], marker="o", mfc="#444444", mec="#444444", ls="none", label="ε = 0.05")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8)
ax.set_title("Ablation on QQP"); letter(ax, "a", -0.42)
ax = axs[1]
E = [0.01, 0.02, 0.05]; w = 0.26
for j, (m_, lab, c) in enumerate([("CRC-cosine", "calibrated cosine", PAL["cos"]),
                                  ("SafeMinCache w/o guard", "SafeMinCache without guard", PAL["noguard"]),
                                  ("SafeMinCache", "SafeMinCache", PAL["safe"])]):
    mu = [RF[(RF.method == m_) & (RF.eps == e)].recall.mean() * 100 for e in E]
    xs = np.arange(3) + (j - 1) * w
    ax.bar(xs, mu, width=w * 0.92, color=c, label=lab, edgecolor="white", lw=0.4)
    if m_ == "SafeMinCache":
        for x, v in zip(xs, mu):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=c)
ax.set_xticks(range(3)); ax.set_xticklabels([f"ε = {e}" for e in E]); ax.set_ylim(0, 150)
ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.spines["left"].set_bounds(0, 100)
ax.set_ylabel("correct hits (% of answerable)"); ax.legend(loc="upper left", fontsize=7)
ax.set_title("Slot guard, Persian medical set"); letter(ax, "b", -0.2)
fig.savefig(FIGURES / "fig_ablation.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig. 5 and cost model
LT = pd.read_csv(RESULTS / "latency_scaling.csv"); LF = pd.read_csv(RESULTS / "latency_fixed_ops.csv").set_index("op").p50
Nref = 100000 if (LT.N == 100000).any() else LT.N.max()
L5 = LT[LT.N == Nref].set_index("op").p50
TQ = pd.read_csv(RESULTS / "results_summary.csv"); TQ = TQ[TQ.dataset == "QQP"].set_index(["method", "eps"])
mc_miss = 1 - RQ[RQ.method.str.startswith("MinCache")].st1.mean()
enc, ann, flat, scan = LF["encode_albert"], L5["faiss_hnsw"], L5["faiss_flat"], L5["charset_scan_v1"]
hashc = LF["farmhash_dict"] + LF["minhash_sign"] + L5["lsh_lookup"]; clf_, ce_ = LF["classifier_25cands"], LF["cross_encoder"]
rows = {"GPTCache, exact search": dict(encode=enc, index=flat), "GPTCache, HNSW": dict(encode=enc, index=ann),
        "MinCache": dict(scan=scan, encode=mc_miss * enc, index=mc_miss * ann),
        "SafeMinCache, no verifier": dict(hashing=hashc, encode=enc, index=ann, scorer=clf_)}
for e in (0.05, 0.01):
    rows[f"SafeMinCache, ε = {e}"] = dict(hashing=hashc, encode=enc, index=ann, scorer=clf_,
                                         verifier=TQ.loc[("SafeMinCache", e), "verifier_calls"] * ce_)
pd.DataFrame([dict(method=k, ms=sum(v.values())) for k, v in rows.items()]).round(3).to_csv(RESULTS / "cost_model.csv", index=False)
comp = [("hashing", "exact hash + MinHash + LSH", "#6BAF92"), ("scan", "character-set scan", "#E08E2B"),
        ("encode", "sentence encoder", "#1F4E9C"), ("index", "vector index", "#8FB3E0"),
        ("scorer", "fusion scorer", "#7A8BA6"), ("verifier", "cross-encoder (expected)", "#8E6CC9")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.95, width_ratios=[0.85, 1.25]))
fig.subplots_adjust(bottom=0.30)
ax = axs[0]
spec = [("charset_scan_v1", "char-set scan", "#E08E2B", "s"), ("faiss_flat", "exact search", "#7A8BA6", "^"),
        ("faiss_hnsw", "HNSW index", "#1F4E9C", "o"), ("lsh_lookup", "LSH probe", "#0F8B8D", "D")]
for op, lab, c, m_ in spec:
    s = LT[LT.op == op]
    ax.plot(s.N, s.p50, color=c, marker=m_, ms=4, lw=1.3, mec="white", mew=0.5)
    off = 1.25 if lab == "exact search" else (0.8 if lab == "char-set scan" else 1.0)
    ax.text(s.N.values[-1] * 1.35, s.p50.values[-1] * off, lab, va="center", fontsize=7, color=c)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(700, 1.2e6)
ax.set_xticks(sorted(LT.N.unique())); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v / 1000)}k"))
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
ax.set_xlabel("cached prompts N"); ax.set_ylabel("median lookup time (ms)"); ax.set_title("Cost vs cache size")
letter(ax, "a", -0.3)
ax = axs[1]
names = list(rows)[::-1]
for y, nm in enumerate(names):
    left = 0
    for k_, lab, c in comp:
        v = rows[nm].get(k_, 0)
        if v > 0:
            ax.barh(y, v, left=left, color=c, height=0.62, edgecolor="white", lw=0.5); left += v
    ax.text(left + 0.8, y, f"{left:.1f}", va="center", fontsize=7, color="#333333")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_xlim(0, 56)
ax.set_xlabel(f"expected time per request (ms), N = {int(Nref / 1000)}k")
ax.legend([Patch(color=c) for _, _, c in comp], [l for _, l, _ in comp], loc="upper left",
          bbox_to_anchor=(-0.05, -0.25), fontsize=7, ncol=2, handlelength=1.0, columnspacing=1.2)
ax.set_title("Where the time goes"); letter(ax, "b", -0.62)
fig.savefig(FIGURES / "fig_latency.pdf"); plt.close(fig)
print("figures written to", FIGURES)

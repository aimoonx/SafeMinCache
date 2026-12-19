"""Shared settings for the experiment scripts.

Set SAFEMINCACHE_QUICK=1 for a fast smoke test on small subsets (numbers
will not match the paper).
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ART = pathlib.Path(os.environ.get("SAFEMINCACHE_ARTIFACTS", ROOT / "artifacts"))
RESULTS = pathlib.Path(os.environ.get("SAFEMINCACHE_RESULTS", ROOT / "results"))
FIGURES = pathlib.Path(os.environ.get("SAFEMINCACHE_FIGURES", ROOT / "figures"))
DATA = ROOT / "data"
for p in (ART, RESULTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

QUICK = os.environ.get("SAFEMINCACHE_QUICK", "0") == "1"

# --- models (as in the paper) ---
ENCODER_EN = "sentence-transformers/paraphrase-albert-small-v2"
ENCODER_FA = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CROSS_ENCODER = "cross-encoder/stsb-distilroberta-base"

# --- experiment sizes and seeds (as in the paper) ---
QQP_SPLIT_SEED = 2026
QQP_TRAIN, QQP_POOL = (600, 1500) if QUICK else (12_000, 20_000)
QQP_DEV_SEED, QQP_DEV = 11, (300 if QUICK else 4_000)
FA_DEV_SEED, FA_DEV = 21, (300 if QUICK else 1_200)
TRIALS = 20 if QUICK else 1_000
VALIDITY_TRIALS = 20 if QUICK else 2_000
P_LO = 0.2
EPS_QQP = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
EPS_FA = [0.01, 0.02, 0.05]

# SafeMinCache

**Risk-controlled hierarchical caching for LLM chatbots with lexical, semantic and slot-level evidence**

This repository contains the code, data and results of the paper

> M. Vafaei Jahan, *SafeMinCache: Risk-controlled hierarchical caching for LLM chatbots with lexical, semantic and slot-level evidence*, submitted to *Future Generation Computer Systems*.

SafeMinCache extends [MinCache](https://doi.org/10.1016/j.future.2025.107822). A request passes through a cascade of increasingly expensive tests:

| Stage | Test | Exit rule |
|---|---|---|
| 0 | normalised exact match (FarmHash / dictionary) | always correct, no risk budget |
| 1 | MinHash–LSH resemblance over word and character shingles | Ĵ > λ̂₁ |
| 2 | gradient-boosted fusion of lexical and semantic evidence | p > λ̂₂ |
| 3 | cross-encoder, only for grey-zone requests | v > λ̂₃ |

A **slot guard** removes candidates whose numbers, negation or medical entities disagree with the request. The thresholds λ̂ₖ are set by **conformal risk control** on disjoint calibration folds, so that the expected false-hit rate of the whole cascade is at most the operator's level ε = ε₁ + ε₂ + ε₃ (Theorem 1 of the paper).

## Repository layout

```
safemincache/            the method
  text.py                normalisation and shingling (English, Persian)
  minhash.py             MinHash signatures and banded LSH index
  guard.py               typed slot extraction and the slot guard
  candidates.py          candidate generation, pair features, stage tables, baselines
  crc.py                 conformal risk control, cascade, budget split (Algorithms 3-4)
  cache.py               an online SafeMinCache (Algorithms 1-2)
  persian_medical.py     generator of the Persian medical stress test
experiments/             one script per step of the paper's evaluation
data/persian_medical/    the Persian stress test (cache.csv, queries.csv)
results/paper/           the result files reported in the paper
```

## Installation

Python 3.10 or later. A GPU is not needed.

```bash
git clone https://github.com/<your-account>/SafeMinCache.git
cd SafeMinCache
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The QQP data and the pre-trained models are downloaded from the Hugging Face Hub on first use.

## Reproducing the paper

```bash
cd experiments
python 01_prepare_qqp.py       # ~35 min on 2 CPU cores: QQP splits, signatures, embeddings, scorer, stage tables
python 02_prepare_persian.py   # ~5 min: Persian stress test (needs the scorer from step 1)
python 03_run_trials.py        # ~2 min: 1,000 calibration/test trials per method, 2,000 validity trials
python 04_latency.py           # ~10 min: lookup cost vs cache size (machine-dependent)
python 05_figures.py           # Figs. 1, 3, 4 and 5 as PDF
```

or simply `bash run_all.sh`. Outputs go to `artifacts/`, `results/` and `figures/`. A fast smoke test on small subsets (numbers will differ from the paper):

```bash
SAFEMINCACHE_QUICK=1 bash run_all.sh
```

| Paper item | Produced by | File |
|---|---|---|
| Table 3, Table 5, Figs. 3-4 | `03_run_trials.py` | `results/results_summary.csv`, `results/trials_*.csv` |
| Table 4 (validity) | `03_run_trials.py` | `results/crc_validity_qqp_2000trials.csv` |
| Budget splits | `03_run_trials.py` | `results/budget_split.csv` |
| Fig. 5 | `04_latency.py`, `05_figures.py` | `results/latency_*.csv`, `results/cost_model.csv` |
| Fig. 1 | `05_figures.py` | `figures/fig_score_overlap.pdf` |

All seeds are fixed. Accuracy results are deterministic up to floating-point differences between CPU libraries; latency results depend on the machine.

## Using SafeMinCache in an application

```python
import numpy as np, pickle
from sentence_transformers import SentenceTransformer, CrossEncoder
from safemincache import SafeMinCache

scorer = pickle.load(open("artifacts/qqp_scorer.pkl", "rb"))      # or train your own on labelled pairs
cache = SafeMinCache(
    encoder=SentenceTransformer("sentence-transformers/paraphrase-albert-small-v2"),
    scorer=scorer,
    cross_encoder=CrossEncoder("cross-encoder/stsb-distilroberta-base"),
    thresholds=(np.inf, 0.9, 0.8),   # replace with thresholds calibrated on YOUR labelled traffic
    p_lo=0.2)

cache.insert("How do I learn Python?", "Start with the official tutorial ...")
response, stage = cache.lookup("What is the best way to learn Python?")
```

**Thresholds must be calibrated on labelled data from the target traffic** (a few thousand request–entry pairs per stage) with `safemincache.crc.calibrate`; the guarantee holds only for the distribution on which they were calibrated, and only while the cache and the traffic do not drift (Section 8 of the paper).

## Data

* **QQP** (Quora Question Pairs) is used through the GLUE benchmark on the Hugging Face Hub (`nyu-mll/glue`, config `qqp`). It is not redistributed here.
* **Persian medical stress test** (`data/persian_medical/`): synthetic, template-generated questions (905 meanings, 362 cached prompts, 6,000 requests). It is a controlled test of the mechanism, **not** real patient data, and must not be used to make clinical claims. `safemincache/persian_medical.py` regenerates it exactly.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`) and MinCache:

```bibtex
@article{haqiq2025mincache,
  title   = {MinCache: A hybrid cache system for efficient chatbots with hierarchical embedding matching and LLM},
  author  = {Haqiq, Keihan and Vafaei Jahan, Majid and Anbaee Farimani, Saeede and Fattahi Masoom, Seyed Mahmood},
  journal = {Future Generation Computer Systems},
  volume  = {170}, pages = {107822}, year = {2025},
  doi     = {10.1016/j.future.2025.107822}
}
```

## Licence

Code: MIT (see `LICENSE`). Persian stress-test data and result files: CC BY 4.0.

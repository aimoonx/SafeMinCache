#!/usr/bin/env bash
# Reproduce every table and figure of the paper. Set SAFEMINCACHE_QUICK=1 for a smoke test.
set -euo pipefail
cd "$(dirname "$0")/experiments"
python 01_prepare_qqp.py
python 02_prepare_persian.py
python 03_run_trials.py
python 04_latency.py
python 05_figures.py

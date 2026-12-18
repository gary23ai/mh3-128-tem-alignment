#!/usr/bin/env bash
set -euo pipefail
DATA="$(cd "${1:?Pass the extracted data directory}" && pwd)"
cd "$(dirname "$0")"
if [ -e results ]; then echo "Use a fresh copy to avoid mixing outputs." >&2; exit 2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p results/figures
export KIKUCHI_DATA="$DATA"
python -B src/merged.py results
python -B src/robust.py results
python -B src/extra.py results
python -B src/extra.py results more
python -B src/mirror_test.py results | tee results/mirror_report.txt
python -B src/evaluate.py results | tee results/report_v3.txt
python -B src/twin_loop.py results | tee results/twin_report.txt
python -B src/figure2.py results
python -B src/catalog.py
python -B check.py results

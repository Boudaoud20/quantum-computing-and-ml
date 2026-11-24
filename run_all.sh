#!/usr/bin/env bash
# Reproduce every number, figure and table in the paper (about 25 min on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")/src"
python -m pytest -q ../tests
python qta.py   --n-iter 300000 --n-seeds 30
python qsvm.py  --n-repeats 20
python qcnn.py  --n-repeats 15 --epochs 150           # add: --dataset breastmnist  (needs data/breastmnist.npz)
python vqe.py
python qaoa.py  --n-instances 30 --restarts 6
python make_tables.py
cd ../paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

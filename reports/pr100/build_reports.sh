#!/usr/bin/env bash
# Build the two PR #100 notes in this validation directory.
# Requires a checkout containing the cited head, NumPy, Numba, Matplotlib and latexmk.
set -euo pipefail
repo=$(realpath "${1:?Supply the tcpyPI Git checkout}")
cd -- "$(dirname -- "$0")"
kernel_python="${KERNEL_PYTHON:-python}"
plot_python="${PLOT_PYTHON:-$kernel_python}"
"$kernel_python" extract_listings.py "$repo" pr100_listings.tex
"$kernel_python" case_450211.py "$repo" .
"$plot_python" plot_450211.py .
"$kernel_python" verify_math_examples.py "$repo" inputs/profiles.npz
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build \
    code_and_equations.tex outflow_mathematics.tex
cp build/code_and_equations.pdf build/outflow_mathematics.pdf .

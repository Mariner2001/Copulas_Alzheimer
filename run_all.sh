#!/usr/bin/env bash
# Complete analysis. Run from the root of the repository.
# data/ must contain the ADNI files (see data/README.md).
set -e
mkdir -p output figures
run() { echo "== $*"; "$@"; }
run Rscript src/00_extract_adnimerge2.R
run python3 src/01_merge.py
run python3 src/12_table1.py
run python3 src/10_missingness.py
run python3 src/22_sample_facts.py
run python3 src/02_bootstrap.py 2            # about 26 min on two cores; resumable
run python3 src/03_aggregate.py
run python3 src/20_truncation.py
run python3 src/04_tail_evidence.py
run python3 src/05_stratified.py
run python3 src/14_fixed_pair_bootstrap.py 1000 2
run python3 src/11_mixture_benchmark.py 4000 500 2
run python3 src/06_corner_curves.py 2000
run python3 src/13_available_cases.py 5000
run python3 src/16_staging_sensitivity.py 5000 1000
run python3 src/17_covariates.py 2000
run python3 src/18_validation.py 5000 4000
run python3 src/21_adjustment_detail.py 2000
run python3 src/19_simplifying_assumption.py  # calls Rscript
run python3 src/07_jitter_only.py 2
run python3 src/15_power.py 400 2             # about 50 min on two cores
run Rscript gcgm_benchmark.R
run python3 src/08_figures.py
echo "Done. Results in output/, figures in figures/"

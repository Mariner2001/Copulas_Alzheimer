# A tail-aware vine-copula model for biomarker dependence in Alzheimer's disease

Code and aggregated results for the article of the same name.

Biomarker networks in Alzheimer's disease are usually estimated with Gaussian copulas, which cannot
represent asymptotic tail dependence. This project fits a truncated regular vine copula to 14
baseline variables of 630 ADNI-GO/ADNI-2 participants, reports the lower-tail coefficient of each
edge (co-severity, κ), and asks whether lower-tail asymmetry found in the pooled cohort reflects
coupling within clinical stages or the pooling of stages.

**Main result.** Memory–FDG is the only strong pair that selects a lower-tail copula in the pooled
sample (κ = 0.47). A mixture of clinical arms with symmetric, tail-independent copulas reproduces
it, and it disappears when ranks are computed within arms.

---

## Data are not included

The ADNI Data Use Agreement does not allow redistribution. **There are no ADNI data in this
repository, and none should ever be committed to it.** `.gitignore` is set up to prevent this.
Request access at <https://ida.loni.usc.edu> and put the files in `data/` as described in
[`data/README.md`](data/README.md). The folder [`results_published/`](results_published/) holds the
aggregated results behind every table and figure, so the numbers can be checked without ADNI access.

---

## Installation

```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml
```

R is used in three steps: `00` (reads the ADNIMERGE2 package), `19` (test of the simplifying
assumption: packages `VineCopula` 2.6.1 and `pacotest` 0.4.3, R 4.5.3) and `gcgm_benchmark.R`
(package `BDgraph` 2.74, R 4.3.3).

---

## Reproducing the analysis

Run from the root of the repository, in this order, or run `bash run_all.sh`. The arguments are the
ones used for the article and are also the defaults. Times are approximate, for two CPU cores.

| Command | Writes to `output/` | In the article | Time |
|---|---|---|---|
| `Rscript src/00_extract_adnimerge2.R` | (writes `data/adsl.csv`, `arm.csv`, `uwnp.csv`, `csf_elecsys.csv`) | | 5 s |
| `python src/01_merge.py` | `flow.csv`, `vine_edges.csv` (and `data/adni_eligible.csv`, `data/adni_merged.csv`) | Fig. 1, Fig. S1 | 30 s |
| `python src/12_table1.py` | `table1.csv` | Table 1 | 1 s |
| `python src/10_missingness.py` | `missingness_by_modality.csv`, `included_excluded.csv` | Tables S1, S2 | 2 s |
| `python src/22_sample_facts.py` | `extras.json` | Sections 2.6, 3.3, 4 | 2 s |
| `python src/02_bootstrap.py 2` | `boot_all_edges.pkl` | Section 3.1 | 26 min |
| `python src/03_aggregate.py` | `bootstrap_edges.csv`, `bootstrap_summary.csv`, `vine_edges_full.csv` | Table 2, Table S5 | 10 s |
| `python src/20_truncation.py` | `truncation.csv`, `vine_all_edges.csv` | Tables S4, S6 | 30 s |
| `python src/04_tail_evidence.py` | `tail_evidence.csv`, `family_bic.csv` | Section 3.3, Fig. 2a, Table S3 | 10 s |
| `python src/05_stratified.py` | `stratified.csv`, `arm_as_node.csv` | Section 3.4 (c), Table S9 | 20 s |
| `python src/14_fixed_pair_bootstrap.py 1000 2` | `fixed_pair_bootstrap.csv` | Table 3, Figs. 2b and 5a, Table S8 | 26 min |
| `python src/11_mixture_benchmark.py 4000 500 2` | `mixture_benchmark.csv` | Table 4, Fig. 5b, Table S17 | 11 min |
| `python src/06_corner_curves.py 2000` | `corner_curves.csv`, `first_tree_ratios.csv` | Fig. 4 | 2 min |
| `python src/13_available_cases.py 5000` | `available_cases.csv` | Table S10 | 3 min |
| `python src/16_staging_sensitivity.py 5000 1000` | `staging_sensitivity.csv`, `reverse_benchmark.csv` | Section 3.4 (e)–(g), Table S11, Fig. S3 | 4 min |
| `python src/17_covariates.py 2000` | `covariates_adjusted.csv`, `covariates_strata.csv`, `covariates_vine.csv` | Section 3.5, Table S12 | 7 min |
| `python src/18_validation.py 5000 4000` | `validation.csv` | Section 3.6, Fig. 5b, Table S15 | 2 min |
| `python src/21_adjustment_detail.py 2000` | `adjustment_detail.csv`, `apoe_contrast.csv` | Sections 3.5 and 3.6, Table S12 | 6 min |
| `python src/19_simplifying_assumption.py` | `simplifying_assumption.csv` | Section 3.5, Table S13 | 3 min |
| `python src/07_jitter_only.py 2` | `jitter_agg.csv` | Section 3.7, Table S16 | 3 min |
| `python src/15_power.py 400 2` | `power_corner.csv`, `power_mdr.csv`, `power_family.csv` | Section 3.5, Table S14, Fig. S2 | 50 min |
| `Rscript gcgm_benchmark.R` | `gcgm_results.csv`, `gcgm_summary.txt` | Section 3.1, Table S7 | 4 min |
| `python src/08_figures.py` | (writes `figures/*.png`, `figures/*.pdf`) | all figures | 1 min |

`02_bootstrap.py` works in chunks with fixed seeds and can be stopped and started again. All seeds
are fixed, so the results are the same for the same ADNI release and package versions. ADNI updates
its tables from time to time, and other releases can change the numbers slightly.

`19_simplifying_assumption.py` calls R. If `Rscript` is not on the path, set the environment
variable `RSCRIPT` to its location.

---

## Shared code

- `src/vinelib.py`: variables and their orientation (smaller = more pathology; amyloid, age and
  *APOE* ε4 are reflected), jittering of discrete variables, fitting of the vine, and tail
  coefficients of each family and rotation in closed form. Two settings matter: `TRUNC = 2` (trees
  kept, a choice for parsimony) and `PRESELECT = False` (all families are compared; the default rule
  of the library discards some families before the comparison).
- `src/focal.py`: tools for the analyses of single pairs (ranks within groups, corner counts and
  ratio, family comparison by BIC, Vuong's test, bootstrap).
- `src/fastvine.py`: a faster implementation of the same selection algorithm, used in the
  bootstrap. `python tests/check_fastvine.py 40` compares it with pyvinecopulib on the full sample
  and on 40 resamples; there should be no differences.
- `tests/check_families.py`: repeats the choice of family for five pairs with the R package
  `VineCopula`; it should give the same families and BIC values.

---

## Expected results

`01_merge.py` should report 1,699 records, 1,272 people assigned to an arm at screening, 814 enrolled
and 630 complete cases (CN 156, EMCI 249, LMCI 128, AD 97).

| | Memory–FDG | Memory–amyloid | PCC–precuneus |
|---|---|---|---|
| Best family, pooled sample | Clayton | Frank | Gaussian |
| κ, fixed-pair bootstrap [90 % interval] | 0.47 [0.41, 0.53] | 0.00 [0.00, 0.43] | 0.00 [0.00, 0.38] |
| BIC advantage over the best symmetric family | 53.5 | – | – |
| Corner ratio R(0.20), pooled | 2.00 | 1.88 | 1.24 |
| Corner ratio, ranks within arms | 1.00 | 1.38 | 1.10 |
| Mixture benchmark, Gaussian arms (median) | 1.94 | 1.46 | 1.20 |

Of the 33 pairs that the Gaussian copula graphical model retains, 20 are shared with the vine; 3
pairs appear only in the vine.

---

## Changes since the first submission

- The default pre-selection of families is switched off. With it, the Frank copula was discarded for
  memory–amyloid before the comparison. The family reported for that pair changes from Clayton to
  Frank.
- The number of eligible participants is 814 (enrolled) and not 1,272 (assigned at screening).
- The vine keeps two trees.
- Ranks are recomputed in every bootstrap resample of the corner ratio.
- New scripts: `06_corner_curves.py`, `10_missingness.py`, `12_table1.py` to `22_sample_facts.py`,
  `focal.py`, `fastvine.py`. Removed: `06_stratified_evidence.py`, `09_corner_ratios.py`,
  `10_inclusion_comparison.py` (their results are now produced by `04`, `05`, `06` and `10`).

## Citation

Please cite the article (details to be added after publication) and acknowledge ADNI as its Data Use
Agreement requires.

## Licence

MIT for the code (see `LICENSE`). The licence does not cover ADNI data.

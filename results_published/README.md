# Aggregated results

Output of the scripts in `src/` that can be published: every file holds aggregated statistics, with
no data of individual participants. They are the source of every number in the tables and figures of
the article and its supplement.

| File | Contents | In the article |
|---|---|---|
| `flow.csv` | Participants at each step of the selection | Fig. S1 |
| `extras.json` | Duplicate scans, availability of CSF p-tau, corner counts by arm, recruitment dates, race and ethnicity | Sections 2.6, 3.3, 4 |
| `table1.csv` | Descriptive statistics and tests by arm | Table 1 |
| `missingness_by_modality.csv` | Availability of each measure by arm | Table S1 |
| `included_excluded.csv` | Included and excluded participants compared | Table S2 |
| `vine_edges.csv`, `vine_edges_full.csv` | Active edges of the fitted vine | Fig. 1, Table 2, Table S5 |
| `vine_all_edges.csv`, `truncation.csv` | Vine without truncation; information criteria by level | Tables S4, S6 |
| `bootstrap_edges.csv`, `bootstrap_summary.csv` | Bootstrap of the whole vine (1,000 resamples), all 91 pairs | Section 3.1, Table 2 |
| `gcgm_results.csv` | Gaussian copula graphical model: inclusion probability and partial correlation of the 91 pairs | Section 3.1, Table S7 |
| `family_bic.csv` | BIC of every family for five pairs, with and without the default pre-selection | Fig. 2a, Table S3 |
| `tail_evidence.csv` | BIC differences, Vuong's test, corner counts and ratios | Section 3.3 |
| `fixed_pair_bootstrap.csv` | Fixed-pair bootstrap, pooled, within arms and in each arm | Table 3, Figs. 2b and 5a, Table S8 |
| `corner_curves.csv`, `first_tree_ratios.csv` | Corner ratio against the threshold; ratio of every first-tree pair | Fig. 4 |
| `mixture_benchmark.csv` | Stage-mixture benchmark | Table 4, Fig. 5b, Table S17 |
| `stratified.csv`, `arm_as_node.csv` | Split refits; vine with the arm as a node | Section 3.4 (c), Table S9 |
| `reverse_benchmark.csv`, `staging_sensitivity.csv` | Reverse benchmark; other definitions of stage; RAVLT | Section 3.4 (e)–(g), Table S11, Fig. S3 |
| `available_cases.csv` | Available cases and weighted complete cases | Section 3.5, Table S10 |
| `covariates_adjusted.csv`, `covariates_strata.csv`, `covariates_vine.csv`, `adjustment_detail.csv`, `apoe_contrast.csv` | Influence of age, sex, education and *APOE* ε4 | Sections 3.5 and 3.6, Table S12 |
| `simplifying_assumption.csv` | Test of the simplifying assumption | Section 3.5, Table S13 |
| `power_corner.csv`, `power_mdr.csv`, `power_family.csv` | Power simulations | Section 3.5, Table S14, Fig. S2 |
| `validation.csv` | Replication in ADNI-1 and ADNI-3 | Section 3.6, Fig. 5b, Table S15 |
| `jitter_agg.csv` | Pairs with a discrete variable: jittering against resampling | Section 3.7, Table S16 |

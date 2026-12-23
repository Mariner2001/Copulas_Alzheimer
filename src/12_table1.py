"""Table 1: descriptives by enrolment arm with between-arm tests.
Kruskal-Wallis for continuous variables, Pearson chi-square for sex and APOE e4 carriage, unadjusted.
'CN_to_AD' is (mean AD - mean CN) / SD of the whole analytic sample (n = 630); no test is attached to it.
Writes output/table1.csv."""
import numpy as np, pandas as pd
from scipy import stats
ARMS = ['CN', 'EMCI', 'LMCI', 'AD']
d = pd.read_csv('data/adni_merged.csv'); rows = []
for c, lab in [('SEX_bin', 'Female (%)'), ('AGE', 'Age (y)'), ('EDUC', 'Education (y)'), ('APOE4_bin', 'APOE e4 carriers (%)'),
               ('ADNI_MEM', 'ADNI-MEM'), ('ADNI_EF', 'ADNI-EF'), ('AMY', 'Amyloid SUVR'), ('FDG', 'FDG meta-ROI'),
               ('Hippocampus', 'Hippocampal vol.'), ('Caudate', 'Caudate vol.'), ('Putamen', 'Putamen vol.'), ('Thalamus', 'Thalamic vol.'),
               ('PCC', 'Posterior cingulate vol.'), ('Precuneus', 'Precuneus vol.')]:
    g = [d.loc[d.DX4 == a, c] for a in ARMS]; r = dict(variable=lab)
    for a, x in zip(ARMS, g): r[a] = 100 * x.mean() if c.endswith('_bin') else x.mean(); r[a + '_sd'] = np.nan if c.endswith('_bin') else x.std()
    if c.endswith('_bin'):
        t = pd.crosstab(d.DX4, d[c]).values; s, p, df, _ = stats.chi2_contingency(t); r.update(test='chi-square', statistic=s, df=df, p=p, CN_to_AD=np.nan,
                                                                                            effect=np.sqrt(s / len(d) / min(t.shape[0] - 1, t.shape[1] - 1)))   # Cramer's V
    else:
        s, p = stats.kruskal(*g); r.update(test='Kruskal-Wallis', statistic=s, df=3, p=p, CN_to_AD=(g[3].mean() - g[0].mean()) / d[c].std(),
                                           effect=(s - 3) / (len(d) - 4))                                                                              # eta-squared (H)
        sp = np.sqrt((g[0].var() * (len(g[0]) - 1) + g[3].var() * (len(g[3]) - 1)) / (len(g[0]) + len(g[3]) - 2)); r['cohen_d_CN_AD'] = (g[3].mean() - g[0].mean()) / sp
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv('output/table1.csv', index=False); print(d.DX4.value_counts().reindex(ARMS).to_dict()); print(T.round(4).to_string(index=False))

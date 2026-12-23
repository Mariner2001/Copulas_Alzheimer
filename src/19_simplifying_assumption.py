"""Is the simplifying assumption tenable for the higher-tree edges of the fitted vine?

1. CCC test (Kurz & Spanhel 2022) for all 12 edges of T2 and all 11 edges of T3, run in R by
   19_simplifying_assumption.R; Holm and Benjamini-Hochberg adjusted p-values are added here.
2. Descriptive check for T2: Kendall tau between the two conditional pseudo-observations within
   terciles of the conditioning variable, with 90% bootstrap intervals.  This also covers the edges
   set to independence, where dependence in part of the conditioning range would stay hidden.
Writes output/simplifying_assumption.csv.   Needs Rscript (or set the environment variable RSCRIPT)."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, vinelib as V, focal as FO, pyvinecopulib as pv
from scipy.stats import kendalltau, rankdata
from statsmodels.stats.multitest import multipletests
d = pd.read_csv('data/adni_merged.csv'); U = V.pseudo(V.orient(d), np.random.default_rng(20240607)); cop = V.fit(U); k = int(cop.structure.trunc_lvl); p = U.shape[1]
full = pv.Vinecop.from_data(U, controls=V.ctrl(trunc=max(3, k))); M = np.array(full.structure.matrix)
assert (np.array(full.structure.matrix)[:k + 1] == np.array(cop.structure.matrix)[:k + 1]).all() or k < 3
FM = np.array(pv.Vinecop.from_data(U, controls=V.ctrl(trunc=p - 1)).structure.matrix)       # complete structure, needed by the R package
pd.DataFrame(U, columns=V.LAB).to_csv('data/sa_pseudo_obs.csv', index=False); np.savetxt('data/sa_matrix.csv', FM[::-1], fmt='%d', delimiter=','); open('data/sa_trunc.txt', 'w').write(str(k))
r = subprocess.run([os.environ.get('RSCRIPT', 'Rscript'), os.path.join(HERE, '19_simplifying_assumption.R')], capture_output=True, text=True); print(r.stdout, r.stderr[-1500:] if r.returncode else ''); r.check_returncode()
T = pd.read_csv('output/simplifying_ccc.csv'); T['p_holm'] = multipletests(T.CCC_p, method='holm')[1]; T['p_BH'] = multipletests(T.CCC_p, method='fdr_bh')[1]
E = V.named_edges(cop); key = {r.pair: r for r in E.itertuples()}
pr = [frozenset((r.a, r.b)) for r in T.itertuples()]; T['active_in_vine'] = [q in key for q in pr]
T['family_vine'] = [key[q].fam + (str(key[q].rot) if key[q].rot else '') if q in key else 'independence' for q in pr]; T['tau_vine'] = [key[q].tau if q in key else 0.0 for q in pr]

ix = {l: i for i, l in enumerate(V.LAB)}; ALL = V.FAMS
def cond(a, c):                                                   # P(U_a <= u | U_c) from the first-tree pair copula
    u = U[:, [ix[a], ix[c]]]; b = pv.Bicop.from_data(u, controls=pv.FitControlsBicop(family_set=ALL, selection_criterion='mbic', psi0=0.9, preselect_families=V.PRESELECT)); return b.hfunc2(u)
rng = np.random.default_rng([2026, 19])
for i, r in T[T.tree == 2].iterrows():
    x, y, c = cond(r.a, r.D), cond(r.b, r.D), U[:, ix[r.D]]; tt = np.minimum((3 * rankdata(c, method='ordinal') - 1) // len(c), 2).astype(int)
    for s, l in enumerate(('low', 'mid', 'high')):
        m = np.flatnonzero(tt == s); T.loc[i, f'tau_{l}'] = kendalltau(x[m], y[m]).statistic
        bs = [kendalltau(x[j], y[j]).statistic for j in (rng.choice(m, len(m)) for _ in range(2000))]; T.loc[i, f'tau_{l}_lo'], T.loc[i, f'tau_{l}_hi'] = np.percentile(bs, [5, 95])
T.to_csv('output/simplifying_assumption.csv', index=False)
for f in ('data/sa_pseudo_obs.csv',): os.remove(f)
print(T.drop(columns=['CCC_statistic']).round(3).to_string(index=False))

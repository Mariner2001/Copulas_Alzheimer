"""Other ways of separating the stages (complete cases): arm as a node of the vine, and refits in
the less and the more advanced half of the sample.  Within-arm ranks are in 04_tail_evidence.py and
14_fixed_pair_bootstrap.py; single-arm estimates are in 14_fixed_pair_bootstrap.py.
Writes output/stratified.csv and output/arm_as_node.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, vinelib as V, pyvinecopulib as pv
from scipy.stats import rankdata
d = FO.load(); g = d.DX4.values; rows = []
for lab, arms in [('CN+EMCI', ['CN', 'EMCI']), ('LMCI+AD', ['LMCI', 'AD'])]:
    m = np.isin(g, arms)
    for a, b in FO.FOCAL:
        X = np.column_stack([FO.values(d, a), FO.values(d, b)])[m]; r = FO.describe(X); bs = FO.corner_boot(X, 5000, [2026, 5, len(X)]); r['R20_lo'], r['R20_hi'] = FO.pct(bs[:, 3]); rows.append(dict(stratum=lab, pair=f'{a}-{b}', **r))
S = pd.DataFrame(rows); S.to_csv('output/stratified.csv', index=False); print(S[['stratum', 'pair', 'n', 'tau', 'fam', 'lamL', 'lamU', 'dBIC', 'vuong_z', 'vuong_p', 'L20', 'U20', 'R20', 'R20_lo', 'R20_hi']].round(3).to_string(index=False))

rng = np.random.default_rng(20240607); X = V.orient(d); X['ARM'] = -pd.Series(g).map({'CN': 0, 'EMCI': 1, 'LMCI': 2, 'AD': 3}).astype(float).values; names = V.VARS + ['ARM']; lab = V.LAB + ['Arm']; n = len(X); U = np.empty((n, len(names)))
for j, c in enumerate(names):
    v = X[c].values.astype(float).copy()
    if c in V.DISCRETE or c == 'ARM': v = v + rng.uniform(0, 1, n)
    U[:, j] = rankdata(v) / (n + 1)
cop = V.fit(U); M = np.array(cop.structure.matrix); p = len(names); out = []
for t, tree in enumerate(cop.pair_copulas):
    for e, bc in enumerate(tree):
        if bc.family == pv.BicopFamily.indep: continue
        lo, hi = V._tail(bc); out.append(dict(tree=t + 1, a=lab[M[p-1-e, e]-1], b=lab[M[t, e]-1], D='; '.join(sorted(lab[M[k, e]-1] for k in range(t))), fam=FO.name(bc), tau=bc.tau, lamL=lo, lamU=hi))
N = pd.DataFrame(out); N.to_csv('output/arm_as_node.csv', index=False); print('\ntruncation level', cop.trunc_lvl, 'active', len(N)); print(N.round(3).to_string(index=False))

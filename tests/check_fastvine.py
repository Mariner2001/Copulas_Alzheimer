"""fastvine.fit_vine against pyvinecopulib: full sample (all trees) and bootstrap resamples (T1-T2).
Run from the repository root:  python tests/check_fastvine.py [resamples]"""
import sys, time; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, vinelib as V, fastvine as FV
B = int(sys.argv[1]) if len(sys.argv) > 1 else 40; X = V.orient(pd.read_csv('data/adni_merged.csv')); n = len(X)
def cmp(U, k):
    P = {(r.pair, tuple(sorted(r.D)), r.tree): (r.fam, r.rot % 180, r.tau) for r in V.named_edges(V.fit(U, trunc=k)).itertuples()}
    Q = {(frozenset(e[:2]), e[2], e[3]): (e[4], e[5] % 180, e[6]) for e in FV.fit_vine(U, trunc=k)}
    d = [(tuple(sorted(z[0])), z[1], P.get(z), Q.get(z)) for z in set(P) | set(Q) if P.get(z, (0,))[:2] != Q.get(z, (1,))[:2]]
    return d, max([abs(P[z][2] - Q[z][2]) for z in P if z in Q])
d, w = cmp(V.pseudo(X, np.random.default_rng(20240607)), X.shape[1] - 1); print('full sample, all 13 trees: differences', d, 'largest |tau| difference %.1e' % w)
rng = np.random.default_rng(90210); bad = 0; mx = 0
for b in range(B):
    d, w = cmp(V.pseudo(X.iloc[rng.integers(0, n, n)].reset_index(drop=True), rng), V.TRUNC); mx = max(mx, w)
    if d: bad += 1; print('resample', b, d)
print(f'{B} resamples, two trees: {bad} with any difference, largest |tau| difference {mx:.1e}')

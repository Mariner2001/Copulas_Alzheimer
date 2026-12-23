"""Corner ratio R(u) as a function of the threshold u, for the figure of the main text.

For each focal pair (complete cases): the observed ratio in the pooled sample and with ranks computed
within arm, each with 90% intervals from a case bootstrap (ranks recomputed in every resample), and
the ratio produced by a mixture of tail-independent arms (Gaussian or Frank copula within arm, with
arm-specific margins and Kendall tau re-estimated from a resample of each arm in every replicate).
The ratio of the most asymmetric first-tree pairs is also listed, to show how the focal pairs compare
with the others.   Writes output/corner_curves.csv and output/first_tree_ratios.csv.
Usage: python src/06_corner_curves.py [B]"""
import importlib.util, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, vinelib as V
from scipy.stats import kendalltau
sp = importlib.util.spec_from_file_location('mix', os.path.join(os.path.dirname(os.path.abspath(__file__)), '11_mixture_benchmark.py')); mix = importlib.util.module_from_spec(sp); sp.loader.exec_module(mix)
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
US = np.round(np.arange(0.05, 0.3001, 0.01), 2); d = FO.load(); g = d.DX4.values; rows = []

def curve(U): return np.array([FO.ratio(*FO.corners(U, q), 0.5) for q in US])
def add(pair, what, point, D):
    lo, md, hi = np.percentile(D, [5, 50, 95], axis=0)
    for k, u in enumerate(US): rows.append(dict(pair=pair, curve=what, u=u, value=np.nan if point is None else point[k], median=md[k], lo=lo[k], hi=hi[k]))

for i, (a, b) in enumerate(FO.FOCAL):
    X = np.column_stack([FO.values(d, a), FO.values(d, b)]); G = [X[g == s] for s in FO.ARMS]; n = len(X)
    for j, (tag, gg) in enumerate([('pooled', None), ('within-arm ranks', g)]):
        rng = np.random.default_rng([2026, 6, i, j]); D = np.empty((B, len(US)))
        for r in range(B): k = FO.resample(n, rng, gg); D[r] = curve(FO.pobs(X[k], None if gg is None else gg[k]))
        p = np.array([FO.ratio(*FO.corners(FO.pobs(X, gg), q)) for q in US]); add(f'{a}-{b}', tag, p, D)
    for j, cop in enumerate(('gaussian', 'frank')):
        rng = np.random.default_rng([2026, 6, i, 10 + j]); D = np.empty((B, len(US)))
        for r in range(B):
            out = []
            for x in G:
                m = len(x); y = x[rng.integers(0, m, m)]; t = kendalltau(y[:, 0], y[:, 1]).statistic; u, v = mix.draw(cop, t, m, rng)
                out.append(np.column_stack([np.sort(y[:, 0])[np.minimum((u * m).astype(int), m - 1)], np.sort(y[:, 1])[np.minimum((v * m).astype(int), m - 1)]]))
            D[r] = curve(FO.pobs(np.vstack(out)))
        add(f'{a}-{b}', f'mixture, {cop}', None, D)
    print(a, b, 'done', flush=True)
pd.DataFrame(rows).to_csv('output/corner_curves.csv', index=False)

# every first-tree pair of continuous variables (negative associations are left out: no common pathological corner)
E = pd.read_csv('output/vine_edges.csv'); E = E[E.tree == 1]; disc = {l for l, v in zip(V.LAB, V.VARS) if v in V.DISCRETE}; rows = []
for r in E.itertuples():
    if r.a in disc or r.b in disc: continue
    X = np.column_stack([FO.values(d, r.a), FO.values(d, r.b)]); u = FO.pobs(X); bs = FO.corner_boot(X, B, [2026, 6, 99, len(rows)]); L, U = FO.corners(u, .20); w = FO.corners(FO.pobs(X, g), .20)
    rows.append(dict(pair=f'{r.a}-{r.b}', family=r.fam, tau=kendalltau(u[:, 0], u[:, 1]).statistic, L20=L, U20=U, R20=L / U, R20_lo=FO.pct(bs[:, 3])[0], R20_hi=FO.pct(bs[:, 3])[1], within_L20=w[0], within_U20=w[1], within_R20=w[0] / w[1]))
T = pd.DataFrame(rows).sort_values('R20', ascending=False); T.to_csv('output/first_tree_ratios.csv', index=False); print(T.round(2).to_string(index=False))

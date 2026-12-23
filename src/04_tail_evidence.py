"""Pooled-sample evidence for the focal and reference pairs, complete cases (n = 630).
Selected family against the best radially symmetric family (Gaussian, Frank or Student-t), Vuong
statistic, corner shares against a Gaussian copula with the same Kendall tau, and the BIC of every
family in the catalogue -- including what the library's default pre-selection of families returns.
Writes output/tail_evidence.csv, output/family_bic.csv and output/lambda_curves.npz."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, pyvinecopulib as pv
from scipy.stats import norm
d = FO.load(); g = d.DX4.values; rows, fb, curves = [], [], {}
for a, b in FO.FOCAL + [('ExecFun', 'Memory'), ('Memory', 'Hippocampus')]:
    X = np.column_stack([FO.values(d, a), FO.values(d, b)])
    for tag, gg in [('pooled', None), ('within-arm ranks', g)]:
        r = FO.describe(X, gg); n = r['n']; G = r['gauss20']; r['share_low'] = r['L20'] / n; r['share_high'] = r['U20'] / n; r['z_vs_gauss'] = (r['share_low'] - G) / np.sqrt(G * (1 - G) / n)
        r.update(pair=f'{a}-{b}', analysis=tag); rows.append(r); u = FO.pobs(X, gg); us = np.linspace(.02, .20, 37)
        curves[f'{a}-{b}|{tag}'] = np.vstack([us, [np.mean((u[:, 0] < t) & (u[:, 1] < t)) / t for t in us], [FO.gauss_corner(t, r['tau']) / t for t in us]])
        _, _, S = FO.scan(u, exact=True); old = pv.Bicop.from_data(u, controls=pv.FitControlsBicop(family_set=FO.FAMS, selection_criterion='bic', preselect_families=True))
        o = dict(pair=f'{a}-{b}', analysis=tag, default_preselection_returns=FO.name(old), full_comparison_returns=r['fam'])
        for f, (m, bic) in S.items(): o[str(f).split('.')[-1]] = bic; o[str(f).split('.')[-1] + '_fit'] = FO.name(m)
        fb.append(o)
T = pd.DataFrame(rows); T = T[['pair', 'analysis'] + [c for c in T.columns if c not in ('pair', 'analysis')]]; T.to_csv('output/tail_evidence.csv', index=False); pd.DataFrame(fb).to_csv('output/family_bic.csv', index=False); np.savez('output/lambda_curves.npz', **curves)
print(T.round(3).T.to_string()); print(pd.DataFrame(fb).round(1).T.to_string())

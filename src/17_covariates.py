"""Influence of age, sex, education and APOE e4 on the dependence between biomarkers.

A. Adjustment.  Each biomarker is regressed on age, age^2, sex, years of education and APOE e4
   carriage (least squares); the pair copula is re-estimated on the ranks of the residuals.
B. Strata.  Each focal pair is re-estimated within levels of each covariate, pooled and with ranks
   computed within arm; the difference in Kendall tau between levels has a bootstrap interval.
C. Whole vine on the ten covariate-adjusted biomarkers: which first-tree edges survive adjustment?
Participants with both measures and complete covariates (available cases) are used in A and B, the
630 complete cases in C.   Writes output/covariates_adjusted.csv, output/covariates_strata.csv,
output/covariates_vine.csv.                                   Usage: python src/17_... [B]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, vinelib as V, pyvinecopulib as pv
from scipy.stats import kendalltau
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
E = pd.read_csv('data/adni_eligible.csv'); COV = ['AGE', 'SEX_bin', 'EDUC', 'APOE4_bin']

def resid(d, y):
    a = (d.AGE - d.AGE.mean()) / d.AGE.std(); Z = np.column_stack([np.ones(len(d)), a, a**2, d.SEX_bin, d.EDUC, d.APOE4_bin]).astype(float)
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]

rows = []
for i, (a, b) in enumerate(FO.FOCAL):
    d = E.dropna(subset=[FO.COL[a], FO.COL[b]] + COV); g = d.DX4.values
    raw = np.column_stack([FO.values(d, a), FO.values(d, b)]); adj = np.column_stack([resid(d, raw[:, 0]), resid(d, raw[:, 1])])
    for j, (tag, X) in enumerate([('unadjusted', raw), ('adjusted for age, sex, education, APOE e4', adj)]):
        for k, (an, gg) in enumerate([('pooled', None), ('within-arm ranks', g)]):
            r = FO.describe(X, gg); bs = FO.corner_boot(X, B, [2026, 17, i, j, k], gg, gg is not None)
            for m, q in enumerate(FO.QS): c = f'{int(100*q):02d}'; r['R' + c + '_lo'], r['R' + c + '_hi'] = FO.pct(bs[:, m])
            rows.append(dict(pair=f'{a}-{b}', covariates=tag, analysis=an, **r))
T = pd.DataFrame(rows); T.to_csv('output/covariates_adjusted.csv', index=False)
print(T[['pair', 'covariates', 'analysis', 'n', 'tau', 'fam', 'lamL', 'lamU', 'dBIC', 'L20', 'U20', 'R20', 'R20_lo', 'R20_hi']].round(3).to_string(index=False))

rows = []
def strat(d):
    return {'sex': np.where(d.SEX_bin == 1, 'female', 'male'), 'age': np.where(d.AGE < 72, '<72 y', '>=72 y'),
            'education': np.where(d.EDUC <= 16, '<=16 y', '>16 y'), 'APOE e4': np.where(d.APOE4_bin == 1, 'carrier', 'non-carrier')}
for i, (a, b) in enumerate(FO.FOCAL):
    d = E.dropna(subset=[FO.COL[a], FO.COL[b]] + COV); X = np.column_stack([FO.values(d, a), FO.values(d, b)]); g = d.DX4.values
    for j, (cv, lev) in enumerate(strat(d).items()):
        D = {}
        for k, (an, w) in enumerate([('pooled', False), ('within-arm ranks', True)]):
            for l in sorted(set(lev)):
                m = lev == l; r = FO.describe(X[m], g[m] if w else None); rng = np.random.default_rng([2026, 17, 50 + i, j, k, len(l)])
                R20 = np.empty(B); tb = np.empty(B); Xm, gm = X[m], g[m]
                for s in range(B):
                    ii = FO.resample(len(Xm), rng, gm if w else None); u = FO.pobs(Xm[ii], gm[ii] if w else None); tb[s] = kendalltau(u[:, 0], u[:, 1]).statistic
                    h = FO.corners(u, .2); R20[s] = FO.ratio(*h, 0.5)
                D[(an, l)] = (r['tau'], tb); rows.append(dict(pair=f'{a}-{b}', covariate=cv, level=l, analysis=an, n=int(m.sum()), tau=r['tau'], tau_lo=np.percentile(tb, 5), tau_hi=np.percentile(tb, 95),
                                                            fam=r['fam'], lamL=r['lamL'], lamU=r['lamU'], L20=r['L20'], U20=r['U20'], R20=r['R20'], R20_lo=np.percentile(R20, 5), R20_hi=np.percentile(R20, 95)))
            l1, l2 = sorted(set(lev)); dt = D[(an, l1)][1] - D[(an, l2)][1]; rows[-1]['tau_diff'] = D[(an, l1)][0] - D[(an, l2)][0]
            rows[-1]['tau_diff_lo'], rows[-1]['tau_diff_hi'] = np.percentile(dt, [5, 95])
S = pd.DataFrame(rows); S.to_csv('output/covariates_strata.csv', index=False); print(S.round(3).to_string(index=False))

# ---- C
C = pd.read_csv('data/adni_merged.csv'); BIO = ['Memory', 'ExecFun', 'Amyloid', 'FDG', 'Hippocampus', 'Caudate', 'Putamen', 'Thalamus', 'PCC', 'Precuneus']
def vine(X):
    m = pv.Vinecop.from_data(FO.pobs(X), controls=pv.FitControlsVinecop(family_set=V.FAMS, selection_criterion='mbicv', trunc_lvl=V.TRUNC, preselect_families=V.PRESELECT, num_threads=2))
    M = np.array(m.structure.matrix); p = X.shape[1]; o = []
    for t, tree in enumerate(m.pair_copulas):
        for e, bc in enumerate(tree):
            if bc.family == pv.BicopFamily.indep: continue
            lo, hi = V._tail(bc); o.append(dict(tree=t + 1, pair=' - '.join(sorted((BIO[M[p-1-e, e]-1], BIO[M[t, e]-1]))), given='; '.join(sorted(BIO[M[k, e]-1] for k in range(t))), fam=FO.name(bc), tau=bc.tau, lamL=lo, lamU=hi))
    return pd.DataFrame(o)
raw = np.column_stack([FO.values(C, v) for v in BIO]); adj = np.column_stack([resid(C, raw[:, j]) for j in range(len(BIO))])
W = pd.concat([vine(raw).assign(biomarkers='unadjusted'), vine(adj).assign(biomarkers='adjusted')]); W.to_csv('output/covariates_vine.csv', index=False); print(W.round(3).to_string(index=False))

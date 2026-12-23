"""Focal pairs re-estimated (i) on every enrolled participant with BOTH measures of the pair and
(ii) on the complete cases re-weighted to the enrolled cohort (inverse probability of being a
complete case, given arm, age, sex, education, MMSE and CDR sum of boxes).
Writes output/available_cases.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, vinelib as V
import statsmodels.api as sm
B = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
E = pd.read_csv('data/adni_eligible.csv'); C = pd.read_csv('data/adni_merged.csv'); rows = []

def add(d, a, b, sample, k):
    X = np.column_stack([FO.values(d, a), FO.values(d, b)]); ok = ~np.isnan(X).any(axis=1); X = X[ok]; g = d.DX4.values[ok]
    for tag, gg, within in [('pooled', None, False), ('within-arm ranks', g, True)]:
        r = FO.describe(X, gg if within else None)
        bs = FO.corner_boot(X, B, [2026, 13, k, int(within)], g if within else None, within)
        for j, q in enumerate(FO.QS): r[f'R{int(100*q):02d}_lo'], r[f'R{int(100*q):02d}_hi'] = FO.pct(bs[:, j])
        r.update(pair=f'{a}-{b}', sample=sample, analysis=tag); rows.append(r)

for k, (a, b) in enumerate(FO.FOCAL):
    add(C, a, b, 'complete cases', 10 * k); add(E, a, b, 'available cases', 10 * k + 1)

# ---- inverse-probability weighting of the complete cases to the enrolled cohort
E['cc'] = E.RID.isin(C.RID).astype(int)
Z = pd.get_dummies(E.DX4)[['EMCI', 'LMCI', 'AD']].astype(float)
for c in ['AGE', 'SEX_bin', 'EDUC', 'MMSCORE', 'CDRSB']: Z[c] = (E[c] - E[c].mean()) / E[c].std()
m = sm.Logit(E.cc, sm.add_constant(Z)).fit(disp=0); E['w'] = E.cc.mean() / m.predict()
print('odds ratios for being a complete case (per SD for continuous covariates)')
print(pd.DataFrame({'OR': np.exp(m.params), 'lo95': np.exp(m.conf_int()[0]), 'hi95': np.exp(m.conf_int()[1]), 'p': m.pvalues}).round(3).to_string())
W = C.merge(E[['RID', 'w']], on='RID').w.values; print('weights: min %.2f median %.2f max %.2f, effective n %.0f' % (W.min(), np.median(W), W.max(), W.sum()**2 / (W**2).sum()))

def wpobs(X, w, g=None):
    U = np.empty_like(X, float)
    for s in ([None] if g is None else np.unique(g)):
        m_ = np.ones(len(X), bool) if s is None else g == s
        for j in range(2):
            x = X[m_, j]; ww = w[m_]; o = np.argsort(x, kind='stable'); cum = np.empty(len(x)); cum[o] = np.cumsum(ww[o]) - ww[o] / 2
            U[m_, j] = cum / ww.sum()
    return U
for a, b in FO.FOCAL:
    X = np.column_stack([FO.values(C, a), FO.values(C, b)]); g = C.DX4.values
    for tag, gg in [('pooled', None), ('within-arm ranks', g)]:
        u = wpobs(X, W, gg); w = W / W.mean(); b_ = FO.fit(u, weights=w); s_ = FO.fit(u, FO.SYM, weights=w); lo, hi = FO.tails(b_)
        r = dict(pair=f'{a}-{b}', sample='complete cases, weighted', analysis=tag, n=len(u), fam=FO.name(b_), tau_model=b_.tau, lamL=lo, lamU=hi, best_sym=FO.name(s_))
        def wbic(m2): return -2 * np.sum(w * np.log(np.maximum(m2.pdf(u), 1e-300))) + np.size(m2.parameters) * np.log(len(u))
        r['dBIC'] = wbic(s_) - wbic(b_)
        for q in FO.QS:
            l = np.sum(w * ((u[:, 0] < q) & (u[:, 1] < q))); h = np.sum(w * ((u[:, 0] > 1 - q) & (u[:, 1] > 1 - q)))
            r[f'L{int(100*q):02d}'], r[f'U{int(100*q):02d}'], r[f'R{int(100*q):02d}'] = l, h, l / h
        rows.append(r)
T = pd.DataFrame(rows); T = T[['pair', 'sample', 'analysis'] + [c for c in T.columns if c not in ('pair', 'sample', 'analysis')]]
T.to_csv('output/available_cases.csv', index=False)
print(T[['pair', 'sample', 'analysis', 'n', 'tau', 'fam', 'lamL', 'lamU', 'dBIC', 'L20', 'U20', 'R20', 'R20_lo', 'R20_hi', 'R10', 'R10_lo', 'R10_hi']].round(3).to_string(index=False))

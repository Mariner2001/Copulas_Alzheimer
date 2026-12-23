"""Does the answer depend on how disease stage is defined?   Three sensitivity analyses.

A. Biological strata.  Within-stratum ranks are recomputed with strata that use no cognitive test:
     p-tau quartiles : quartiles of baseline CSF p-tau181 (Elecsys) -- used for both focal pairs,
                       because it uses neither the PET amyloid measure nor FDG nor cognition;
     A x T groups    : florbetapir SUVR >= 1.11 crossed with CSF p-tau181 > 27 pg/mL -- memory-FDG only
                       (never for memory-amyloid, whose own tail is defined on the same SUVR).
   Each is compared with the pooled sample and with the clinical arms on the SAME participants.
B. A memory measure that plays no part in enrolment.  The arms were defined with Logical Memory,
   MMSE and CDR; RAVLT immediate recall (sum of trials 1-5) was not an enrolment criterion.
C. Reverse benchmark for circularity.  Lower-tail dependence is made REAL (a single Clayton copula at
   the pooled estimate) and the arms are generated from memory alone, with the observed relation
   between memory and arm.  If within-arm ranks destroyed genuine tail asymmetry, R would fall to 1
   here too.
Writes output/staging_sensitivity.csv and output/reverse_benchmark.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, pyvinecopulib as pv
B = int(sys.argv[1]) if len(sys.argv) > 1 else 5000; M = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
E = pd.read_csv('data/adni_eligible.csv'); rows = []

def analyse(d, a, b, strat, tag, k):
    X = np.column_stack([FO.values(d, a), FO.values(d, b)]); g = None if strat is None else np.asarray(strat)
    r = FO.describe(X, g); bs = FO.corner_boot(X, B, [2026, 16, k], g, g is not None)
    for j, q in enumerate(FO.QS): c = f'{int(100*q):02d}'; r['R' + c + '_lo'], r['R' + c + '_hi'] = FO.pct(bs[:, j])
    r.update(pair=f'{a}-{b}', strata=tag, stratum_sizes='' if g is None else '; '.join(f'{s} {n}' for s, n in pd.Series(g).value_counts().sort_index().items())); rows.append(r); return r

E['qT'] = pd.qcut(E.PTAU, 4, labels=['Q1', 'Q2', 'Q3', 'Q4']).astype(object)
E['AT'] = np.where(E.AMY.isna() | E.PTAU.isna(), None, np.where(E.AMY >= 1.11, 'A+', 'A-') + np.where(E.PTAU > 27, 'T+', 'T-'))
# ---- A
s = E.dropna(subset=['ADNI_MEM', 'FDG', 'AMY', 'PTAU']); print('memory-FDG with CSF and amyloid PET: n =', len(s)); print(pd.crosstab(s.DX4, s.AT)); print(pd.crosstab(s.DX4, s.qT))
for k, (st, tag) in enumerate([(None, 'none (pooled)'), (s.DX4, 'clinical arm'), (s.qT, 'CSF p-tau181 quartile'), (s.AT, 'amyloid PET x p-tau181'), (s.DX4 + s.qT, 'clinical arm x p-tau181 quartile')]):
    analyse(s, 'Memory', 'FDG', st, tag, k)
s = E.dropna(subset=['ADNI_MEM', 'AMY', 'PTAU']); print('memory-amyloid with CSF: n =', len(s))
for k, (st, tag) in enumerate([(None, 'none (pooled)'), (s.DX4, 'clinical arm'), (s.qT, 'CSF p-tau181 quartile'), (s.DX4 + s.qT, 'clinical arm x p-tau181 quartile')]):
    analyse(s, 'Memory', 'Amyloid', st, tag, 10 + k)
# ---- B
for j, (y, lab) in enumerate([('FDG', 'FDG'), ('AMY', 'Amyloid')]):
    s = E.dropna(subset=['RAVLTIMM', y])
    for k, (st, tag) in enumerate([(None, 'none (pooled)'), (s.DX4, 'clinical arm')]): analyse(s, 'RAVLTIMM', lab, st, tag, 20 + 2 * j + k)
T = pd.DataFrame(rows); T = T[['pair', 'strata', 'stratum_sizes'] + [c for c in T.columns if c not in ('pair', 'strata', 'stratum_sizes')]]; T.to_csv('output/staging_sensitivity.csv', index=False)
print(T[['pair', 'strata', 'n', 'tau', 'fam', 'lamL', 'lamU', 'dBIC', 'L20', 'U20', 'R20', 'R20_lo', 'R20_hi', 'R10', 'R10_lo', 'R10_hi']].round(3).to_string(index=False))

# ---- C
out = []
for a, b in FO.FOCAL[:2]:
    d = E.dropna(subset=[FO.COL[a], FO.COL[b]]); X = np.column_stack([FO.values(d, a), FO.values(d, b)]); g = d.DX4.values; n = len(d)
    th = FO.fit(FO.pobs(X), [FO.F.clayton]); o = np.argsort(X[:, 0]); mem, arm = X[o, 0], g[o]; rng = np.random.default_rng([2026, 16, 99])
    Rp, Rw, low = [], [], 0
    for r in range(M):
        u = np.asarray(th.simulate(n, seeds=[int(x) for x in rng.integers(1, 2**31 - 1, 3)])); i = np.argsort(np.argsort(u[:, 0]))    # i = memory rank -> observed memory value and arm
        Y = np.column_stack([mem[i], u[:, 1]]); gg = arm[i]; up, uw = FO.pobs(Y), FO.pobs(Y, gg); Rp.append(FO.ratio(*FO.corners(up, .2))); Rw.append(FO.ratio(*FO.corners(uw, .2)))
        if r < 200: m = FO.scan(uw)[0]; lo, hi = FO.tails(m); low += lo - hi > 1e-3
    obs = FO.ratio(*FO.corners(FO.pobs(X, g), .2)); Rw = np.array(Rw)
    out.append(dict(pair=f'{a}-{b}', n=n, tau=th.tau, kappa_true=FO.tails(th)[0], R_pooled_median=np.median(Rp), R_within_median=np.median(Rw), R_within_lo=np.percentile(Rw, 5), R_within_hi=np.percentile(Rw, 95),
                    R_within_observed=obs, p_lower=(np.sum(Rw <= obs) + 1) / (M + 1), pct_within_selecting_lower_tail=100 * low / min(M, 200), replicates=M))
R = pd.DataFrame(out); R.to_csv('output/reverse_benchmark.csv', index=False); print(R.round(3).to_string(index=False))

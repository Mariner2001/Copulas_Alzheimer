"""Direct bivariate bootstrap of pre-specified pairs, pooled, within arm (ranks) and in each arm.

Participants are resampled (within arm whenever arms are kept separate), ranks are recomputed and
the copula family is re-selected by BIC in EVERY resample, so the interval of each marginal
coefficient includes family-selection variability while the estimand (an unconditional pair) stays
fixed.  In the single-arm analyses the independence copula is an additional candidate.
Writes output/fixed_pair_bootstrap.csv (summary) and output/fixed_pair_draws.pkl (one row of
estimates per resample; no individual-level data).     Usage: python src/14_... [B] [jobs]"""
import os, sys, pickle, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO
from scipy.stats import kendalltau

REF = [('ExecFun', 'Memory'), ('Memory', 'Hippocampus')]
QS = (0.05, 0.10, 0.15, 0.20, 0.30)          # 0.30 added, before running, for the single-arm analyses
LOWER = {'clayton', 'gumbel180', 'joe180', 'bb1', 'bb7', 'bb1180', 'bb7180', 'student'}

def get(sample, a, b, arm):
    d = pd.read_csv('data/adni_merged.csv' if sample == 'complete' else 'data/adni_eligible.csv')
    X = np.column_stack([FO.values(d, a), FO.values(d, b)]); g = d.DX4.values
    ok = ~np.isnan(X).any(axis=1) & ((g == arm) if arm in FO.ARMS else True)
    return X[ok], g[ok]

def one(X, g, within, indep):
    u = FO.pobs(X, g if within else None); fams = FO.FAMS + ([FO.F.indep] if indep else [])
    b, s, m = FO.scan(u, fams); lo, hi = FO.tails(b) if b.family != FO.F.indep else (0.0, 0.0)
    r = dict(tau=kendalltau(u[:, 0], u[:, 1]).statistic, fam=FO.name(b), lamL=lo, lamU=hi, dBIC=s.bic(u) - b.bic(u),
             frank_minus_clayton=m[FO.F.clayton][1] - m[FO.F.frank][1])
    for q in QS: r[f'L{int(round(100*q)):02d}'], r[f'U{int(round(100*q)):02d}'] = FO.corners(u, q)
    return r

def run(job):
    k, (sample, a, b, arm), B = job; t = time.time(); X, g = get(sample, a, b, arm); within = arm == 'within'; indep = arm in FO.ARMS
    pt = one(X, g, within, indep); rng = np.random.default_rng([2026, 14, k]); D = []
    for _ in range(B):
        i = FO.resample(len(X), rng, g if within else None); D.append(one(X[i], g[i], within, indep))
    D = pd.DataFrame(D); s = dict(pair=f'{a}-{b}', sample=sample, analysis={'all': 'pooled', 'within': 'within-arm ranks'}.get(arm, arm), n=len(X), **pt)
    s['tau_lo'], s['tau_hi'] = FO.pct(D.tau); s['lamL_med'] = D.lamL.median(); s['lamL_lo'], s['lamL_hi'] = FO.pct(D.lamL)
    z = D.lamL - D.lamU; s['zeta'] = pt['lamL'] - pt['lamU']; s['zeta_med'] = z.median(); s['zeta_lo'], s['zeta_hi'] = FO.pct(z)
    s['pct_lamL_pos'] = 100 * (D.lamL > 1e-3).mean(); s['pct_asym_lower'] = 100 * (z > 1e-3).mean(); s['pct_asym_upper'] = 100 * (z < -1e-3).mean()
    s['pct_frank_beats_clayton'] = 100 * (D.frank_minus_clayton > 0).mean(); s['dBIC_lo'], s['dBIC_hi'] = FO.pct(D.dBIC)
    for q in QS:
        c = f'{int(round(100*q)):02d}'; s['R' + c] = FO.ratio(pt['L' + c], pt['U' + c]); s['R' + c + '_lo'], s['R' + c + '_hi'] = FO.pct((D['L' + c] + .5) / (D['U' + c] + .5))
    s['families'] = '; '.join(f'{f} {100*v:.0f}%' for f, v in D.fam.value_counts(normalize=True).head(5).items())
    print(f"{s['pair']:20s} {sample:9s} {s['analysis']:16s} n={len(X):3d}  {time.time()-t:.0f}s", flush=True)
    return k, s, D

if __name__ == '__main__':
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    cfg = [('complete', a, b, m) for a, b in FO.FOCAL + REF for m in ('all', 'within')]
    cfg += [('available', a, b, m) for a, b in FO.FOCAL[:2] for m in ('all', 'within')]
    cfg += [('available', a, b, arm) for a, b in FO.FOCAL for arm in FO.ARMS]
    with get_context('spawn').Pool(jobs) as pool: out = sorted(pool.imap_unordered(run, [(k, c, B) for k, c in enumerate(cfg)]), key=lambda z: z[0])
    S = pd.DataFrame([o[1] for o in out]); S.to_csv('output/fixed_pair_bootstrap.csv', index=False)
    pickle.dump({(o[1]['pair'], o[1]['sample'], o[1]['analysis']): o[2] for o in out}, open('output/fixed_pair_draws.pkl', 'wb'))
    print(S[['pair', 'sample', 'analysis', 'n', 'tau', 'fam', 'lamL', 'lamL_med', 'lamL_lo', 'lamL_hi', 'pct_lamL_pos', 'R20', 'R20_lo', 'R20_hi']].round(2).to_string(index=False))

"""What magnitude of corner asymmetry can the analysis detect at the observed sample sizes?

(a) Corner ratio.  Data are simulated from copulas with a KNOWN ratio R(0.20) between the lower and
    the upper 20% x 20% corner.  The copula is a 5 x 5 checkerboard: the cell masses of a Gaussian
    copula with Kendall tau 0.15 or 0.30 (the range seen within arms), with the total mass of the two
    corner cells kept and split in the ratio R, and the remaining cells rebalanced by iterative
    proportional fitting so that the margins stay uniform.  Power = probability that the 90% interval
    used in the paper (case bootstrap, ranks recomputed) excludes 1; coverage is also reported.
(b) Family selection.  Probability that BIC selects a lower-tail-asymmetric family when the truth is
    Gaussian or Frank (false selection) or Clayton (correct selection).
Sample sizes: AD arm among complete cases (97) and among participants with both memory and FDG (144),
CN (186) and EMCI (305) arms, and the pooled samples (630, 792).
Writes output/power_corner.csv, output/power_mdr.csv and output/power_family.csv.
Usage: python src/15_power.py [simulations] [jobs]"""
import os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, pyvinecopulib as pv
F = FO.F; Q = 0.20; BB = 250
NS = [97, 144, 186, 305, 630, 792]; TAUS = [0.15, 0.30]; RS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]

def bic(f, t, rot=0): return pv.Bicop(f, rot, pv.Bicop(f).tau_to_parameters(t))

def cells(t, R):
    g = np.linspace(0, 1, 6); G = np.array([[float(bic(F.gaussian, t).cdf(np.array([[a, b]]))[0]) if a * b > 0 else 0.0 for b in g] for a in g])
    P = np.diff(np.diff(G, axis=0), axis=1); s = P[0, 0] + P[4, 4]; P[0, 0], P[4, 4] = s * R / (1 + R), s / (1 + R)
    free = np.ones((5, 5), bool); free[0, 0] = free[4, 4] = False
    for _ in range(500):
        for ax in (1, 0):
            fix = np.where(free, 0, P).sum(axis=ax, keepdims=True); fr = np.where(free, P, 0).sum(axis=ax, keepdims=True); P = np.where(free, P * (0.2 - fix) / fr, P)
    assert np.allclose(P.sum(0), .2, atol=1e-6) and np.allclose(P.sum(1), .2, atol=1e-6) and P.min() > 0 and abs(P[0, 0] / P[4, 4] - R) < 1e-9
    return P

def corner_job(job):
    k, n, t, R, M = job; rng = np.random.default_rng([2026, 15, k]); P = cells(t, R).ravel(); P = P / P.sum(); exc = low = cov = 0
    for _ in range(M):
        c = rng.choice(25, n, p=P); X = (np.column_stack([c // 5, c % 5]) + rng.uniform(size=(n, 2))) / 5; I = rng.integers(0, n, (BB, n)); r = np.empty(BB)
        for b in range(BB): l, h = FO.corners(FO.pobs(X[I[b]]), Q); r[b] = (l + .5) / (h + .5)
        a, z = np.percentile(r, [5, 95]); low += a > 1; exc += (a > 1) | (z < 1); cov += a <= R <= z
    return dict(n=n, tau=t, R_true=R, p_interval_excludes_1=exc / M, p_interval_above_1=low / M, coverage90=cov / M, sims=M)

def family_job(job):
    k, n, t, f, M = job; rng = np.random.default_rng([2026, 16, k]); c = bic(getattr(F, f), t); low = asy = 0; kap = []
    for _ in range(M):
        u = FO.pobs(np.asarray(c.simulate(n, seeds=[int(x) for x in rng.integers(1, 2**31 - 1, 3)]))); m = FO.scan(u)[0]; lo, hi = FO.tails(m)
        low += lo > 1e-3; asy += lo - hi > 1e-3; kap.append(lo)
    return dict(n=n, tau=t, truth=f, R_true=FO.model_ratio(c, Q)[0], lamL_true=FO.tails(c)[0], pct_lamL_pos=100 * low / M, pct_lower_asym=100 * asy / M, kappa_hat_median=np.median(kap), sims=M)

if __name__ == '__main__':
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 400; J = int(sys.argv[2]) if len(sys.argv) > 2 else 2; t0 = time.time()
    # largest ratio any family of the catalogue can produce at u = 0.20
    mx = max((FO.model_ratio(bic(f, t, r), Q)[0], str(f).split('.')[-1] + (str(r) if r else ''), round(t, 2)) for f, r in ((F.clayton, 0), (F.gumbel, 180), (F.joe, 180)) for t in np.arange(.05, .9, .01)); print('largest R(0.20) in the catalogue:', mx)
    cj = [(100 * i + 10 * j + m, n, t, R, M) for i, n in enumerate(NS) for j, t in enumerate(TAUS) for m, R in enumerate(RS)]
    fj = [(100 * i + 10 * j + m, n, t, f, M) for i, n in enumerate(NS) for j, t in enumerate(TAUS) for m, f in enumerate(('gaussian', 'frank', 'clayton'))]
    with get_context('spawn').Pool(J) as p:
        C = pd.DataFrame(p.map(corner_job, cj, chunksize=1)); C.to_csv('output/power_corner.csv', index=False); print('corner', round(time.time() - t0), 's', flush=True)
        A = pd.DataFrame(p.map(family_job, fj, chunksize=1)); A.to_csv('output/power_family.csv', index=False); print('family', round(time.time() - t0), 's', flush=True)
    rows = []                                                             # minimum detectable ratio: probit regression of power on log R
    from scipy.stats import norm
    for (n, t), g in C[C.R_true > 1].groupby(['n', 'tau']):
        y = norm.ppf(np.clip(g.p_interval_above_1, .5 / M, 1 - .5 / M)); w = norm.pdf(y)**2 / (np.clip(g.p_interval_above_1, .5 / M, 1 - .5 / M) * np.clip(1 - g.p_interval_above_1, .5 / M, 1)); b, a = np.polyfit(np.log(g.R_true), y, 1, w=np.sqrt(w))
        rows.append(dict(n=n, tau=t, R_detectable_80=np.exp((norm.ppf(.8) - a) / b), R_detectable_50=np.exp(-a / b)))
    D = pd.DataFrame(rows); D.to_csv('output/power_mdr.csv', index=False); print(D.round(2).to_string(index=False))
    print(C.pivot_table(index=['tau', 'n'], columns='R_true', values='p_interval_above_1').round(2).to_string()); print(C.pivot_table(index=['tau', 'n'], columns='R_true', values='coverage90').round(2).to_string())
    print(A.round(3).to_string(index=False))

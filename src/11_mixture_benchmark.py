"""Stage-mixture benchmark: how much finite-threshold corner asymmetry can pooling the four
enrolment arms produce when the within-arm copula is radially symmetric and tail-independent?

Within-arm copula: Gaussian or Frank.  Specifications:
  arm        : arm-specific Kendall tau and margins fixed at their estimates (plug-in);
  propagated : in every replicate the participants of each arm are first resampled, and margins and
               tau are re-estimated from that resample, so estimation uncertainty is propagated;
  common     : a single pooled within-arm tau for all arms (sensitivity analysis).
Each replicate draws every arm at its observed size from its (empirical) margins, pools, re-ranks
and computes the lower/upper corner ratio R(u).  For a subset of replicates the pair-copula family
is also selected by BIC on the pooled replicate, exactly as in the data: by the mixture bound
(Supplementary Section S1) the true lambda_L of these pooled copulas is zero.
Writes output/mixture_benchmark.csv.        Usage: python src/11_... [B] [B_family] [jobs]"""
import os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO, pyvinecopulib as pv
from scipy.stats import kendalltau, norm

TGRID = np.linspace(-0.95, 0.95, 381)
FRANK = np.array([0.0 if abs(t) < 1e-9 else float(np.ravel(pv.Bicop(FO.F.frank).tau_to_parameters(t))[0]) for t in TGRID])

def draw(cop, tau, n, rng):
    u = rng.uniform(size=n); w = rng.uniform(size=n)
    if cop == 'gaussian':
        r = np.sin(np.pi * tau / 2); return u, norm.cdf(r * norm.ppf(u) + np.sqrt(1 - r * r) * norm.ppf(w))
    th = np.interp(tau, TGRID, FRANK)
    if abs(th) < 1e-4: return u, w
    return u, -np.log1p(w * np.expm1(-th) / (w + (1 - w) * np.exp(-th * u))) / th     # inverse of the Frank h-function

def run(job):
    a, b, cop, spec, B, BF, seed = job; t0 = time.time(); d = FO.load(); g = d.DX4.values
    X = np.column_stack([FO.values(d, a), FO.values(d, b)]); G = [X[g == s] for s in FO.ARMS]; rng = np.random.default_rng([2026, 11, seed])
    uo = FO.pobs(X); obs = {q: FO.ratio(*FO.corners(uo, q)) for q in FO.QS}
    uw = FO.pobs(X, g); tc = kendalltau(uw[:, 0], uw[:, 1]).statistic
    tau0 = [tc if spec == 'common' else kendalltau(x[:, 0], x[:, 1]).statistic for x in G]
    R = np.empty((B, len(FO.QS))); fam, kap = [], []
    for r in range(B):
        out = []
        for x, t in zip(G, tau0):
            n = len(x)
            if spec == 'propagated': x = x[rng.integers(0, n, n)]; t = kendalltau(x[:, 0], x[:, 1]).statistic
            u, v = draw(cop, t, n, rng)
            out.append(np.column_stack([np.sort(x[:, 0])[np.minimum((u * n).astype(int), n - 1)], np.sort(x[:, 1])[np.minimum((v * n).astype(int), n - 1)]]))
        Y = np.vstack(out); up = FO.pobs(Y)
        for j, q in enumerate(FO.QS): R[r, j] = FO.ratio(*FO.corners(up, q)) if FO.corners(up, q)[1] else np.nan
        if r < BF:
            m = FO.scan(up)[0]; lo, hi = FO.tails(m); fam.append(FO.name(m)); kap.append((lo, hi))
    rows = []; K = np.array(kap).reshape(-1, 2); ft = pd.Series(fam, dtype=object).value_counts(normalize=True).head(4)
    for j, q in enumerate(FO.QS):
        x = R[:, j]; x = np.where(np.isnan(x), np.inf, x); lo, md, hi = [v if v < 1e8 else np.inf for v in np.percentile(np.minimum(x, 1e9), [5, 50, 95])]   # empty upper corner: ratio = infinity
        rows.append(dict(pair=f'{a}-{b}', copula=cop, spec=spec, u=q, R_observed=obs[q], R_median=md, R_lo=lo, R_hi=hi,
                         p_upper=(np.sum(x >= obs[q] - 1e-12) + 1) / (B + 1), share_log_asymmetry=np.log(md) / np.log(obs[q]), replicates=B,
                         tau_arms='; '.join(f'{s} {t:.2f}' for s, t in zip(FO.ARMS, tau0)),
                         pct_selecting_lower_tail=100 * np.mean(K[:, 0] - K[:, 1] > 1e-3) if len(K) else np.nan,
                         kappa_hat_median=np.median(K[:, 0]) if len(K) else np.nan, families='; '.join(f'{f} {100*v:.0f}%' for f, v in ft.items())))
    print(f"{a}-{b:10s} {cop:8s} {spec:10s} {time.time()-t0:.0f}s", flush=True); return rows

if __name__ == '__main__':
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 4000; BF = int(sys.argv[2]) if len(sys.argv) > 2 else 500; J = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    jobs = [(a, b, c, s, B, BF if s != 'common' else 0, 100 * i + 10 * j + k) for i, (a, b) in enumerate(FO.FOCAL)
            for j, c in enumerate(('gaussian', 'frank')) for k, s in enumerate(('arm', 'propagated', 'common'))]
    with get_context('spawn').Pool(J) as pool: out = pool.map(run, jobs, chunksize=1)
    T = pd.DataFrame([r for o in out for r in o]); T.to_csv('output/mixture_benchmark.csv', index=False)
    print(T[T.u == 0.20].drop(columns=['u', 'replicates']).round(3).to_string(index=False))
    print(T[T.spec == 'propagated'].pivot_table(index=['pair', 'copula'], columns='u', values=['R_observed', 'R_median', 'p_upper']).round(3).to_string())

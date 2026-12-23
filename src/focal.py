"""Shared tools for the fixed-pair (bivariate) analyses.

Orientation: every biomarker is oriented so that SMALLER values mean MORE pathology, so the lower
corner (both ranks < u) is joint pathology.  All candidate families are compared by BIC
(vinelib.PRESELECT is False); 'symmetric' means radially symmetric (Gaussian, Frank, Student-t)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pyvinecopulib as pv, vinelib as V
from scipy.stats import rankdata, kendalltau, norm, t as student_t
from scipy.special import gammaln

F = pv.BicopFamily
FAMS = [F.gaussian, F.student, F.clayton, F.gumbel, F.frank, F.joe, F.bb1, F.bb7]
SYM = [F.gaussian, F.frank, F.student]
ARMS = ['CN', 'EMCI', 'LMCI', 'AD']
QS = (0.05, 0.10, 0.15, 0.20)          # thresholds of the original submission
FOCAL = [('Memory', 'FDG'), ('Memory', 'Amyloid'), ('PCC', 'Precuneus')]
COL = dict(zip(V.LAB, V.VARS))
NEG = {'AMY', 'AGE', 'APOE4_bin'}       # reflected so that smaller = more pathology

def load(path='data/adni_merged.csv'):
    return pd.read_csv(path)

def values(d, lab):
    c = COL.get(lab, lab); v = d[c].astype(float).values
    return -v if c in NEG else v

def pobs(X, g=None):
    """Rank pseudo-observations (n x 2); with g, ranks are computed within each stratum."""
    X = np.asarray(X, float); U = np.empty_like(X)
    if g is None:
        return rankdata(X, axis=0) / (len(X) + 1)
    for s in np.unique(g):
        m = g == s; U[m] = rankdata(X[m], axis=0) / (m.sum() + 1)
    return U

def fit(u, fams=FAMS, weights=None):
    kw = dict(family_set=fams, selection_criterion='bic', preselect_families=V.PRESELECT)
    if weights is not None: kw['weights'] = np.asarray(weights, float)
    return pv.Bicop.from_data(u, controls=pv.FitControlsBicop(**kw))

# ---- quick screen for the Student-t copula (its exact fit takes 80% of the time of a full scan) ----
_NU = np.array([2.05, 2.4, 3, 4, 5, 6.5, 8, 10, 13, 17, 25, 50.0]); _Z = np.linspace(-4.2, 4.2, 8401)
_TQ = np.vstack([student_t.ppf(norm.cdf(_Z), v) for v in _NU])
_CT = gammaln((_NU + 2) / 2) + gammaln(_NU / 2) - 2 * gammaln((_NU + 1) / 2)

def _student_loglik(u):
    """Approximate maximum of the Student-t copula log-likelihood (grid in nu, local grid in rho)."""
    z = norm.ppf(u); r0 = np.sin(np.pi * kendalltau(u[:, 0], u[:, 1]).statistic / 2); best = -np.inf
    R = np.clip(r0 + np.linspace(-0.12, 0.12, 13), -0.985, 0.985)
    for k, v in enumerate(_NU):
        x, y = np.interp(z[:, 0], _Z, _TQ[k]), np.interp(z[:, 1], _Z, _TQ[k]); m = np.sum(np.log1p(x * x / v) + np.log1p(y * y / v)) * (v + 1) / 2
        q = (x * x + y * y)[None, :] - 2 * R[:, None] * (x * y)[None, :]; om = 1 - R * R
        l = len(u) * (_CT[k] - 0.5 * np.log(om)) - (v + 2) / 2 * np.log1p(q / (v * om[:, None])).sum(axis=1) + m; best = max(best, l.max())
    return best

def scan(u, fams=FAMS, weights=None, exact=False):
    """Fit every family once.  Returns (best, best radially symmetric, {family: (fit, BIC)}); the overall
    winner is the family that fit(u) selects.  The Student-t copula is fitted exactly unless the screen
    shows that it is at least 2 BIC units worse than the best other symmetric family, in which case it
    can be neither the overall nor the symmetric winner and only its approximate BIC is stored."""
    b = {}
    for f in fams:
        if f != F.student: x = fit(u, [f], weights); b[f] = (x, x.bic(u))
    if F.student in fams:
        a = np.inf if (exact or weights is not None) else -2 * _student_loglik(u) + 2 * np.log(len(u))
        if np.isfinite(a) and a - 2 > min(b[f][1] for f in b if f in SYM): b[F.student] = (None, a)
        else: x = fit(u, [F.student], weights); b[F.student] = (x, x.bic(u))
    best = min(b, key=lambda f: b[f][1]); s = min((f for f in b if f in SYM), key=lambda f: b[f][1])
    return b[best][0], b[s][0], b

def name(b):
    f = str(b.family).split('.')[-1]; r = int(b.rotation)
    return f if r == 0 else f'{f}{r}'

def tails(b): return V._tail(b)

def corners(u, q):
    lo = (u[:, 0] < q) & (u[:, 1] < q); hi = (u[:, 0] > 1 - q) & (u[:, 1] > 1 - q)
    return int(lo.sum()), int(hi.sum())

def ratio(l, h, c=0.0):
    return (l + c) / (h + c) if h + c > 0 else np.nan

def model_ratio(b, q):
    """Lower/upper corner ratio implied by a fitted pair copula at threshold q."""
    lo = float(b.cdf(np.array([[q, q]]))[0]); hi = 2 * q - 1 + float(b.cdf(np.array([[1 - q, 1 - q]]))[0])
    return lo / hi, lo, hi

def gauss_corner(q, tau):
    b = pv.Bicop(F.gaussian, 0, np.array([[np.sin(np.pi * tau / 2)]]))
    return float(b.cdf(np.array([[q, q]]))[0])

def describe(X, g=None, qs=QS):
    """Point estimates for one pair: tau, selected family, tail coefficients, BIC comparison, corners."""
    u = pobs(X, g); n = len(u); b, s, all_ = scan(u); lo, hi = tails(b)
    out = dict(n=n, tau=kendalltau(u[:, 0], u[:, 1]).statistic, fam=name(b), tau_model=b.tau, lamL=lo, lamU=hi,
               best_sym=name(s), dBIC=s.bic(u) - b.bic(u), dBIC_vs_gaussian=all_[F.gaussian][1] - b.bic(u),
               dBIC_clayton_vs_sym=s.bic(u) - all_[F.clayton][1])
    l1 = np.log(np.maximum(b.pdf(u), 1e-300)); l0 = np.log(np.maximum(s.pdf(u), 1e-300)); d = l1 - l0
    k1, k0 = np.size(b.parameters), np.size(s.parameters)
    if d.std() > 1e-10:
        z = (d.sum() - (k1 - k0) * np.log(n) / 2) / (np.sqrt(n) * d.std(ddof=1)); out['vuong_z'] = z
        out['vuong_p'] = 2 * norm.sf(abs(z))
    else: out['vuong_z'] = out['vuong_p'] = np.nan
    for q in qs:
        l, h = corners(u, q); out[f'L{int(100*q):02d}'] = l; out[f'U{int(100*q):02d}'] = h
        out[f'R{int(100*q):02d}'] = ratio(l, h)
    out['gauss20'] = gauss_corner(0.20, out['tau'])
    return out

def resample(n, rng, g=None):
    """Indices of one case-bootstrap resample; with g, participants are resampled within stratum."""
    if g is None: return rng.integers(0, n, n)
    return np.concatenate([rng.choice(np.flatnonzero(g == s), int((g == s).sum())) for s in np.unique(g)])

def corner_boot(X, B, seed, g=None, within=False, qs=QS):
    """Case bootstrap of the corner ratio with ranks recomputed in every resample.
    g given: participants resampled within stratum; within=True: ranks also within stratum.
    0.5 is added to both counts in every resample so that the ratio is always defined."""
    rng = np.random.default_rng(seed); X = np.asarray(X, float); n = len(X)
    R = np.empty((B, len(qs)))
    for b in range(B):
        i = resample(n, rng, g); u = pobs(X[i], g[i] if (within and g is not None) else None)
        for j, q in enumerate(qs):
            l, h = corners(u, q); R[b, j] = ratio(l, h, 0.5)
    return R

def pct(x, lo=5, hi=95): return tuple(np.nanpercentile(x, [lo, hi]))

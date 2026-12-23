"""Replication in ADNI participants who do not overlap with the ADNI-GO/ADNI-2 sample.
  memory-FDG     : enrolled in ADNI-1  (baseline FDG meta-ROI, same processing release);
  memory-amyloid : first enrolled in ADNI-3 (baseline florbetapir or florbetaben, in Centiloids).
Groups are the baseline diagnoses CN, MCI and dementia (neither cohort has the EMCI/LMCI split).
For each: pooled and within-group estimates, and the stage-mixture benchmark with uncertainty in the
margins and in Kendall tau propagated.
Writes output/validation.csv.                       Usage: python src/18_... [B_boot] [B_mix]"""
import glob, os, sys, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO
from scipy.stats import kendalltau
sp = importlib.util.spec_from_file_location('mix', os.path.join(os.path.dirname(os.path.abspath(__file__)), '11_mixture_benchmark.py')); mix = importlib.util.module_from_spec(sp); sp.loader.exec_module(mix)
BB = int(sys.argv[1]) if len(sys.argv) > 1 else 5000; BM = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
pick = lambda p: sorted(glob.glob('data/' + p))[-1]
adsl = pd.read_csv('data/adsl.csv').rename(columns={'SUBJID': 'RID'}); adsl = adsl[(adsl.ENRLFL == 'Y') & adsl.DX.isin(['CN', 'MCI', 'DEM'])]
uw = pd.read_csv('data/uwnp.csv'); uw = uw[uw.VISCODE2 == 'bl'].drop_duplicates('RID')[['RID', 'ADNI_MEM']]
fdg = pd.read_csv(pick('UCBERKELEYFDG_8mm*.csv'), low_memory=False); fdg = fdg[(fdg.VISCODE2 == 'bl') & (fdg.ROINAME == 'MetaROI')].groupby('RID').MEAN.mean().rename('FDG').reset_index()
amy = pd.read_csv(pick('UCBERKELEY_AMY_6MM*.csv'), low_memory=False); amy = amy[(amy.VISCODE2 == 'bl') & amy.TRACER.isin(['FBP', 'FBB'])].drop_duplicates('RID')[['RID', 'TRACER', 'CENTILOIDS']]
used = set(pd.read_csv('data/adni_eligible.csv').RID)
D1 = adsl[adsl.ORIGPROT == 'ADNI1'].merge(uw, on='RID').merge(fdg, on='RID').dropna(subset=['ADNI_MEM', 'FDG'])
D3 = adsl[adsl.ORIGPROT == 'ADNI3'].merge(uw, on='RID').merge(amy, on='RID').dropna(subset=['ADNI_MEM', 'CENTILOIDS']); D3['neg'] = -D3.CENTILOIDS
assert not (set(D1.RID) | set(D3.RID)) & used
GR = ['CN', 'MCI', 'DEM']; rows = []

def mixture(X, g, cop, B, seed):
    rng = np.random.default_rng([2026, 18, seed]); G = [X[g == s] for s in GR]; R = np.empty(B)
    for r in range(B):
        out = []
        for x in G:
            n = len(x); y = x[rng.integers(0, n, n)]; t = kendalltau(y[:, 0], y[:, 1]).statistic; u, v = mix.draw(cop, t, n, rng)
            out.append(np.column_stack([np.sort(y[:, 0])[np.minimum((u * n).astype(int), n - 1)], np.sort(y[:, 1])[np.minimum((v * n).astype(int), n - 1)]]))
        l, h = FO.corners(FO.pobs(np.vstack(out)), .20); R[r] = l / h if h else np.inf
    return R

for k, (d, y, pair, coh) in enumerate([(D1, 'FDG', 'Memory-FDG', 'ADNI-1'), (D3, 'neg', 'Memory-Amyloid', 'ADNI-3')]):
    X = d[['ADNI_MEM', y]].to_numpy(float); g = d.DX.values; sz = '; '.join(f'{s} {int((g == s).sum())}' for s in GR)
    print(coh, pair, 'n =', len(d), sz, '| age %.1f (%.1f), female %.0f%%' % (d.AGE.mean(), d.AGE.std(), 100 * (d.SEX == 'Female').mean()), d.TRACER.value_counts().to_dict() if 'TRACER' in d else '')
    for tag, gg in [('pooled', None), ('within-group ranks', g)]:
        r = FO.describe(X, gg); bs = FO.corner_boot(X, BB, [2026, 18, 50 + k, gg is None], gg, gg is not None)
        for j, q in enumerate(FO.QS): c = f'{int(100*q):02d}'; r['R' + c + '_lo'], r['R' + c + '_hi'] = FO.pct(bs[:, j])
        r.update(cohort=coh, pair=pair, analysis=tag, groups=sz)
        if gg is None:
            for j, cop in enumerate(('gaussian', 'frank')):
                R = mixture(X, g, cop, BM, 10 * k + j); r[f'mix_{cop}_median'] = np.median(R); r[f'mix_{cop}_lo'], r[f'mix_{cop}_hi'] = np.percentile(R, [5, 95]); r[f'mix_{cop}_p'] = (np.sum(R >= r['R20'] - 1e-12) + 1) / (BM + 1)
        rows.append(r)
    for s in GR:
        m = g == s; r = FO.describe(X[m]); r.update(cohort=coh, pair=pair, analysis=f'{s} only', groups=sz); rows.append(r)
T = pd.DataFrame(rows); T = T[['cohort', 'pair', 'analysis', 'groups'] + [c for c in T.columns if c not in ('cohort', 'pair', 'analysis', 'groups')]]; T.to_csv('output/validation.csv', index=False)
print(T[['cohort', 'pair', 'analysis', 'n', 'tau', 'fam', 'lamL', 'lamU', 'dBIC', 'L20', 'U20', 'R20', 'R20_lo', 'R20_hi', 'mix_gaussian_median', 'mix_gaussian_p', 'mix_frank_median', 'mix_frank_p']].round(3).to_string(index=False))

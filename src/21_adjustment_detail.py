"""Which covariate matters for the corner asymmetry, and is it the same in the replication cohorts?

A. Regression.  Both biomarkers are replaced by residuals of a linear regression on one covariate, on
   all four (age and age^2, sex, education, APOE e4 carriage) or on all but one.
B. Stratification.  Ranks are computed within clinical group x covariate level.  Unlike A, this makes
   no assumption of additive effects.
C. APOE e4 carriers and non-carriers separately, with the ratio of their corner ratios.
Main sample (available cases): memory-FDG and memory-amyloid.  Replication cohorts of
18_validation.py: ADNI-1 memory-FDG and ADNI-3 memory-amyloid.
Writes output/adjustment_detail.csv and output/apoe_contrast.csv.          Usage: python src/21_... [B]"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; rows, con = [], []
COV = ['AGE', 'SEX_bin', 'EDUC', 'APOE4_bin']; ALL = ['age', 'sex', 'education', 'APOE e4']

def resid(d, y, use):
    Z = [np.ones(len(d))]
    if 'age' in use: a = (d.AGE - d.AGE.mean()) / d.AGE.std(); Z += [a, a**2]
    if 'sex' in use: Z.append(d.SEX_bin)
    if 'education' in use: Z.append(d.EDUC)
    if 'APOE e4' in use: Z.append(d.APOE4_bin)
    Z = np.column_stack(Z).astype(float); return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]

def level(d): return {'APOE e4': np.where(d.APOE4_bin == 1, 'carrier', 'non-carrier'), 'sex': np.where(d.SEX_bin == 1, 'female', 'male'),
                      'age': np.where(d.AGE < 72, '<72 y', '>=72 y'), 'education': np.where(d.EDUC <= 16, '<=16 y', '>16 y')}

def add(X, g, seed, **lab):
    r = FO.describe(X, g); bs = FO.corner_boot(X, B, [2026, 21] + seed, g, g is not None); r['R20_lo'], r['R20_hi'] = FO.pct(bs[:, 3]); rows.append(dict(**lab, **r))

def analyse(d, raw, g, pair, cohort, sets, k0):
    lab = dict(cohort=cohort, pair=pair)
    for k, (tag, use) in enumerate(sets):                                                                      # A
        X = raw if not use else np.column_stack([resid(d, raw[:, j], use) for j in range(2)])
        for m, (an, gg) in enumerate([('pooled', None), ('ranks within groups', g)]): add(X, gg, [k0, k, m], method='regression', covariate=tag, analysis=an, **lab)
    L = level(d)
    for k, c in enumerate(ALL): add(raw, np.array([f'{x}|{y}' for x, y in zip(g, L[c])]), [k0, 50 + k], method='stratification', covariate=c, analysis='ranks within groups', **lab)      # B
    for m, (an, w) in enumerate([('pooled', False), ('ranks within groups', True)]):                             # C
        R = {}
        for k, l in enumerate(('carrier', 'non-carrier')):
            z = L['APOE e4'] == l; gg = g[z] if w else None; u = FO.pobs(raw[z], gg); lo, hi = FO.corners(u, .20)
            R[l] = (lo, hi, FO.corner_boot(raw[z], B, [2026, 21, k0, 90, m, k], gg, w)[:, 3], int(z.sum()), FO.describe(raw[z], gg))
        q = np.log(R['non-carrier'][2]) - np.log(R['carrier'][2]); f = lambda t: t[0] / t[1]
        con.append(dict(**lab, analysis=an, n_carrier=R['carrier'][3], n_non=R['non-carrier'][3], **{f'{a}_{b}': v for a, l in (('carrier', 'carrier'), ('non', 'non-carrier')) for b, v in (('tau', R[l][4]['tau']), ('fam', R[l][4]['fam']), ('L20', R[l][0]), ('U20', R[l][1]), ('R20', f(R[l])), ('lo', FO.pct(R[l][2])[0]), ('hi', FO.pct(R[l][2])[1]))},
                        ratio_of_ratios=f(R['non-carrier']) / f(R['carrier']), rr_lo=np.exp(np.percentile(q, 5)), rr_hi=np.exp(np.percentile(q, 95))))
    print(cohort, pair, 'done', flush=True)

SETS = [('none', [])] + [(c, [c]) for c in ALL] + [('all four', ALL)] + [(f'all but {c}', [x for x in ALL if x != c]) for c in ALL]; S2 = [('none', []), ('APOE e4', ['APOE e4']), ('all four', ALL)]
E = pd.read_csv('data/adni_eligible.csv')
for i, (a, b) in enumerate(FO.FOCAL[:2]):
    d = E.dropna(subset=[FO.COL[a], FO.COL[b]] + COV); analyse(d, np.column_stack([FO.values(d, a), FO.values(d, b)]), d.DX4.values.astype(str), f'{a}-{b}', 'ADNI-GO/2', SETS, i)

pick = lambda p: sorted(glob.glob('data/' + p))[-1]
adsl = pd.read_csv('data/adsl.csv').rename(columns={'SUBJID': 'RID'}); adsl = adsl[(adsl.ENRLFL == 'Y') & adsl.DX.isin(['CN', 'MCI', 'DEM'])].copy()
adsl['SEX_bin'] = (adsl.SEX == 'Female').astype(int); adsl['APOE4_bin'] = adsl.APOE.map(lambda g: np.nan if pd.isna(g) else float(str(g).count('4') >= 1))
uw = pd.read_csv('data/uwnp.csv'); uw = uw[uw.VISCODE2 == 'bl'].drop_duplicates('RID')[['RID', 'ADNI_MEM']]
fdg = pd.read_csv(pick('UCBERKELEYFDG_8mm*.csv'), low_memory=False); fdg = fdg[(fdg.VISCODE2 == 'bl') & (fdg.ROINAME == 'MetaROI')].groupby('RID').MEAN.mean().rename('FDG').reset_index()
amy = pd.read_csv(pick('UCBERKELEY_AMY_6MM*.csv'), low_memory=False); amy = amy[(amy.VISCODE2 == 'bl') & amy.TRACER.isin(['FBP', 'FBB'])].drop_duplicates('RID')[['RID', 'CENTILOIDS']]
d = adsl[adsl.ORIGPROT == 'ADNI1'].merge(uw, on='RID').merge(fdg, on='RID').dropna(subset=['ADNI_MEM', 'FDG'] + COV); analyse(d, d[['ADNI_MEM', 'FDG']].to_numpy(float), d.DX.values.astype(str), 'Memory-FDG', 'ADNI-1', S2, 10)
d = adsl[adsl.ORIGPROT == 'ADNI3'].merge(uw, on='RID').merge(amy, on='RID').dropna(subset=['ADNI_MEM', 'CENTILOIDS'] + COV); analyse(d, np.column_stack([d.ADNI_MEM, -d.CENTILOIDS]).astype(float), d.DX.values.astype(str), 'Memory-Amyloid', 'ADNI-3', S2, 11)
T = pd.DataFrame(rows); T.to_csv('output/adjustment_detail.csv', index=False); C = pd.DataFrame(con); C.to_csv('output/apoe_contrast.csv', index=False)
print(T[['cohort', 'pair', 'method', 'covariate', 'analysis', 'n', 'tau', 'fam', 'lamL', 'dBIC', 'L20', 'U20', 'R20', 'R20_lo', 'R20_hi']].round(3).to_string(index=False)); print(C.round(3).T.to_string())

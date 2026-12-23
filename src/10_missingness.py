"""Complete-case selection: missingness by modality and enrolment arm among the enrolled
participants, and included versus excluded participants on every available measure.
Reads data/adni_eligible.csv; writes output/missingness_by_modality.csv and
output/included_excluded.csv (aggregate statistics only)."""
import numpy as np, pandas as pd
from scipy import stats
ARMS = ['CN', 'EMCI', 'LMCI', 'AD']
VOL = ['Hippocampus', 'Caudate', 'Putamen', 'Thalamus', 'PCC', 'Precuneus']
V14 = ['AGE', 'SEX_bin', 'EDUC', 'ADNI_MEM', 'ADNI_EF', 'APOE4_bin', 'AMY', 'FDG'] + VOL
d = pd.read_csv('data/adni_eligible.csv'); d['complete'] = d[V14].notna().all(axis=1)

rows = []
for lab, m in [('ADNI-MEM and ADNI-EF', d.ADNI_MEM.notna() & d.ADNI_EF.notna()), ('APOE genotype', d.APOE4_bin.notna()),
               ('FDG PET', d.FDG.notna()), ('Florbetapir PET', d.AMY.notna()), ('MRI with FreeSurfer output', d.MRI_run),
               ('FreeSurfer output passing quality control', d[VOL].notna().all(axis=1)),
               ('Memory and FDG', d.ADNI_MEM.notna() & d.FDG.notna()), ('Memory and amyloid', d.ADNI_MEM.notna() & d.AMY.notna()),
               ('All 14 variables (complete case)', d.complete)]:
    r = dict(measure=lab)
    for a in ARMS: r[a] = int(m[d.DX4 == a].sum()); r[a + '_pct'] = 100 * m[d.DX4 == a].mean()
    r['total'] = int(m.sum()); r['total_pct'] = 100 * m.mean()
    t = pd.crosstab(d.DX4, m); r['chi2_p'] = stats.chi2_contingency(t.values)[1] if t.shape[1] == 2 else np.nan
    rows.append(r)
M = pd.DataFrame(rows); M.to_csv('output/missingness_by_modality.csv', index=False)
print('enrolled:', len(d), d.DX4.value_counts().reindex(ARMS).to_dict()); print(M.round(4).to_string(index=False))

def smd(a, b): return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
rows = []
CONT = [('AGE', 'Age (y)'), ('EDUC', 'Education (y)'), ('MMSCORE', 'MMSE'), ('CDRSB', 'CDR sum of boxes'), ('ADASTT13', 'ADAS-Cog13'),
        ('LDELTOTL', 'Logical Memory, delayed recall'), ('RAVLTIMM', 'RAVLT, immediate recall'), ('ADNI_MEM', 'ADNI-MEM'),
        ('ADNI_EF', 'ADNI-EF'), ('FDG', 'FDG meta-ROI'), ('AMY', 'Amyloid SUVR'), ('PTAU', 'CSF p-tau181 (pg/mL)')]
for grp in ['All'] + ARMS:
    s = d if grp == 'All' else d[d.DX4 == grp]; I, E = s[s.complete], s[~s.complete]
    for c, lab in CONT:
        a, b = I[c].dropna(), E[c].dropna()
        rows.append(dict(group=grp, measure=lab, n_included=len(a), mean_included=a.mean(), sd_included=a.std(), n_excluded=len(b),
                         mean_excluded=b.mean(), sd_excluded=b.std(), smd=smd(a, b), p=stats.mannwhitneyu(a, b).pvalue, test='Mann-Whitney'))
    for c, lab in [('SEX_bin', 'Female (%)'), ('APOE4_bin', 'APOE e4 carriers (%)')]:
        a, b = I[c].dropna(), E[c].dropna(); t = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
        rows.append(dict(group=grp, measure=lab, n_included=len(a), mean_included=100 * a.mean(), sd_included=np.nan, n_excluded=len(b),
                         mean_excluded=100 * b.mean(), sd_excluded=np.nan, smd=smd(a, b), p=stats.chi2_contingency(t)[1], test='chi-square'))
C = pd.DataFrame(rows); C.to_csv('output/included_excluded.csv', index=False)
print(C[C.group.isin(['All', 'AD'])].round(3).to_string(index=False))

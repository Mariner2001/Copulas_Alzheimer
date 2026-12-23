"""Builds the analysis sample from the ADNI source tables.

  data/adni_eligible.csv : every participant ENROLLED in ADNI-GO/ADNI-2 in the CN, EMCI, LMCI or AD
                           arm (n = 814), with missing values kept -- used for the missingness and
                           available-case analyses;
  data/adni_merged.csv   : the complete cases on the 14 variables (n = 630);
  output/flow.csv        : participant flow;  output/vine_edges.csv : active edges of the vine.
Both data files hold individual-level ADNI data and must never be committed."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

def pick(pat):
    f = sorted(glob.glob('data/' + pat)); assert f, f'data/{pat} not found'
    return f[-1]

ARMS = ['CN', 'EMCI', 'LMCI', 'AD']
V14 = ['AGE', 'SEX_bin', 'EDUC', 'ADNI_MEM', 'ADNI_EF', 'APOE4_bin', 'AMY', 'FDG',
       'Hippocampus', 'Caudate', 'Putamen', 'Thalamus', 'PCC', 'Precuneus']
CODES = {'Hippocampus': ('ST29SV', 'ST88SV'), 'Caudate': ('ST16SV', 'ST75SV'), 'Putamen': ('ST53SV', 'ST112SV'),
         'Thalamus': ('ST61SV', 'ST120SV'), 'PCC': ('ST50CV', 'ST109CV'), 'Precuneus': ('ST52CV', 'ST111CV')}
flow = []
def log(step, n): flow.append((step, int(n))); print(f"{step:68s} n={int(n)}")

def dx4(s):
    s = str(s)
    for k, v in [('EMCI', 'EMCI'), ('LMCI', 'LMCI'), ('MCI', 'LMCI'), ('AD', 'AD'), ('NL', 'CN'), ('SMC', 'SMC')]:
        if s.startswith(k): return v
    return np.nan

# ---------- 1. cohort: ADNI-GO / ADNI-2, enrolment arm, enrolment status ----------
adsl = pd.read_csv('data/adsl.csv').rename(columns={'SUBJID': 'RID'})
coh = adsl[adsl.ORIGPROT.isin(['ADNIGO', 'ADNI2'])].copy(); log('Records originating in ADNI-GO/ADNI-2', len(coh))
arm = pd.read_csv('data/arm.csv'); arm = arm[arm.ORIGPROT.isin(['ADNIGO', 'ADNI2'])].copy()
arm['DX4'] = arm.ARM.map(dx4); arm = arm.dropna(subset=['DX4']).drop_duplicates('RID')[['RID', 'DX4']]
coh = coh.merge(arm, on='RID', how='left')
coh = coh[coh.DX4.notna()]; log('  assigned to a diagnostic arm at screening', len(coh))
coh = coh[coh.DX4.isin(ARMS)]; log('  CN, EMCI, LMCI or AD arm (SMC arm excluded)', len(coh))
coh = coh[coh.ENRLFL == 'Y'].copy(); log('  enrolled (screened but not enrolled excluded)', len(coh))

# ---------- 2. baseline measures ----------
coh['APOE4_bin'] = coh.APOE.map(lambda g: np.nan if pd.isna(g) else float(str(g).count('4') >= 1))
coh['SEX_bin'] = (coh.SEX == 'Female').astype(int)
uw = pd.read_csv('data/uwnp.csv'); uw = uw[uw.VISCODE2 == 'bl'].drop_duplicates('RID')[['RID', 'ADNI_MEM', 'ADNI_EF']]
coh = coh.merge(uw, on='RID', how='left')
fdg = pd.read_csv(pick('UCBERKELEYFDG_8mm*.csv'), low_memory=False); fdg = fdg[fdg.VISCODE2 == 'bl']
piv = fdg.pivot_table(index='RID', columns='ROINAME', values='MEAN')        # already pons-normalised
coh = coh.merge(piv[['MetaROI']].rename(columns={'MetaROI': 'FDG'}).reset_index(), on='RID', how='left')
amy = pd.read_csv(pick('UCBERKELEY_AMY_6MM*.csv'), low_memory=False); amy = amy[(amy.VISCODE2 == 'bl') & (amy.TRACER == 'FBP')]
assert np.allclose(amy.WHOLECEREBELLUM_SUVR.dropna(), 1.0), 'SUMMARY_SUVR is not whole-cerebellum normalised'
amy = amy.drop_duplicates('RID')[['RID', 'SUMMARY_SUVR', 'AMYLOID_STATUS']].rename(columns={'SUMMARY_SUVR': 'AMY'})
coh = coh.merge(amy, on='RID', how='left')
fs = pd.read_csv(pick('UCSFFSX51*.csv'), low_memory=False); fs = fs[fs.VISCODE2.isin(['scmri', 'bl'])]
coh['MRI_run'] = coh.RID.isin(fs.RID)
fs = fs[fs.OVERALLQC == 'Pass'][['RID', 'ST10CV'] + [c for lr in CODES.values() for c in lr]].copy()
for k, (l, r) in CODES.items(): fs[k] = (fs[l] + fs[r]) / 2.0
# accelerated and non-accelerated T1 scans can both pass: the run with the smaller ICV is kept
fs = fs.rename(columns={'ST10CV': 'ICV'}).dropna(subset=['ICV']).sort_values('ICV').drop_duplicates('RID')
for k in CODES: fs[k] = fs[k] / fs.ICV * 1000.0
coh = coh.merge(fs[['RID', 'ICV'] + list(CODES)], on='RID', how='left')
csf = pd.read_csv('data/csf_elecsys.csv'); csf = csf[csf.VISCODE2 == 'bl'].drop_duplicates('RID')[['RID', 'ABETA42', 'TAU', 'PTAU']]
coh = coh.merge(csf, on='RID', how='left')
coh = coh.reset_index(drop=True); coh.index.name = 'id'; coh.to_csv('data/adni_eligible.csv')

# ---------- 3. complete cases (nested flow) ----------
cur = coh
for step, cols in [('    with ADNI-MEM and ADNI-EF', ['ADNI_MEM', 'ADNI_EF']), ('    and APOE genotype', ['APOE4_bin']),
                   ('    and baseline FDG PET', ['FDG']), ('    and baseline florbetapir PET', ['AMY']),
                   ('    and FreeSurfer volumes passing quality control (complete cases)', V14)]:
    cur = cur.dropna(subset=cols); log(step, len(cur))
final = cur.reset_index(drop=True); final.index.name = 'id'; final.to_csv('data/adni_merged.csv')
print('\n', final.DX4.value_counts().reindex(ARMS).to_dict())
os.makedirs('output', exist_ok=True); pd.DataFrame(flow, columns=['step', 'n']).to_csv('output/flow.csv', index=False)

# ---------- 4. full-sample vine (edge list used by gcgm_benchmark.R) ----------
import vinelib as V
E = V.named_edges(V.fit(V.pseudo(V.orient(final), np.random.default_rng(20240607))))
E['D'] = E.D.map(lambda D: '; '.join(sorted(D)))
E[['tree', 'a', 'b', 'D', 'fam', 'rot', 'tau', 'lamL', 'lamU']].to_csv('output/vine_edges.csv', index=False)
print(f"output/vine_edges.csv written: {len(E)} active edges, first two trees")

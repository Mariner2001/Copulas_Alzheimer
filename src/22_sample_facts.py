"""Facts about the sample that the article quotes and that no other script writes: participants with
two baseline scans that passed quality control, availability of CSF p-tau, make-up of the corners by
enrolment arm, recruitment dates, race and ethnicity.
Writes output/extras.json (counts and percentages only)."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, focal as FO
d = FO.load(); e = pd.read_csv('data/adni_eligible.csv')
fs = pd.read_csv(sorted(glob.glob('data/UCSFFSX51_*.csv'))[-1], low_memory=False)
runs = fs[fs.VISCODE2.isin(['scmri', 'bl']) & (fs.OVERALLQC == 'Pass')].groupby('RID').size()
X = dict(NDUP=int((runs.reindex(d.RID) > 1).sum()), NDUP814=int((runs.reindex(e.RID) > 1).sum()), NPT=int(e[e.RID.isin(d.RID)].PTAU.notna().sum()), corner={})
for a, b in FO.FOCAL + [('ExecFun', 'Memory')]:
    u = FO.pobs(np.column_stack([FO.values(d, a), FO.values(d, b)])); lo, hi = (u < .2).all(1), (u > .8).all(1)
    X['corner'][f'{a}-{b}'] = {k: {s: int((m & (d.DX4 == s)).sum()) for s in FO.ARMS} for k, m in (('low', lo), ('high', hi))}
s = pd.read_csv('data/adsl.csv'); s = s[s.SUBJID.isin(e.RID)]; dt = pd.to_datetime(s.ENRLDT, errors='coerce')
X.update(WHITE=round(100 * (s.RACE == 'White').mean()), NOT_HISPANIC=round(100 * s.ETHNIC.str.startswith('Not').mean()), enrolment_first=dt.min().strftime('%Y-%m'), enrolment_last=dt.max().strftime('%Y-%m'))
json.dump(X, open('output/extras.json', 'w')); print(json.dumps(X, indent=1))

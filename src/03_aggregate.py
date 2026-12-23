"""Summaries of the vine bootstrap for all 91 pairs, and the complete list of active edges.
EIP    : share of resamples in which the pair carries a non-independence copula in T1 or T2;
pT1    : share in which it enters the first tree (where the statement is unconditional);
in T1  : family frequencies, share with lambda_L > 0, median and 5th-95th percentiles of kappa.
Writes output/bootstrap_edges.csv, output/vine_edges_full.csv, output/bootstrap_summary.csv."""
import os, sys, pickle
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, vinelib as V
recs = pickle.load(open('output/boot_all_edges.pkl', 'rb')); B = len(recs); pairs = {}
for r in recs:
    for a, b, D, t, f, rot, tau, lo, hi in r['edges']: pairs.setdefault(frozenset((a, b)), []).append((t, D, f + (str(rot) if rot else ''), tau, lo, hi))
rows = []
for i in range(len(V.LAB)):
    for j in range(i + 1, len(V.LAB)):
        k = frozenset((V.LAB[i], V.LAB[j])); x = pairs.get(k, []); t1 = [e for e in x if e[0] == 1]; e = len(x) / B
        s = dict(a=V.LAB[i], b=V.LAB[j], EIP=e, MCSE=np.sqrt(e * (1 - e) / B), pT1=len(t1) / B)
        if x:
            D, c = Counter(e_[1] for e_ in x).most_common(1)[0]; s.update(modal_tree=len(D) + 1, modal_D='; '.join(sorted(D)), modal_share=c / len(x))
            y = [e_ for e_ in x if e_[1] == D]; s.update(tau_med=np.median([e_[3] for e_ in y]), tau_lo=np.percentile([e_[3] for e_ in y], 5), tau_hi=np.percentile([e_[3] for e_ in y], 95),
                                                         families='; '.join(f'{f} {100*n/len(y):.0f}%' for f, n in Counter(e_[2] for e_ in y).most_common(4)))
        if len(t1) >= 20:
            l = np.array([e_[4] for e_ in t1]); u = np.array([e_[5] for e_ in t1])
            s.update(T1_pct_lamL=100 * np.mean(l > 1e-3), T1_pct_lower_asym=100 * np.mean(l - u > 1e-3), T1_kappa_med=np.median(l), T1_kappa_lo=np.percentile(l, 5), T1_kappa_hi=np.percentile(l, 95),
                     T1_families='; '.join(f'{f} {100*n/len(t1):.0f}%' for f, n in Counter(e_[2] for e_ in t1).most_common(4)))
        rows.append(s)
T = pd.DataFrame(rows).sort_values('EIP', ascending=False); T.to_csv('output/bootstrap_edges.csv', index=False)
n = np.array([len(r['edges']) for r in recs])
S = dict(B=B, active_median=np.median(n), active_p5=np.percentile(n, 5), active_p95=np.percentile(n, 95)); pd.DataFrame([S]).to_csv('output/bootstrap_summary.csv', index=False); print(S)

d = pd.read_csv('data/adni_merged.csv'); cop = V.fit(V.pseudo(V.orient(d), np.random.default_rng(20240607))); E = V.named_edges(cop); par = []
for t, tree in enumerate(cop.pair_copulas):
    for e, bc in enumerate(tree):
        if str(bc.family) != 'BicopFamily.indep': par.append(', '.join(f'{p:.2f}' for p in np.ravel(bc.parameters)))
E['parameters'] = par; E['D'] = E.D.map(lambda D: '; '.join(sorted(D))); key = {frozenset((r.a, r.b)): r for r in T.itertuples()}
E['EIP'] = [key[p].EIP for p in E.pair]; E['pT1'] = [key[p].pT1 for p in E.pair]
E['same_D_share'] = [np.mean([any(frozenset(x[:2]) == p and '; '.join(sorted(x[2])) == D for x in r['edges']) for r in recs]) for p, D in zip(E.pair, E.D)]
E[['tree', 'a', 'b', 'D', 'fam', 'rot', 'parameters', 'tau', 'lamL', 'lamU', 'EIP', 'pT1', 'same_D_share']].to_csv('output/vine_edges_full.csv', index=False)
print(E[['tree', 'a', 'b', 'D', 'fam', 'rot', 'parameters', 'tau', 'lamL', 'EIP', 'pT1', 'same_D_share']].round(3).to_string(index=False)); print(T.head(40).round(3).drop(columns=['families', 'modal_D']).to_string(index=False))

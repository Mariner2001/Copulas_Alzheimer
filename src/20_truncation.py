"""How many trees?  Information criteria of the full-sample vine at every truncation level, the level
returned by the library's sequential rule, and the complete list of active edges of the untruncated
vine.  Writes output/truncation.csv and output/vine_all_edges.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, vinelib as V, pyvinecopulib as pv
U = V.pseudo(V.orient(pd.read_csv('data/adni_merged.csv')), np.random.default_rng(20240607)); p = U.shape[1]; rows = []
seq = {ps: pv.Vinecop.from_data(U, controls=pv.FitControlsVinecop(family_set=V.FAMS, selection_criterion='mbicv', select_trunc_lvl=True, preselect_families=ps, num_threads=2)) for ps in (False, True)}
print('level of the sequential rule: all families compared', seq[False].trunc_lvl, '| with the default pre-selection of families', seq[True].trunc_lvl)
m = V.fit(U, trunc=p - 1); E = V.named_edges(m); par = [', '.join(f'{x:.2f}' for x in np.ravel(b.parameters)) for t in m.pair_copulas for b in t if str(b.family) != 'BicopFamily.indep']
E['parameters'] = par; E['D'] = E.D.map(lambda D: '; '.join(sorted(D))); E[['tree', 'a', 'b', 'D', 'fam', 'rot', 'parameters', 'tau', 'lamL', 'lamU']].to_csv('output/vine_all_edges.csv', index=False)
for k in range(p - 1, 0, -1):
    m.truncate(k); e = V.named_edges(m); w = e[e.tree == k]; rows.append(dict(level=k, active=len(e), active_in_tree=len(w), max_abs_tau_in_tree=w.tau.abs().max() if len(w) else 0, loglik=m.loglik(U), npars=int(m.npars), mBICV=m.mbicv(U), BIC=m.bic(U), AIC=m.aic(U)))
T = pd.DataFrame(rows[::-1]); T['sequential_rule'] = T.level == seq[False].trunc_lvl; T['sequential_rule_with_preselection'] = T.level == seq[True].trunc_lvl; T.to_csv('output/truncation.csv', index=False); print(T.round(2).to_string(index=False))

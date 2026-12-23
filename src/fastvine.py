"""Sequential (Dissmann) selection of a regular vine, written out step by step.

Same rules as pyvinecopulib's Vinecop.from_data(..., selection_criterion='mbicv', trunc_lvl=k,
preselect_families=False): maximum spanning trees on |Kendall tau| subject to the proximity
condition; in tree t the pair copula minimises BIC - 2 log(prior), where the prior probability of a
non-independence copula is 0.9^t.  It is used for the bootstrap because focal.scan() avoids most
Student-t fits, which makes it several times faster; tests/check_fastvine.py verifies on the full
sample and on bootstrap resamples that both implementations return the same edges and families."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, focal as FO, vinelib as V
from scipy.stats import kendalltau
PSI0 = 0.9; CLIP = 1e-10

def _mst(nodes, cand):
    """Kruskal on decreasing |tau|; cand: list of (|tau|, i, j, payload)."""
    par = {v: v for v in nodes}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    out = []
    for w, i, j, pay in sorted(cand, key=lambda z: -z[0]):
        a, b = find(i), find(j)
        if a != b: par[a] = b; out.append((i, j, pay))
        if len(out) == len(nodes) - 1: break
    return out

def fit_vine(U, trunc=V.TRUNC):
    """Edges of the first `trunc` trees: [(a, b, D, tree, family, rotation, tau, lambda_L, lambda_U)]."""
    n, d = U.shape; edges = []; prev = None
    for t in range(1, trunc + 1):
        psi = PSI0 ** t
        if t == 1:
            cand = [(abs(kendalltau(U[:, i], U[:, j]).statistic), i, j, (i, j, frozenset(), U[:, i], U[:, j])) for i in range(d) for j in range(i + 1, d)]; nodes = range(d)
        else:
            cand = []; nodes = range(len(prev))
            for i in range(len(prev)):
                for j in range(i + 1, len(prev)):
                    A, B = prev[i]['all'], prev[j]['all']; D = A & B
                    if len(D) != t - 1: continue                                     # proximity condition
                    a, b = next(iter(A - D)), next(iter(B - D)); x, y = prev[i]['h'][a], prev[j]['h'][b]
                    cand.append((abs(kendalltau(x, y).statistic), i, j, (a, b, D, x, y)))
        cur = []
        for i, j, (a, b, D, x, y) in _mst(nodes, cand):
            u = np.clip(np.column_stack([x, y]), CLIP, 1 - CLIP); m, _, S = FO.scan(u); bic = m.bic(u)
            if bic - 2 * np.log(psi) < -2 * np.log(1 - psi):
                lo, hi = V._tail(m); cur.append(dict(e=(V.LAB[a], V.LAB[b], tuple(sorted(V.LAB[k] for k in D)), t, str(m.family).split('.')[-1], int(m.rotation), float(m.tau), lo, hi), all=D | {a, b},
                                                                                    h={b: m.hfunc1(u), a: m.hfunc2(u)}))
            else: cur.append(dict(e=None, all=D | {a, b}, h={a: x, b: y}))
        edges += [c['e'] for c in cur if c['e'] is not None]; prev = cur
    return edges

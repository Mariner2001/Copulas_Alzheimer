"""Sample held fixed, only the jitter of the discrete margins redrawn (110 draws): separates the
randomisation noise of the continuous extension (Proposition 4) from sampling variability.
Writes output/jitter_agg.csv.   Usage: python src/07_jitter_only.py [jobs]"""
import os, sys, pickle
from collections import Counter
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, vinelib as V, fastvine as FV

def chunk(job):
    start, size = job; X = V.orient(pd.read_csv('data/adni_merged.csv')); rng = np.random.default_rng(555 + start); out = []
    for _ in range(size):
        out.append({frozenset(e[:2]): (e[3], e[4] + (str(e[5]) if e[5] else ''), e[6]) for e in FV.fit_vine(V.pseudo(X, rng))})
    return out

if __name__ == '__main__':
    with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p: J = sum(p.map(chunk, [(0, 55), (55, 55)], chunksize=1), [])
    boot = pd.read_csv('output/bootstrap_edges.csv') if os.path.exists('output/bootstrap_edges.csv') else None; rows = []
    for i in range(len(V.LAB)):
        for j in range(i + 1, len(V.LAB)):
            k = frozenset((V.LAB[i], V.LAB[j])); x = [r[k] for r in J if k in r]; b = np.nan
            if boot is not None: b = float(boot[((boot.a == V.LAB[i]) & (boot.b == V.LAB[j])) | ((boot.a == V.LAB[j]) & (boot.b == V.LAB[i]))].EIP.iloc[0])
            if x or (b == b and b > .05): rows.append(dict(a=V.LAB[i], b=V.LAB[j], EIP_jitter=len(x) / len(J), EIP_bootstrap=b, draws=len(J), families='; '.join(f'{f} {100*n/len(x):.0f}%' for f, n in Counter(e[1] for e in x).most_common(3)) if x else ''))
    T = pd.DataFrame(rows).sort_values('EIP_jitter', ascending=False); T.to_csv('output/jitter_agg.csv', index=False); print(T.round(3).to_string(index=False))

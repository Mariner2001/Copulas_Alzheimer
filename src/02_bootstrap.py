"""Case bootstrap of the full vine (B = 1,000 resamples, fresh jitter at each).

Structure and pair-copula families are re-selected in every resample with the vine truncated after
the second tree, as in the full sample; every active edge is recorded (conditioned pair,
conditioning set, tree, family, rotation, Kendall's tau, lambda_L, lambda_U).

SCHEDULE is the exact sequence of (start, size) chunks behind the published results: each chunk
has its own seed, 90210 + start, so the 1,000 resamples are reproduced exactly.

    python src/02_bootstrap.py [jobs]        # default: 2 processes; resumable chunk by chunk
Writes output/boot_chunks/*.pkl and output/boot_all_edges.pkl  (aggregate estimates only)."""
import sys, os, time, pickle
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, vinelib as V, fastvine as FV

SCHEDULE = [(0,55),(55,55),(110,55),(165,45),(210,45),(255,45),(300,45),(345,45),(390,45),(435,40),
            (475,55),(530,55),(585,55),(640,55),(695,55),(750,55),(805,55),(860,55),(915,30),
            (945,40),(985,15)]
OUT = 'output/boot_chunks'

def run_chunk(job):
    start, size = job
    path = f'{OUT}/chunk_{start:04d}.pkl'
    if os.path.exists(path):
        recs = pickle.load(open(path, 'rb'))
        if len(recs) == size: return start, size, 0.0
    d = pd.read_csv('data/adni_merged.csv'); X = V.orient(d); n = len(d)
    rng = np.random.default_rng(90210 + start); recs = []; t0 = time.time()
    for b in range(size):
        idx = rng.integers(0, n, n)
        U = V.pseudo(X.iloc[idx].reset_index(drop=True), rng)
        recs.append({'edges': FV.fit_vine(U)})
        if (b + 1) % 5 == 0: pickle.dump(recs, open(path + '.part', 'wb'))
    pickle.dump(recs, open(path, 'wb'))
    if os.path.exists(path + '.part'): os.remove(path + '.part')
    return start, size, time.time() - t0

if __name__ == '__main__':
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    os.makedirs(OUT, exist_ok=True)
    with get_context('spawn').Pool(jobs) as pool:
        for s, k, t in pool.imap_unordered(run_chunk, SCHEDULE):
            print(f"chunk {s:4d} (+{k}) done in {t:.0f}s", flush=True)
    recs = []
    for s, k in SCHEDULE: recs += pickle.load(open(f'{OUT}/chunk_{s:04d}.pkl', 'rb'))
    pickle.dump(recs, open('output/boot_all_edges.pkl', 'wb'))
    print(len(recs), 'resamples in output/boot_all_edges.pkl')

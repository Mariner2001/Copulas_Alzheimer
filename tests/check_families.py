"""Family selection for five pairs with a second package: VineCopula in R against pyvinecopulib.
Run from the root of the repository (needs Rscript, or the environment variable RSCRIPT):
    python tests/check_families.py"""
import os, subprocess, sys, tempfile; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, vinelib as V
PAIRS = [('Memory', 'FDG'), ('Memory', 'Amyloid'), ('PCC', 'Precuneus'), ('ExecFun', 'Memory'), ('Memory', 'Hippocampus')]
R = r'''suppressMessages(library(VineCopula)); a <- commandArgs(TRUE); U <- as.matrix(read.csv(a[1])); P <- read.csv(a[2])
for (i in seq_len(nrow(P))) { u <- U[, P$a[i]]; v <- U[, P$b[i]]
  b <- BiCopSelect(u, v, familyset = c(1, 2, 3, 4, 5, 6, 7, 9), selectioncrit = "BIC", presel = FALSE, rotations = TRUE)
  cat(P$a[i], P$b[i], tolower(sub(" .*", "", sub("Survival ", "", b$familyname))), sprintf("%.1f", b$BIC), "\n") }'''
U = V.pseudo(V.orient(pd.read_csv('data/adni_merged.csv')), np.random.default_rng(20240607)); T = pd.read_csv('output/family_bic.csv').query("analysis == 'pooled'").set_index('pair'); bad = 0
with tempfile.TemporaryDirectory() as d:
    pd.DataFrame(U, columns=V.LAB).to_csv(d + '/u.csv', index=False); pd.DataFrame(PAIRS, columns=['a', 'b']).to_csv(d + '/p.csv', index=False); open(d + '/s.R', 'w').write(R)
    out = subprocess.run([os.environ.get('RSCRIPT', 'Rscript'), d + '/s.R', d + '/u.csv', d + '/p.csv'], capture_output=True, text=True, check=True).stdout
for l in out.strip().split('\n'):
    a, b, f, bic = l.split(); r = T.loc[f'{a}-{b}']; g = r.full_comparison_returns.rstrip('0123456789') if r.full_comparison_returns not in ('bb1', 'bb7') else r.full_comparison_returns
    same = f == g and abs(float(bic) - r[g]) < 0.2; bad += not same; print(f'{a}-{b}: VineCopula {f} ({bic}), pyvinecopulib {g} ({r[g]:.1f})', 'same' if same else 'DIFFERENT')
print('pairs with a difference:', bad)

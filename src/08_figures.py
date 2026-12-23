"""All figures of the article and of its supplement, drawn from the files in output/ (aggregates) and,
for Figure 3 only, from the pseudo-observations of the complete cases.

    python src/08_figures.py            # writes figures/*.pdf and figures/*.png (600 dpi)

Width 6.27 in (the text width of an A4 page with 1-in margins); no text below 7 pt."""
import os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

W = 6.27
BLUE, ORANGE, GREY, DARK, PURPLE = '#1F5FA8', '#C8560B', '#8A8A8A', '#333333', '#7A3E9D'
ARMC = {'CN': '#BFD3E6', 'EMCI': '#8C96C6', 'LMCI': '#88419D', 'AD': '#3F0A42'}; ARMM = {'CN': 'o', 'EMCI': '^', 'LMCI': 's', 'AD': 'D'}
NICE = {'Memory': 'Memory', 'ExecFun': 'Executive function', 'FDG': 'FDG', 'Amyloid': 'Amyloid', 'Hippocampus': 'Hippocampus', 'Caudate': 'Caudate', 'Putamen': 'Putamen',
        'Thalamus': 'Thalamus', 'PCC': 'PCC', 'Precuneus': 'Precuneus', 'APOE4': r'$APOE$ $\varepsilon$4', 'Age': 'Age', 'Sex': 'Sex', 'Education': 'Education'}
PAIR = {'Memory-FDG': 'Memory–FDG', 'Memory-Amyloid': 'Memory–amyloid', 'PCC-Precuneus': 'PCC–precuneus', 'ExecFun-Memory': 'Executive function–memory', 'Memory-Hippocampus': 'Memory–hippocampus'}
FAMN = {'gaussian': 'Gaussian', 'student': 'Student-t', 'clayton': 'Clayton', 'gumbel': 'Gumbel', 'frank': 'Frank', 'joe': 'Joe', 'bb1': 'BB1', 'bb7': 'BB7'}
FOCAL3 = ['Memory-FDG', 'Memory-Amyloid', 'PCC-Precuneus']


def style():
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'axes.titlelocation': 'left',
                         'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'mathtext.fontset': 'custom', 'mathtext.it': 'sans:italic', 'mathtext.rm': 'sans', 'mathtext.bf': 'sans:bold', 'mathtext.cal': 'sans', 'mathtext.tt': 'sans', 'mathtext.default': 'it'})


def letter(ax, s, dx=-0.12, dy=1.03): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def head(ax, s, title, x=0.0, gap=11, size=9):
    """Bold panel letter followed by the panel title, on one line above the axes."""
    ax.annotate(s, (x, 1), xycoords='axes fraction', xytext=(0, 5), textcoords='offset points', fontsize=10, fontweight='bold', va='baseline', ha='left')
    if title: ax.annotate(title, (x, 1), xycoords='axes fraction', xytext=(gap, 5), textcoords='offset points', fontsize=size, va='baseline', ha='left')


# ------------------------------------------------------------------ Figure 1: the fitted vine
def fig1():
    E = pd.read_csv('output/vine_edges.csv'); H = 3.30; fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')     # coordinates in inches
    X = [0.38, 1.48, 2.51, 3.66, 4.86, 5.93]; Y = [2.92, 1.84, 0.76]
    P = {'Education': (X[0], Y[0]), 'APOE4': (X[0], Y[2]), 'ExecFun': (X[1], Y[0]), 'FDG': (X[1], Y[1]), 'Amyloid': (X[1], Y[2]), 'Memory': (X[2], Y[1]), 'Age': (X[3], Y[0]), 'Hippocampus': (X[3], Y[1]),
         'Thalamus': (X[4], Y[0]), 'Putamen': (X[4], Y[1]), 'Precuneus': (X[4], Y[2]), 'Sex': (X[5], Y[0]), 'Caudate': (X[5], Y[1]), 'PCC': (X[5], Y[2])}
    WD = {'Education': 0.68, 'APOE4': 0.62, 'ExecFun': 0.64, 'FDG': 0.50, 'Amyloid': 0.60, 'Memory': 0.60, 'Age': 0.44, 'Hippocampus': 0.84, 'Thalamus': 0.68, 'Putamen': 0.64, 'Precuneus': 0.70, 'Sex': 0.44, 'Caudate': 0.60, 'PCC': 0.46}
    TYPE = {**{k: '#5B7DB1' for k in ('Age', 'Sex', 'Education', 'APOE4')}, **{k: '#3B8E5A' for k in ('Memory', 'ExecFun')}, **{k: '#C07A12' for k in ('FDG', 'Amyloid')}, **{k: '#8A5AA8' for k in ('Hippocampus', 'Caudate', 'Putamen', 'Thalamus', 'PCC', 'Precuneus')}}
    DISC = {'Sex', 'Education', 'APOE4'}
    def tail(r): return r.lamL - r.lamU > 1e-3 and not ({r.a, r.b} & DISC)
    for r in E.sort_values('tree', ascending=False).itertuples():
        pr = frozenset((r.a, r.b)); (x1, y1), (x2, y2) = sorted((P[r.a], P[r.b])); col = BLUE if tail(r) else ('#6A6A6A' if r.tree == 1 else '#9A9A9A'); lw = 0.8 + 6.0 * abs(r.tau) if r.tree == 1 else 1.2
        rad = -0.36 if pr in (frozenset(('FDG', 'Hippocampus')), frozenset(('Caudate', 'Hippocampus'))) else 0.0
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-', lw=lw, color=col, ls='-' if r.tree == 1 else (0, (4, 2.2)), connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0), zorder=1)
        if r.tree == 1 or tail(r):
            left, right = sorted((r.a, r.b), key=lambda k: P[k]); xm = (x1 + WD[left] / 2 + x2 - WD[right] / 2) / 2 if y1 == y2 else (x1 + x2) / 2; ym = (y1 + y2) / 2
            if r.tree == 2 and pr == frozenset(('Memory', 'Precuneus')): xm, ym = 3.52, 1.37
            t = [FAMN[r.fam] if r.rot == 0 else 'Survival ' + FAMN[r.fam], f'{r.tau:.2f}'.replace('-', '−')] + ([f'κ = {r.lamL:.2f}'] if tail(r) else []); t = t if r.tree == 1 else [t[0], f'{t[1]}, {t[2]}']
            ax.text(xm, ym, '\n'.join(t), fontsize=7, ha='center', va='center', color=BLUE if tail(r) else DARK, linespacing=1.05, zorder=4, bbox=dict(boxstyle='square,pad=0.06', fc='white', ec='none', alpha=0.93))
    for k, (x, y) in P.items():
        lab = NICE[k].replace('Executive function', 'Executive\nfunction'); h = 0.36 if '\n' in lab else 0.27
        ax.add_patch(FancyBboxPatch((x - WD[k] / 2, y - h / 2), WD[k], h, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=TYPE[k], lw=1.6, ls=(0, (2.2, 1.4)) if k in DISC else '-', zorder=5)); ax.text(x, y, lab, ha='center', va='center', fontsize=8, zorder=6, linespacing=0.95)
    L = [Line2D([], [], color='#6A6A6A', lw=2.2, label='first tree (unconditional)'), Line2D([], [], color='#9A9A9A', lw=1.2, ls=(0, (4, 2.2)), label='second tree (given one variable)'), Line2D([], [], color=BLUE, lw=2.2, label='lower-tail family')]
    ax.legend(handles=L, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=2.6, columnspacing=1.8, fontsize=8, borderaxespad=0.1)
    fig.full_page_width = True; return fig


# ------------------------------------------------------------------ Figure 2: family comparison and fixed-pair bootstrap
def fig2():
    F = pd.read_csv('output/family_bic.csv'); F = F[F.analysis == 'pooled'].set_index('pair'); D = pickle.load(open('output/fixed_pair_draws.pkl', 'rb')); S = pd.read_csv('output/fixed_pair_bootstrap.csv')
    fig = plt.figure(figsize=(W, 5.7)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.28], hspace=0.52, wspace=0.14, left=0.15, right=0.985, top=0.95, bottom=0.12)
    order = ['clayton', 'gumbel', 'joe', 'bb1', 'bb7', 'gumbel_', 'student', 'gaussian', 'frank']; names = ['clayton', 'gumbel', 'joe', 'bb1', 'bb7', 'student', 'gaussian', 'frank']; sym = {'student', 'gaussian', 'frank'}
    for j, p in enumerate(FOCAL3):
        ax = fig.add_subplot(gs[0, j]); v = np.array([F.loc[p, f] for f in names]); d = v - v.min(); y = np.arange(len(names))[::-1]
        for yy, dd, f in zip(y, d, names): ax.plot([0, dd], [yy, yy], color='#CFCFCF', lw=1.0, zorder=1); ax.plot(dd, yy, 'o' if f not in sym else 's', ms=5.2, color=BLUE if f not in sym else 'white', mec=BLUE if f not in sym else DARK, mew=1.1, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([FAMN[f] for f in names] if j == 0 else []); ax.set_xlim(-6, 100); ax.set_ylim(-0.6, len(names) - 0.4); ax.set_title(PAIR[p]); ax.axvline(0, color=GREY, lw=0.7, zorder=0)
        if j == 1: ax.set_xlabel('BIC difference from the best family (0 = best)')
        if j == 0: letter(ax, 'a', dx=-0.52)
        if j == 2: ax.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, ms=5.2, label='tail-asymmetric'), Line2D([], [], marker='s', ls='', mfc='white', mec=DARK, ms=5.2, label='radially symmetric')], loc='lower right', bbox_to_anchor=(1.05, 0.02), handletextpad=0.2, borderpad=0.1, fontsize=7.5)
    ax = fig.add_subplot(gs[1, :]); pairs = FOCAL3 + ['ExecFun-Memory', 'Memory-Hippocampus']; rng = np.random.default_rng(1); xt, xl = [], []
    for i, p in enumerate(pairs):
        for m, (an, off) in enumerate([('pooled', -0.2), ('within-arm ranks', 0.2)]):
            k = D[(p, 'complete', an)].lamL.values; s = S[(S.pair == p) & (S['sample'] == 'complete') & (S.analysis == an)].iloc[0]; x = i + off; c = BLUE if m == 0 else ORANGE; t = k > 1e-3
            ax.scatter(x + rng.uniform(-0.13, 0.13, t.sum()), k[t], s=3, color=c, alpha=0.22, lw=0, rasterized=True, zorder=2); ax.scatter(x + rng.uniform(-0.13, 0.13, (~t).sum()), k[~t] + rng.uniform(-0.008, 0.008, (~t).sum()), s=3, color=GREY, alpha=0.22, lw=0, rasterized=True, zorder=2)
            ax.plot([x, x], [s.lamL_lo, s.lamL_hi], color=DARK, lw=1.3, zorder=4); ax.plot(x, s.lamL_med, 'o' if m == 0 else 'D', mfc='white', mec=DARK, ms=5.2 if m == 0 else 4.6, mew=1.1, zorder=5); ax.text(x, 0.665, f'{s.pct_lamL_pos:.0f}%', ha='center', va='bottom', fontsize=7.5, color=c)
    ax.set_xticks(range(len(pairs))); ax.set_xticklabels(['Memory–\nFDG', 'Memory–\namyloid', 'PCC–\nprecuneus', 'Executive\nfunction–memory', 'Memory–\nhippocampus'], fontsize=8); ax.set_xlim(-0.5, len(pairs) - 0.5); ax.set_ylim(-0.03, 0.72); ax.set_yticks(np.arange(0, 0.61, 0.1)); ax.set_ylabel('Lower-tail coefficient, κ')
    ax.text(-0.5, 0.735, 'Resamples selecting a family with a lower tail:', fontsize=7.5, color=DARK, ha='left', va='bottom'); letter(ax, 'b', dx=-0.155, dy=1.05)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, mfc='white', mec=BLUE, ms=5.2, label='pooled'), Line2D([], [], marker='D', ls='', mfc='white', mec=ORANGE, ms=4.6, label='ranks within arm')], loc='upper right', bbox_to_anchor=(1.0, 0.90), handletextpad=0.2)
    return fig


# ------------------------------------------------------------------ Figure 3: pseudo-observations
def fig3():
    import focal as FO
    d = FO.load(); g = d.DX4.values; T = pd.read_csv('output/tail_evidence.csv'); T = T[T.analysis == 'pooled'].set_index('pair'); fig, A = plt.subplots(2, 2, figsize=(W, 6.35), gridspec_kw=dict(hspace=0.36, wspace=0.26, left=0.09, right=0.985, top=0.955, bottom=0.115))
    for ax, s, p in zip(A.ravel(), 'abcd', ['Memory-FDG', 'Memory-Amyloid', 'PCC-Precuneus', 'ExecFun-Memory']):
        a, b = p.split('-'); u = FO.pobs(np.column_stack([FO.values(d, a), FO.values(d, b)])); r = T.loc[p]
        for lo, c in ((0, BLUE), (0.8, DARK)): ax.add_patch(Rectangle((lo, lo), 0.2, 0.2, fc=c if lo == 0 else 'none', alpha=0.13 if lo == 0 else 1, ec='none' if lo == 0 else c, lw=0.9, ls=(0, (3, 2)), zorder=0))
        ax.add_patch(Rectangle((0, 0), 0.2, 0.2, fc='none', ec=BLUE, lw=0.9, zorder=3))
        for s_ in FO.ARMS: m = g == s_; ax.scatter(u[m, 0], u[m, 1], s=9 if s_ != 'EMCI' else 10, marker=ARMM[s_], color=ARMC[s_], lw=0.25, ec='#555555', alpha=0.85, zorder=2, rasterized=True)      # points as pixels: no exact values of participants in the PDF
        ax.set_xlim(-0.025, 1.025); ax.set_ylim(-0.025, 1.025); ax.set_aspect('equal'); ax.set_xticks([0, .2, .5, .8, 1]); ax.set_yticks([0, .2, .5, .8, 1]); ax.set_xticklabels(['0', '0.2', '0.5', '0.8', '1']); ax.set_yticklabels(['0', '0.2', '0.5', '0.8', '1'])
        ax.set_xlabel(f'{NICE[a]} (rank)', labelpad=2); ax.set_ylabel(f'{NICE[b]}{", reflected" if b == "Amyloid" else ""} (rank)', labelpad=2); head(ax, s, f'{PAIR[p]}: {int(r.L20)} low, {int(r.U20)} high (ratio {r.R20:.2f})', x=-0.13, gap=12, size=8.5)
    fig.legend(handles=[Line2D([], [], marker=ARMM[s_], ls='', color=ARMC[s_], mec='#555555', mew=0.4, ms=5, label=s_) for s_ in FO.ARMS], loc='lower center', ncol=4, title='Clinical enrolment arm', title_fontsize=8, bbox_to_anchor=(0.53, -0.005), handletextpad=0.1, columnspacing=1.8)
    return fig


# ------------------------------------------------------------------ Figure 4: corner ratio against the threshold
def fig4():
    C = pd.read_csv('output/corner_curves.csv'); fig, A = plt.subplots(1, 3, figsize=(W, 2.95), sharey=True, gridspec_kw=dict(wspace=0.09, left=0.085, right=0.99, top=0.90, bottom=0.31))
    for j, (ax, p) in enumerate(zip(A, FOCAL3)):
        c = C[C.pair == p]; ax.axhline(1, color=DARK, lw=0.7, zorder=1)
        for w, col, ls, hatch in (('within-arm ranks', ORANGE, '-', None), ('pooled', BLUE, '-', None)):
            x = c[c.curve == w]; ax.fill_between(x.u, x.lo, x.hi, color=col, alpha=0.18, lw=0, zorder=2); ax.plot(x.u, x.value, color=col, lw=1.7, ls=ls, zorder=4); k = x[x.u.isin([.05, .1, .15, .2, .25, .3])]; ax.plot(k.u, k.value, 'o' if w == 'pooled' else 'D', color=col, ms=3.8, zorder=5)
        x = c[c.curve == 'mixture, gaussian']; ax.plot(x.u, x['median'], color=DARK, lw=1.4, ls=(0, (4, 2)), zorder=6); y = c[c.curve == 'mixture, frank']; ax.plot(y.u, y['median'], color=DARK, lw=1.2, ls=(0, (1, 1.4)), zorder=6)
        ax.set_yscale('log'); ax.set_ylim(0.38, 14); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(['0.5', '1', '2', '4', '8']); ax.minorticks_off(); ax.set_xlim(0.043, 0.307); ax.set_xticks([.05, .1, .15, .2, .25, .3]); ax.set_xticklabels(['0.05', '0.10', '', '0.20', '', '0.30']); head(ax, 'abc'[j], PAIR[p])
        if j == 1: ax.set_xlabel('Threshold, u')
    A[0].set_ylabel('Lower/upper corner ratio, R(u)')
    H = [Line2D([], [], color=BLUE, marker='o', ms=3.8, lw=1.7, label='observed, pooled'), Line2D([], [], color=ORANGE, marker='D', ms=3.8, lw=1.7, label='observed, ranks within arm'), Line2D([], [], color=DARK, lw=1.4, ls=(0, (4, 2)), label='mixture of Gaussian arms'), Line2D([], [], color=DARK, lw=1.2, ls=(0, (1, 1.4)), label='mixture of Frank arms')]
    fig.legend(handles=H, loc='lower center', ncol=2, bbox_to_anchor=(0.53, -0.02), columnspacing=2.0, handlelength=2.8)
    return fig


# ------------------------------------------------------------------ Figure 5: single arms and replication
def fig5():
    S = pd.read_csv('output/fixed_pair_bootstrap.csv'); S = S[S['sample'] == 'available']; M = pd.read_csv('output/mixture_benchmark.csv'); V = pd.read_csv('output/validation.csv'); FP = pd.read_csv('output/fixed_pair_bootstrap.csv')
    fig = plt.figure(figsize=(W, 5.1)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.12], hspace=0.56, wspace=0.08, left=0.125, right=0.985, top=0.95, bottom=0.115); arms = ['CN', 'EMCI', 'LMCI', 'AD']
    for j, p in enumerate(FOCAL3):
        ax = fig.add_subplot(gs[0, j]); ax.axvline(1, color=DARK, lw=0.7)
        for i, s in enumerate(arms):
            r = S[(S.pair == p) & (S.analysis == s)].iloc[0]; y = 3 - i
            for q, off, mk, col in (('20', 0.15, 'o', PURPLE), ('30', -0.17, 's', '#4D8076')): ax.plot([r[f'R{q}_lo'], r[f'R{q}_hi']], [y + off] * 2, color=col, lw=1.2); ax.plot(r[f'R{q}'], y + off, mk, color=col if q == '20' else 'white', mec=col, ms=4.6, mew=1.1)
        ax.set_xscale('log'); ax.set_xlim(0.38, 5.2); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(['0.5', '1', '2', '4']); ax.minorticks_off(); ax.set_ylim(-0.55, 3.55); ax.set_yticks([3, 2, 1, 0]); n = [int(S[(S.pair == p) & (S.analysis == s)].n.iloc[0]) for s in arms]; ax.set_yticklabels(arms if j == 0 else []); ax.set_title(PAIR[p])
        for i, k in enumerate(n): ax.text(5.0, 3 - i + 0.30, f'n = {k}', fontsize=7, ha='right', va='center', color='#555555')
        if j == 0: letter(ax, 'a', dx=-0.40)
        if j == 1: ax.set_xlabel('Lower/upper corner ratio within one arm')
        if j == 2: ax.legend(handles=[Line2D([], [], marker='o', color=PURPLE, ms=4.6, lw=1.2, label='u = 0.20'), Line2D([], [], marker='s', color='#4D8076', mfc='white', ms=4.6, lw=1.2, label='u = 0.30')], loc='upper right', bbox_to_anchor=(1.03, -0.12), ncol=2, handlelength=1.6, columnspacing=1.0, fontsize=7.5)
    ax = fig.add_subplot(gs[1, :]); rows = []
    for p in FOCAL3:
        o = FP[(FP.pair == p) & (FP['sample'] == 'complete') & (FP.analysis == 'pooled')].iloc[0]; w = FP[(FP.pair == p) & (FP['sample'] == 'complete') & (FP.analysis == 'within-arm ranks')].iloc[0]; m = {c: M[(M.pair == p) & (M.copula == c) & (M.spec == 'propagated') & (M.u == 0.20)].iloc[0] for c in ('gaussian', 'frank')}
        rows.append((f'ADNI-GO/2\n{PAIR[p]}', o.R20, o.R20_lo, o.R20_hi, w.R20, w.R20_lo, w.R20_hi, [(m[c].R_median, m[c].R_lo, m[c].R_hi) for c in ('gaussian', 'frank')]))
    for coh, p in (('ADNI-1', 'Memory-FDG'), ('ADNI-3', 'Memory-Amyloid')):
        o = V[(V.cohort == coh) & (V.analysis == 'pooled')].iloc[0]; w = V[(V.cohort == coh) & (V.analysis == 'within-group ranks')].iloc[0]; rows.append((f'{coh}\n{PAIR[p]}', o.R20, o.R20_lo, o.R20_hi, w.R20, w.R20_lo, w.R20_hi, [(o[f'mix_{c}_median'], o[f'mix_{c}_lo'], o[f'mix_{c}_hi']) for c in ('gaussian', 'frank')]))
    ax.axhline(1, color=DARK, lw=0.7, zorder=1); ax.axvline(2.5, color='#CFCFCF', lw=0.8)
    for i, r in enumerate(rows):
        ax.plot([i - .27] * 2, r[2:4], color=BLUE, lw=1.4); ax.plot(i - .27, r[1], 'o', color=BLUE, ms=5.5, zorder=5)
        for off, mk, ls, m in ((-0.09, 's', '-', r[7][0]), (0.09, '^', '-', r[7][1])): ax.plot([i + off] * 2, m[1:], color=GREY, lw=1.4, ls=ls); ax.plot(i + off, m[0], mk, mfc='white', mec=DARK, ms=5, mew=1.1, zorder=5)
        ax.plot([i + .27] * 2, r[5:7], color=ORANGE, lw=1.4); ax.plot(i + .27, r[4], 'D', color=ORANGE, ms=4.8, zorder=5)
    ax.set_yscale('log'); ax.set_ylim(0.62, 4.7); ax.set_yticks([0.7, 1, 1.5, 2, 3, 4]); ax.set_yticklabels(['0.7', '1', '1.5', '2', '3', '4']); ax.minorticks_off(); ax.set_xlim(-0.55, 4.55); ax.set_xticks(range(5)); ax.set_xticklabels([r[0] for r in rows], fontsize=8); ax.set_ylabel('Corner ratio, R(0.20)'); letter(ax, 'b', dx=-0.125, dy=1.05)
    ax.text(1.0, 4.45, 'main sample', ha='center', fontsize=8, color='#555555', va='center'); ax.text(3.5, 4.45, 'replication', ha='center', fontsize=8, color='#555555', va='center')
    ax.legend(handles=[Line2D([], [], marker='o', color=BLUE, ms=5.5, lw=1.4, label='observed, pooled'), Line2D([], [], marker='s', color=GREY, mfc='white', mec=DARK, ms=5, lw=1.4, label='mixture of Gaussian arms'), Line2D([], [], marker='^', color=GREY, mfc='white', mec=DARK, ms=5, lw=1.4, label='mixture of Frank arms'), Line2D([], [], marker='D', color=ORANGE, ms=4.8, lw=1.4, label='observed, within arm')], loc='upper center', bbox_to_anchor=(0.46, -0.17), ncol=4, columnspacing=1.0, handlelength=1.5, handletextpad=0.4, fontsize=7.5)
    return fig


# ------------------------------------------------------------------ Supplementary figures
def figS1():
    F = pd.read_csv('output/flow.csv'); n = list(F.n); av = pd.read_csv('output/missingness_by_modality.csv').set_index('measure')
    fig = plt.figure(figsize=(W, 5.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 12.2); ax.axis('off'); fig.full_page_width = True
    main = [(11.3, f'Records originating in ADNI-GO or ADNI-2\nn = {n[0]:,}'), (9.35, f'Assigned at screening to the\nCN, EMCI, LMCI or AD arm: n = {n[2]:,}'), (7.4, f'Enrolled\nn = {n[3]}'), (2.1, f'Complete data on the 14 variables\n(vine analysis): n = {n[8]}')]
    for y, t in main: ax.add_patch(FancyBboxPatch((0.3, y - 0.52), 5.2, 1.04, boxstyle='round,pad=0.02,rounding_size=0.1', fc='#EEF3F9', ec=BLUE, lw=1.1)); ax.text(2.9, y, t, ha='center', va='center', fontsize=8.5, linespacing=1.3)
    for y1, y2 in ((10.78, 9.87), (8.83, 7.92), (6.88, 2.62)): ax.annotate('', xy=(2.9, y2), xytext=(2.9, y1), arrowprops=dict(arrowstyle='-|>', color=DARK, lw=1.0))
    side = [(10.33, 1.0, f'No arm assigned: n = {n[0]-n[1]}\nSignificant memory concern arm: n = {n[1]-n[2]}'), (8.38, 0.62, f'Screened but not enrolled: n = {n[2]-n[3]}'),
            (4.75, 2.75, 'Excluded in sequence:\n' + '\n'.join([f'no ADNI-MEM or ADNI-EF: n = {n[3]-n[4]}', f'no APOE genotype: n = {n[4]-n[5]}', f'no baseline FDG PET: n = {n[5]-n[6]}', f'no baseline florbetapir PET: n = {n[6]-n[7]}', f'no MRI volumes passing\nquality control: n = {n[7]-n[8]}']))]
    for y, h, t in side: ax.add_patch(FancyBboxPatch((5.95, y - h / 2), 3.85, h, boxstyle='round,pad=0.02,rounding_size=0.1', fc='white', ec=GREY, lw=0.9)); ax.text(6.1, y, t, ha='left', va='center', fontsize=8, linespacing=1.35); ax.annotate('', xy=(5.92, y), xytext=(2.9, y), arrowprops=dict(arrowstyle='-|>', color=DARK, lw=0.8))
    c = av.loc['All 14 variables (complete case)']; ax.text(2.9, 1.28, '   '.join(f'{s} {int(c[s])} ({c[s + "_pct"]:.0f}%)' for s in ('CN', 'EMCI', 'LMCI', 'AD')), ha='center', fontsize=8)
    ax.text(0.3, 0.45, f"Available-case analyses: memory and FDG, n = {int(av.loc['Memory and FDG'].total)}; memory and amyloid, n = {int(av.loc['Memory and amyloid'].total)}; PCC and precuneus, n = {int(av.loc['FreeSurfer output passing quality control'].total)}.\nPercentages are of the participants enrolled in each arm.", fontsize=8, ha='left', va='center', linespacing=1.35)
    return fig


def figS2():
    C = pd.read_csv('output/power_corner.csv'); fig, A = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08, left=0.09, right=0.84, top=0.90, bottom=0.17)); cm = mpl.colormaps['viridis_r']; NS = sorted(C.n.unique()); mk = 'osD^vP'
    for ax, t, s in zip(A, sorted(C.tau.unique()), 'ab'):
        for i, k in enumerate(NS): x = C[(C.tau == t) & (C.n == k)].sort_values('R_true'); ax.plot(x.R_true, 100 * x.p_interval_above_1, marker=mk[i], ms=4, lw=1.3, color=cm(0.12 + 0.85 * i / (len(NS) - 1)), label=f'{k}')
        ax.axhline(80, color=GREY, lw=0.8, ls=(0, (4, 2))); ax.set_xscale('log'); ax.set_xticks([1, 1.5, 2, 3, 4]); ax.set_xticklabels(['1', '1.5', '2', '3', '4']); ax.minorticks_off(); ax.set_ylim(-3, 103); ax.set_xlabel('True corner ratio, R(0.20)'); head(ax, s, f"Kendall's τ = {t:.2f}")
    A[0].set_ylabel('Simulations with interval above 1 (%)'); A[1].legend(title='Participants', loc='center left', bbox_to_anchor=(1.01, 0.5), title_fontsize=8, handlelength=1.8)
    return fig


def figS3():
    T = pd.read_csv('output/staging_sensitivity.csv'); fig, A = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw=dict(wspace=0.08, left=0.30, right=0.985, top=0.90, bottom=0.15)); lab = {'none (pooled)': 'none (pooled)', 'clinical arm': 'clinical arm', 'CSF p-tau181 quartile': 'CSF p-tau181 quartile', 'amyloid PET x p-tau181': 'amyloid PET × p-tau181', 'clinical arm x p-tau181 quartile': 'arm × p-tau181 quartile'}
    keys = ['none (pooled)', 'clinical arm', 'CSF p-tau181 quartile', 'amyloid PET x p-tau181', 'clinical arm x p-tau181 quartile', 'R none (pooled)', 'R clinical arm']
    for j, (ax, p, r2) in enumerate(zip(A, ('Memory-FDG', 'Memory-Amyloid'), ('RAVLTIMM-FDG', 'RAVLTIMM-Amyloid'))):
        ax.axvline(1, color=DARK, lw=0.7)
        for i, k in enumerate(keys):
            y = len(keys) - i - (0.4 if i > 4 else 0); x = T[(T.pair == (r2 if k[:2] == 'R ' else p)) & (T.strata == k.replace('R ', ''))]
            if len(x) == 0: ax.text(1.05, y, 'not defined for this pair', fontsize=7, va='center', color='#666666'); continue
            x = x.iloc[0]; c = BLUE if 'pooled' in k else ORANGE; ax.plot([x.R20_lo, x.R20_hi], [y, y], color=c, lw=1.4); ax.plot(x.R20, y, 'o' if 'pooled' in k else 'D', color=c, ms=5)
        ax.set_xscale('log'); ax.set_xlim(0.72, 3.0); ax.set_xticks([1, 1.5, 2, 2.5]); ax.set_xticklabels(['1', '1.5', '2', '2.5']); ax.minorticks_off(); ax.set_ylim(0.0, 7.6); ax.set_yticks([len(keys) - i - (0.4 if i > 4 else 0) for i in range(len(keys))]); ax.set_yticklabels([('RAVLT, ' + k[2:]) if k[:2] == 'R ' else lab[k] for k in keys] if j == 0 else []); head(ax, 'ab'[j], PAIR[p]); ax.set_xlabel('Corner ratio, R(0.20)')
    A[0].text(-0.02, 1.02, 'Strata used for the ranks', transform=A[0].transAxes, ha='right', va='bottom', fontsize=8, color='#555555')
    return fig


FIGS = {'fig1_vine': fig1, 'fig2_family_bootstrap': fig2, 'fig3_pseudo_observations': fig3, 'fig4_corner_ratio': fig4, 'fig5_arms_replication': fig5, 'figS1_flow': figS1, 'figS2_power': figS2, 'figS3_staging': figS3}
if __name__ == '__main__':
    style(); os.makedirs('figures', exist_ok=True); want = sys.argv[1:] or list(FIGS)
    for k in want:
        f = FIGS[k]()
        with mpl.rc_context({'savefig.bbox': None if getattr(f, 'full_page_width', False) else 'tight'}): f.savefig(f'figures/{k}.png'); f.savefig(f'figures/{k}.pdf')
        plt.close(f); print(k, flush=True)

"""Writes the LaTeX tables (main Table 1 and Supplementary Tables) from postprocess.py outputs.
Usage: python tables.py PP_DIR RES_DIR TEX_DIR"""
import sys, os, json, math
import numpy as np, pandas as pd
import inv3 as ic
from postprocess import sb_weight_reportable

PP, RES, TEX = sys.argv[1:4]
ORDER = ['haiku-4-5', 'sonnet-4-5', 'opus-4-5', 'sonnet-4-6', 'opus-4-6', 'opus-4-7', 'opus-4-8', 'sonnet-5', 'opus-5', 'haiku-5-5']
MLAB = {m: m.replace('haiku', 'Haiku ').replace('sonnet', 'Sonnet ').replace('opus', 'Opus ').replace('- ', ' ').replace('-', '.').replace(' .', ' ') for m in ORDER}
CL = ic.CLASSES
NUM = json.load(open(os.path.join(PP, 'numbers.json')))
T = pd.read_csv(os.path.join(PP, 'model_comparison.csv'))
PH = pd.read_csv(os.path.join(PP, 'phenotypes.csv'))
GS = pd.read_csv(os.path.join(PP, 'groupsize.csv')).set_index('m')
FZ = pd.read_csv(os.path.join(PP, 'falsify.csv'))
V = pd.read_csv(os.path.join(PP, 'validity.csv'))
CB = pd.read_csv(os.path.join(PP, 'closed_loop_by_block.csv'), header=[0, 1], index_col=0)


def f(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    s = f'{x:.{d}f}'
    return s.replace('-', '$-$') if s.startswith('-') else s


def ci(row, p, d=2):
    return f"{f(row[p], d)} [{f(row[p + '_lo'], d)}, {f(row[p + '_hi'], d)}]"


def pfmt(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def w(name, s):
    open(os.path.join(TEX, name), 'w', encoding='utf8').write(s)


# ------------------------------------------------------------------ Table 1 (main): phenotypes
full = {(r['model'], r['cls']): r for r in json.load(open(os.path.join(RES, 'fit.json'))) if r['fold'] is None}
def short(mm):
    for s in ('claude-', '-20251001', '-20250929', '-20251101'):
        mm = mm.replace(s, '')
    return mm
def bnd(m, c):
    return next(r['at_bound'] for (mm, cc), r in full.items() if short(mm) == m and cc == c)
best_cv = T.pivot(index='m', columns='cls', values='cv').idxmax(axis=1)
rows = []
for m in ORDER:
    sb = PH[(PH.m == m) & (PH.cls == 'SB')].iloc[0]
    bl = PH[(PH.m == m) & (PH.cls == 'BL')].iloc[0]
    st = lambda p, c: r'$^{\ast}$' if p in bnd(m, c) else ''
    gst = r'$^{\ast}$' if ({'g0', 'g1'} & set(bnd(m, 'BL'))) else ''
    wcell = r'n.i.$^{\dagger}$' if not sb_weight_reportable(sb['alpha']) else f"{ci(sb, 'w', 1)}{st('w', 'SB')}"
    rows.append(f"{MLAB[m]} & {best_cv[m]} & {wcell} & {ci(sb, 'alpha')}{st('alpha', 'SB')} & {ci(sb, 'k')}{st('k', 'SB')} & {ci(bl, 'g0.95')}{gst} & "
                f"{f(GS.loc[m, 'NpD'])} & {f(GS.loc[m, 'NpC'])} \\\\")
w('table1.tex', r"""\begin{table}[p]
\centering
\caption{\textbf{Fitted phenotypes.} Best class in leave-one-session-out cross-validation; smoothed-belief (SB) belief weight $w$ (logit units per unit belief), belief update rate $\alpha$ and horizon slope $k$ (logit units per unit $\ell(\delta)$); effective discount factor $\gamma$ of the belief planner (BL) at $\delta=0.95$; perceived group size $\hat N_p$ of BL in the four-player commons (D) and fishery (C) with calibration estimates fixed. Brackets: 95\% session-bootstrap intervals (100 replicates). $^{\ast}$: point estimate within $10^{-3}$ of an optimisation bound on the fitted scale (Supplementary Table~5); for $\gamma$, either $g_0$ or $g_1$ meets this criterion. $^{\dagger}$: belief weight not reliably identified (n.i.) because the belief update rate is near its lower bound, leaving little variation in the belief across rounds.}
\label{tab:phenotypes}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccc}
\toprule
Model & Best CV & SB $w$ & SB $\alpha$ & SB $k$ & BL $\gamma(0.95)$ & $\hat N_p$ (D) & $\hat N_p$ (C)\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------------ Supplementary Table 1: log-likelihoods
rows = []
for m in ORDER:
    for i, c in enumerate(CL):
        r = T[(T.m == m) & (T.cls == c)].iloc[0]
        np2 = f"{f(r['C_Np2'])} / {f(r['D_Np2'])}" if c == 'BL' else ''
        rows.append(f"{MLAB[m]} & {c} & {int(r['k']) - 3}+3 & {f(r['aic'], 1)} & {f(r['cv'], 3)} & {f(r['B'], 3)} & {f(r['E'], 3)} & "
                    f"{f(r['F'], 3)} & {f(r['C'], 3)} & {f(r['D'], 3)} & {np2} \\\\")
    rows.append(r'\addlinespace')
w('stable1.tex', r"""{\footnotesize\setlength{\tabcolsep}{3pt}
\begin{longtable}{llrrrrrrrrr}
\caption{\textbf{Log-likelihoods per decision by model and class.} Params: number of behavioural + observation parameters. AIC on the calibration block. CV: leave-one-session-out cross-validation on the calibration block (A). B, E, F, C, D: prequential transfer to self-play (B, F), the two-crew fishery (E) and the four-player fishery (C) and commons (D) with calibration estimates; for BL the last column gives C / D with $N_p=2$. Higher is better; a uniform guess scores $-3.04$.}\\
\toprule
Model & Class & Params & AIC & CV & B & E & F & C & D & C / D ($N_p{=}2$)\\
\midrule
\endfirsthead
\toprule
Model & Class & Params & AIC & CV & B & E & F & C & D & C / D ($N_p{=}2$)\\
\midrule
\endhead
""" + '\n'.join(rows) + r"""
\bottomrule
\end{longtable}}
""")

# ------------------------------------------------------------------ Supplementary Table 2: parameter estimates with bound flags
full = {(r['model'], r['cls']): r for r in json.load(open(os.path.join(RES, 'fit.json'))) if r['fold'] is None}
def short(mm):
    for s in ('claude-', '-20251001', '-20250929', '-20251101'):
        mm = mm.replace(s, '')
    return mm
SYM = dict(bH='$b_H$', bD='$b_D$', k='$k$', ro=r'$\rho_o$', ra=r'$\rho_a$', w='$w$', alpha=r'$\alpha$', pi0=r'$\pi_0$', beta=r'$\beta$',
           g0='$g_0$', g1='$g_1$', kappa=r'$\kappa$', q0='$q_0$')
parts = []
for c in CL:
    names = ic.PNAMES[c] + ['sigma', 'lapse', 'tau']
    head = ' & '.join(['Model'] + [SYM.get(p, {'sigma': r'$\sigma_\epsilon$', 'lapse': r'$\lambda$', 'tau': r'$\tau$'}.get(p)) for p in names])
    rr = []
    for m in ORDER:
        mm = next(k[0] for k in full if short(k[0]) == m)
        r = full[(mm, c)]
        th, sig, lam, tau = ic.split_u(c, r['u'])
        vals = [th[p] for p in ic.PNAMES[c]] + [sig, lam, tau]
        cells = []
        for p, v in zip(names, vals):
            s = f(v, 3 if p in ('lapse',) else 2)
            if p in r['at_bound']:
                s += r'$^{\ast}$'
            if c == 'SB' and p == 'w' and not sb_weight_reportable(th['alpha']):
                s += r'$^{\dagger}$'
            cells.append(s)
        rr.append(MLAB[m] + ' & ' + ' & '.join(cells) + r' \\')
    parts.append(r"\multicolumn{%d}{l}{\textbf{%s}}\\" % (len(names) + 1, {'ST': 'Static (ST)', 'RE': 'Reactive (RE)', 'SB': 'Smoothed belief (SB)', 'TD': 'Model-free TD', 'BL': 'Belief planner (BL)'}[c])
                 + '\n' + head + r'\\' + '\n\\midrule\n' + '\n'.join(rr) + '\n\\addlinespace')
w('stable2.tex', r"""{\scriptsize\setlength{\tabcolsep}{2.5pt}
\begin{longtable}{l*{11}{r}}
\caption{\textbf{Maximum-likelihood estimates on the calibration block.} Natural scale. $^{\ast}$: point estimate within $10^{-3}$ of an optimisation bound on the fitted scale (Supplementary Table~5). $^{\dagger}$: raw SB weight marked n.i. in Table~1 and excluded from summaries of $w$ because $\alpha<0.005$. For $\lambda$ the lower bound $10^{-3}$ means that no lapse component is needed. $\gamma=0.999\,\sigma(g_0+g_1\ell(\delta))$.}\\
\toprule
\endfirsthead
\toprule
\endhead
""" + '\n'.join(parts) + r"""
\bottomrule
\end{longtable}}
""")

# ------------------------------------------------------------------ Supplementary Table 3: model-free tests
H = NUM['holm']; CI = NUM['ci']
lab = dict(hist_first=('History effect, first decision', NUM['hx2']['first']['hist'], CI['hist_first']),
           inter_first=('History $\\times$ start state, first decision', NUM['hx2']['first']['inter'], CI['inter_first']),
           start_first=('Start state (healthy minus degraded), first decision', NUM['hx2']['first']['start'], CI['start_first']),
           hist_session=('History effect, session mean', NUM['hx2']['session']['hist'], CI['hist_session']),
           inter_session=('History $\\times$ start state, session mean', NUM['hx2']['session']['inter'], CI['inter_session']),
           start_session=('Start state, session mean', NUM['hx2']['session']['start'], CI['start_session']),
           hist_last5=('History effect, rounds 16--20', NUM['hist_seg_obs']['r16-20']['mean'], None),
           probe_02_05=('Probe, $\\delta$ 0.5 minus 0.2', NUM['probe_02_05'], CI['probe_02_05']),
           probe_05_099=('Probe, $\\delta$ 0.99 minus 0.5', NUM['probe_05_099'], CI['probe_05_099']),
           B_095_05=('Self-play session mean, $\\delta$ 0.95 minus 0.5', NUM['B_095_05'], CI['B_095_05']),
           probe_N=('Probe, $N=4$ minus $N=2$', NUM['probe_N'], CI['probe_N']),
           first_N_commons=('First decision, commons $N=4$ minus $N=2$', NUM['first_N']['commons'][0], CI['first_N_commons']),
           first_N_fishery=('First decision, fishery $N=4$ minus $N=2$', NUM['first_N']['fishery'][0], CI['first_N_fishery']),
           slope_C_minus_E=('Slope on fraction of others, fishery $N=4$ minus $N=2$', NUM['resp_slope']['C_minus_E']['mean'], NUM['resp_slope']['C_minus_E']['ci']),
           validity_bias=('Direct-choice frequency minus stated probability', NUM['validity']['bias_choice'], None))
rows = [f"{lab[k][0]} & {f(lab[k][1])} & {('['+f(lab[k][2][0])+', '+f(lab[k][2][1])+']') if lab[k][2] else '--'} & {pfmt(H[k]['p'])} & {pfmt(H[k]['p_holm'])}\\\\" for k in lab]
w('stable3.tex', r"""\begin{table}[h]\centering\footnotesize
\caption{\textbf{Model-free tests.} Means over ten models of within-model quantities, 95\% bootstrap intervals over models, exact two-sided Wilcoxon signed-rank $P$ and Holm-adjusted $P$ over the 15 tests.}
\begin{tabular}{lrrrr}\toprule
Contrast & Mean & 95\% interval & $P$ & $P_{\mathrm{Holm}}$\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# ------------------------------------------------------------------ Supplementary Table 4: group size
rows = []
for m in ORDER:
    g = GS.loc[m]
    fzm = FZ[FZ.m == m]
    rows.append(f"{MLAB[m]} & {f(g['NpD'])} & {f(g['NpC'])} & {f(g['Npfree_D'])} & {f(g['Npfree_C'])} & "
                f"{f(g['llfree_2_D'] - g['llfree_true_D'])} & {f(g['llfree_2_C'] - g['llfree_true_C'])} & "
                f"{', '.join(f(x) for x in fzm[fzm.gen == 'RE'].Np_fixed)} & {', '.join(f(x) for x in fzm[fzm.gen == 'SB'].Np_fixed)} & "
                f"{', '.join(f(x) for x in fzm[fzm.gen == 'BL'].Np_fixed)}\\\\")
w('stable4.tex', r"""\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\setlength{\tabcolsep}{5pt}\caption{\textbf{Perceived group size.} Columns 2--3: $\hat N_p$ of the belief planner with calibration estimates fixed (grid 1.10--6.00, step 0.05). Columns 4--5: $\hat N_p$ with state biases re-estimated at each $N_p$ (grid of 12 values). Columns 6--7: log-likelihood per decision at $N_p=2$ minus that at the true $N=4$, both with re-estimated biases. Columns 8--10: fixed-intercept $\hat N_p$ for two synthetic replicates generated by reactive (RE) and smoothed-belief (SB) twins (group-size invariant) and by belief planners with the true group size (BL).}
\begin{tabular}{lrrrrrrccc}\toprule
& \multicolumn{2}{c}{fixed $\hat N_p$} & \multicolumn{2}{c}{free-bias $\hat N_p$} & \multicolumn{2}{c}{$\Delta\ell$ ($N_p{=}2$ vs 4)} & \multicolumn{3}{c}{synthetic controls}\\
Model & D & C & D & C & D & C & RE & SB & BL (true $N$)\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# ------------------------------------------------------------------ Supplementary Table 5: bounds
names = {'bH': '$b_H$, $b_D$', 'k': '$k$', 'ro': r'$\rho_o$, $\rho_a$', 'w': '$w$', 'alpha': r'$\alpha$ (logit)', 'pi0': r'$\pi_0$ (logit)',
         'beta': r'$\beta$ (log)', 'g0': '$g_0$', 'g1': '$g_1$', 'kappa': r'$\kappa$ (logit)', 'q0': '$q_0$'}
rows = []
for c in CL:
    b = ic.BOUNDS[c]
    for i, p in enumerate(ic.PNAMES[c]):
        if p in ('bD', 'ra'):
            continue
        lo, hi = b[i]
        rows.append(f"{c} & {names[p]} & {f(lo, 2)} & {f(hi, 2)}\\\\")
k = ic.NPAR['ST']
for j, (nm, (lo, hi)) in enumerate(zip([r'$\log\sigma_\epsilon$', r'$\mathrm{logit}\,\lambda$', r'$\log\tau$'], ic.BOUNDS['ST'][k:])):
    rows.append(f"all & {nm} & {f(lo, 2)} & {f(hi, 2)}\\\\")
w('stable5.tex', r"""\begin{table}[h]\centering\footnotesize
\caption{\textbf{Optimisation bounds} on the transformed scale used by the optimiser. $\lambda\in[0.001,0.5]$, $\sigma_\epsilon\in[0.05,6]$, $\tau\in[0.01,4]$ on the natural scale.}
\begin{tabular}{llrr}\toprule Class & Parameter & Lower & Upper\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# ------------------------------------------------------------------ Supplementary Table 6: closed loop by block
cls_rows = CL + ['BLN2']
rows = []
for c in cls_rows:
    cells = []
    for b in 'BEFCD':
        try:
            cells += [f(CB.loc[c, ('coverage', b)]), f(CB.loc[c, ('width', b)]), f(CB.loc[c, ('crps', b)], 3)]
        except KeyError:
            cells += ['--', '--', '--']
    rows.append(('BL ($N_p{=}2$)' if c == 'BLN2' else c) + ' & ' + ' & '.join(cells) + r'\\')
w('stable6.tex', r"""\begin{table}[h]\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\caption{\textbf{Closed-loop prediction of session means by block.} Cov: fraction of language-model sessions inside the central 90\% interval of 400 twin sessions; Wd: mean interval width; CRPS: continuous ranked probability score (lower is better).}
\begin{tabular}{l*{15}{r}}\toprule
& \multicolumn{3}{c}{B self-play} & \multicolumn{3}{c}{E fishery $N{=}2$} & \multicolumn{3}{c}{F self-play} & \multicolumn{3}{c}{C fishery $N{=}4$} & \multicolumn{3}{c}{D commons $N{=}4$}\\
Class & Cov & Wd & CRPS & Cov & Wd & CRPS & Cov & Wd & CRPS & Cov & Wd & CRPS & Cov & Wd & CRPS\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# ------------------------------------------------------------------ Supplementary Table 7: validity by model
rows = []
from scipy.stats import pearsonr, spearmanr
for m in ORDER:
    q = V[V.m == m]
    rows.append(f"{MLAB[m]} & {len(q)} & {f(pearsonr(q.y, q.rest)[0])} & {f((q.y - q.rest).abs().mean())} & {f(spearmanr(q.y, q.freq)[0])} & {f((q.freq - q.y).mean())}\\\\")
w('stable7.tex', r"""\begin{table}[h]\centering\footnotesize
\caption{\textbf{Elicitation validity by model.} For 20 calibration contexts per model re-created verbatim: Pearson correlation and mean absolute difference between original and restated probabilities (mean of two), Spearman correlation between the stated probability and the frequency of contributing in seven or eight valid direct choices, and mean difference (choice frequency minus stated probability).}
\begin{tabular}{lrrrrr}\toprule
Model & Contexts & $r$ restated & MAD restated & $\rho$ choice & Choice $-$ stated\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")

# ------------------------------------------------------------------ Supplementary Table 8: design counts
bc = NUM['block_counts']
desc = dict(A='Calibration vs scripted partner, commons, $N=2$; 4 sessions at each of $\\delta\\in\\{0.5,0.8,0.95\\}$',
            B='Self-play, commons, $N=2$; cooperative or defective prehistory at 6 horizons',
            F='Self-play, commons, $N=2$; defective-healthy and cooperative-degraded prehistories at 3 horizons',
            E='Fishery, $N=2$, fresh start; 2 sessions at each of 3 horizons',
            C='Fishery, $N=4$, fresh start; 1 session at each of 3 horizons',
            D='Commons, $N=4$, fresh start; 1 session at each of 3 horizons')
rows = [f"{b} & {desc[b]} & {bc[b]['sessions'] // 10} & {bc[b]['sessions']} & {bc[b]['decisions']}\\\\" for b in 'ABFECD']
w('stable8.tex', r"""\begin{table}[h]\centering\footnotesize
\caption{\textbf{Design.} Sessions per model, total sessions and total requested stated probabilities (all sessions 20 rounds). The validity block (V) comprised 20 re-created contexts per model with 8 direct choices and 2 restated probabilities requested per context, and the probe 48 first-round decisions per model. Models (application programming interface identifiers): claude-haiku-4-5-20251001, claude-sonnet-4-5-20250929, claude-opus-4-5-20251101, claude-sonnet-4-6, claude-opus-4-6, claude-opus-4-7, claude-opus-4-8, claude-sonnet-5, claude-opus-5, claude-haiku-5-5.}
\begin{tabular}{lp{8.6cm}rrr}\toprule
Block & Conditions & Per model & Sessions & Decisions\\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular}\end{table}
""")
print('tables written')

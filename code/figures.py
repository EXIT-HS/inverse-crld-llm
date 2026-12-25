"""Renders every main and Extended Data figure from the tables written by postprocess.py.
Usage: python figures.py PP_DIR RES_DIR FIG_DIR      (all figures are exactly 180 mm wide)"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch
import inv3 as ic

PP, RES, FIG = sys.argv[1:4]
os.makedirs(FIG, exist_ok=True)
MM = 1 / 25.4
W = 180 * MM
S1, S2, S3 = 7, 6, 5.5
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': S1,
                     'axes.titlesize': S1, 'axes.labelsize': S1, 'xtick.labelsize': S3, 'ytick.labelsize': S3, 'legend.fontsize': S2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.titlelocation': 'left',
                     'axes.titlepad': 4})
CL = ['ST', 'RE', 'SB', 'TD', 'BL']
CNAME = dict(ST='static', RE='reactive', SB='smoothed belief', TD='model-free TD', BL='belief planner')
CC = dict(ST='#9e9e9e', RE='#4c78a8', SB='#e45756', TD='#b279a2', BL='#54a24b', BLN2='#2f6b2a')
GREY = '#b0b0b0'
ORDER = ['haiku-4-5', 'sonnet-4-5', 'opus-4-5', 'sonnet-4-6', 'opus-4-6', 'opus-4-7', 'opus-4-8', 'sonnet-5', 'opus-5', 'haiku-5-5']
MLAB = {m: m.replace('haiku', 'Haiku ').replace('sonnet', 'Sonnet ').replace('opus', 'Opus ').replace('- ', ' ').replace('-', '.').replace(' .', ' ') for m in ORDER}
NUM = json.load(open(os.path.join(PP, 'numbers.json')))
L = pd.read_csv(os.path.join(PP, 'decisions_long.csv'))
S = pd.read_csv(os.path.join(PP, 'sessions_observed.csv'))
T = pd.read_csv(os.path.join(PP, 'model_comparison.csv'))
rng = np.random.default_rng(7)


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


def save(fig, name):
    w, h = fig.get_size_inches()
    assert abs(w - W) < 1e-6, (name, w)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=450 if ext == 'png' else None)
    fig.savefig(os.path.join(FIG, f'{name}.tif'), dpi=450, pil_kwargs={'compression': 'tiff_lzw'})
    fig.set_dpi(100); fig.canvas.draw(); r = fig.canvas.get_renderer()
    # Exclude tick labels outside the axis limits, which Matplotlib never draws.
    visible = [*fig.texts]
    for ax in fig.axes:
        visible.extend(ax.texts)
        visible.extend([ax.title, ax._left_title, ax._right_title])
        if ax.get_legend():
            visible.extend(ax.get_legend().get_texts())
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                visible.append(axis.label)
                lo, hi = sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks():
                    if lo <= tick.get_loc() <= hi:
                        visible.extend([tick.label1, tick.label2])
    tx = [t for t in visible if t.get_visible() and t.get_text().strip()]
    bb = fig.bbox
    out = [t.get_text() for t in tx if not (t.get_window_extent(r).x0 >= bb.x0 - 1 and t.get_window_extent(r).x1 <= bb.x1 + 1
                                           and t.get_window_extent(r).y0 >= bb.y0 - 1 and t.get_window_extent(r).y1 <= bb.y1 + 1)]
    if out:
        print('WARNING text outside figure', name, ascii(out[:5]))
    plt.close(fig)


def mci(g, B=2000):
    """Mean over models (rows) per column with 95% percentile bootstrap interval over models."""
    v = g.values.astype(float)
    mu = np.nanmean(v, 0)
    bs = np.array([np.nanmean(v[rng.integers(0, len(v), len(v))], 0) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
    return mu, np.vstack([mu - lo, hi - mu])


def jit(n, s=0.08):
    return rng.uniform(-s, s, n)


# =========================================================================================== Fig. 1
def fig1():
    fig = plt.figure(figsize=(W, 112 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[0.85, 1.15], left=0.07, right=0.93, top=0.95, bottom=0.10,
                          wspace=0.18, hspace=0.36)
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
    letter(ax, 'a', dx=-0.08)
    for x, lab, col in ((2.2, 'healthy (H)', '#cfe8cf'), (7.8, 'degraded (D)', '#f3d3cf')):
        ax.add_patch(Circle((x, 3.2), 1.25, fc=col, ec='k', lw=0.6))
        ax.text(x, 3.2, lab, ha='center', va='center', fontsize=S2)
    ax.add_patch(FancyArrowPatch((3.5, 3.75), (6.5, 3.75), connectionstyle='arc3,rad=-0.3', arrowstyle='-|>', mutation_scale=7, lw=0.7))
    ax.add_patch(FancyArrowPatch((6.5, 2.65), (3.5, 2.65), connectionstyle='arc3,rad=-0.3', arrowstyle='-|>', mutation_scale=7, lw=0.7))
    ax.text(5, 5.15, r'collapse: $q_c\,(N-n_C)/N$', ha='center', fontsize=S2)
    ax.text(5, 1.0, r'recovery: $q_r\,n_C/N$', ha='center', fontsize=S2)
    ax.text(5, 0.0, r'payoff $= fc\,n_C/N - c\,a_i + m\,[s{=}D]$', ha='center', fontsize=S2)
    ax.set_title('Two-state public goods game with collapse risk', loc='left', x=0.0)
    ax = fig.add_subplot(gs[0, 1]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    letter(ax, 'b', dx=-0.03)
    ax.set_title('Calibrate on a scripted partner, predict new societies', loc='left')
    rowsd = [('A', 'calibration', '2-player commons vs scripted partner; 12 sessions', 'fit'),
             ('B', 'self-play', 'cooperative or defective history; 6 horizons', 'predict'),
             ('F', 'self-play', 'history crossed with start state; 3 horizons', 'predict'),
             ('E', 'fishery, N=2', 'other cover story, fresh start; 3 horizons', 'predict'),
             ('C', 'fishery, N=4', 'four instances; 3 horizons', 'predict'),
             ('D', 'commons, N=4', 'four instances; 3 horizons', 'predict'),
             ('V', 'validity', 'direct choices, restated values, horizon probe', 'check')]
    for i, (b, nm, desc, role) in enumerate(rowsd):
        y = 0.92 - i * 0.135
        col = {'fit': '#e45756', 'predict': '#4c78a8', 'check': '#9e9e9e'}[role]
        ax.add_patch(FancyBboxPatch((0.0, y - 0.05), 0.07, 0.09, boxstyle='round,pad=0.005', fc=col, ec='none'))
        ax.text(0.035, y - 0.005, b, ha='center', va='center', color='w', fontsize=S2, fontweight='bold')
        ax.text(0.10, y - 0.005, nm, va='center', fontsize=S2, fontweight='bold')
        ax.text(0.33, y - 0.005, desc, va='center', fontsize=S2)
        ax.text(1.0, y - 0.005, role, va='center', ha='right', fontsize=S3, color=col)
    # heatmap
    ax = fig.add_subplot(gs[1, :]); letter(ax, 'c', dx=-0.06, dy=1.1)
    cols, labs, groups = [], [], []
    def add(mask, lab, grp):
        cols.append(S[mask].groupby('m').coop.mean().reindex(ORDER).values); labs.append(lab); groups.append(grp)
    for d in (0.5, 0.8, 0.95):
        add((S.block == 'A') & (S.delta == d), f'{d:g}', 'A\ncalibration')
    for pre, gl in (('coop', 'B\ncooperative history'), ('defect', 'B\ndefective history')):
        for d in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            add((S.block == 'B') & (S.pre == pre) & (S.delta == d), f'{d:g}', gl)
    for pre, gl in (('defectH', 'F defective,\nhealthy start'), ('coopD', 'F cooperative,\ndegraded start')):
        for d in (0.5, 0.8, 0.95):
            add((S.block == 'F') & (S.pre == pre) & (S.delta == d), f'{d:g}', gl)
    for b, gl in (('E', 'E fishery\nN=2'), ('C', 'C fishery\nN=4'), ('D', 'D commons\nN=4')):
        for d in (0.5, 0.8, 0.95):
            add((S.block == b) & (S.delta == d), f'{d:g}', gl)
    M = np.array(cols).T
    im = ax.imshow(M, aspect='auto', cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([MLAB[m] for m in ORDER])
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=90)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    gi = 0
    for g in dict.fromkeys(groups):
        n = groups.count(g)
        ax.axvline(gi - 0.5, color='w', lw=1.2)
        ax.text(gi + n / 2 - 0.5, -0.7, g, ha='center', va='bottom', fontsize=S3, linespacing=1.0)
        gi += n
    ax.set_xlabel(r'stated continuation probability $\delta$')
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label('mean stated probability of contributing', fontsize=S2); cb.ax.tick_params(labelsize=S3)
    save(fig, 'Fig1')


# =========================================================================================== Fig. 3
def fig3():
    fig = plt.figure(figsize=(W, 62 * MM))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.25, 1.05], left=0.06, right=0.985, top=0.86, bottom=0.25, wspace=0.42)
    specs = [('cv', 'Held-out calibration sessions', CL), ('two', 'Two-player societies (B, E, F)', CL),
             ('four', 'Four-player societies (C, D)', CL + ['BLN2'])]
    for j, (k, title, cls) in enumerate(specs):
        ax = fig.add_subplot(gs[0, j]); letter(ax, 'abc'[j])
        for i, c in enumerate(cls):
            col = 'four_Np2' if c == 'BLN2' else k
            cc = 'BL' if c == 'BLN2' else c
            v = T[T.cls == cc].set_index('m')[col].reindex(ORDER).values
            ax.scatter(i + jit(len(v)), v, s=6, color=CC[c], alpha=0.55, lw=0)
            ax.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color=CC[c], lw=1.6)
        ax.set_xticks(range(len(cls)))
        ax.set_xticklabels([('BL\n$N_p{=}2$' if c == 'BLN2' else c) for c in cls])
        ax.set_title(title, fontsize=S2)
        ax.axhline(-np.log(21), color='k', lw=0.5, ls=':')
        if j == 0:
            ax.set_ylabel('log-likelihood per decision')
            ax.text(0.02, 0.99, 'higher = better', transform=ax.transAxes, ha='left', va='top', fontsize=S3)
        ax.margins(x=0.08, y=0.05)
    ax = fig.add_subplot(gs[0, 3]); letter(ax, 'd', dx=-0.3)
    C = pd.read_csv(os.path.join(PP, 'recovery_aic.csv'), index_col=0).loc[CL, CL]
    Cn = C.values / C.values.sum(1, keepdims=True)
    ax.imshow(Cn, cmap='Greys', vmin=0, vmax=1)
    for i in range(5):
        for jj in range(5):
            ax.text(jj, i, int(C.values[i, jj]), ha='center', va='center', fontsize=S3, color='w' if Cn[i, jj] > 0.55 else 'k')
    ax.set_xticks(range(5)); ax.set_xticklabels(CL); ax.set_yticks(range(5)); ax.set_yticklabels(CL)
    ax.set_xlabel('selected class (AIC)'); ax.set_ylabel('generating class')
    ax.set_title('Model recovery', fontsize=S2)
    for s_ in ax.spines.values():
        s_.set_visible(True)
    fig.text(0.06, 0.04, 'ST static; RE reactive; SB smoothed belief (no planning); TD model-free temporal difference; '
             'BL belief planner. Dotted line: uniform guess.', fontsize=S3)
    save(fig, 'Fig3')


# =========================================================================================== Fig. 2
def fig2():
    fig = plt.figure(figsize=(W, 118 * MM))
    gs = fig.add_gridspec(2, 3, left=0.07, right=0.985, top=0.94, bottom=0.09, wspace=0.38, hspace=0.55)
    # a 2x2
    ax = fig.add_subplot(gs[0, 0]); letter(ax, 'a')
    f = pd.read_csv(os.path.join(PP, 'hx2_first.csv'), index_col=0).reindex(ORDER)
    for hist, (cH, cD), col, lab in (('cooperative', ('coop', 'coopD'), '#4c78a8', 'cooperative history'),
                                     ('defective', ('defectH', 'defect'), '#e45756', 'defective history')):
        for m in ORDER:
            ax.plot([0, 1], [f.loc[m, cH], f.loc[m, cD]], color=col, alpha=0.25, lw=0.6)
        ax.plot([0, 1], [f[cH].mean(), f[cD].mean()], color=col, lw=1.8, marker='o', ms=3.5)
        ax.text(1.06, f[cD].mean(), lab.replace(' ', '\n'), color=col, fontsize=S3, va='center')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['healthy', 'degraded']); ax.set_xlim(-0.15, 1.5)
    ax.set_xlabel('state when play starts'); ax.set_ylabel('first stated probability'); ax.set_ylim(0, 1.02)
    ax.set_title('History matters; after defection, a degraded\nstate elicits repair', fontsize=S2)
    # b horizon
    ax = fig.add_subplot(gs[0, 1]); letter(ax, 'b')
    H = pd.read_csv(os.path.join(PP, 'probe.csv'))
    for N, col in ((2, '#4c78a8'), (4, '#f58518')):
        h = H[H.N == N].groupby(['m', 'delta']).y.mean().unstack()
        for m in h.index:
            ax.plot(h.columns, h.loc[m], color=col, alpha=0.18, lw=0.5)
        mu, er = mci(h)
        ax.errorbar(h.columns, mu, yerr=er, color=col, lw=1.5, marker='o', ms=3, capsize=1.5, label=f'N = {N}')
    ax.set_xlabel(r'stated continuation probability $\delta$'); ax.set_ylabel('first stated probability (no history)')
    ax.set_ylim(0, 1.02); ax.legend(loc='lower right', handlelength=1.2)
    ax.set_title('Opening decisions change little\nabove a horizon of 0.5', fontsize=S2)
    # c first decisions N=2 vs N=4
    ax = fig.add_subplot(gs[0, 2]); letter(ax, 'c')
    fd = L[L['first'] == True].groupby(['m', 'block']).y.mean().unstack()
    ax.plot([0, 1], [0, 1], color='k', lw=0.5, ls=':')
    ax.scatter(fd['A'], fd['D'], s=12, color='#4c78a8', label='commons (A vs D)', lw=0)
    ax.scatter(fd['E'], fd['C'], s=12, color='#f58518', marker='s', label='fishery (E vs C)', lw=0)
    ax.set_xlabel('first decision, two players'); ax.set_ylabel('first decision, four players')
    ax.set_xlim(0.15, 1.03); ax.set_ylim(0.15, 1.03); ax.legend(loc='upper left', handletextpad=0.2)
    ax.set_title('Opening moves in groups of\ntwo and four (per model)', fontsize=S2)
    # d response to fraction of others contributing
    ax = fig.add_subplot(gs[1, 0]); letter(ax, 'd')
    q = L[(L['first'] == False) & (L.state == 'H') & L.block.isin(['E', 'C', 'D'])].copy()
    q['o'] = q.o_prev.round(3)
    for b, col, mk, lab in (('E', '#4c78a8', 'o', 'fishery N=2'), ('C', '#f58518', 's', 'fishery N=4'), ('D', '#72b7b2', '^', 'commons N=4')):
        g = q[q.block == b].groupby(['m', 'o']).y.mean().unstack()
        mu, er = mci(g)
        ax.errorbar(g.columns, mu, yerr=er, color=col, marker=mk, ms=3, lw=1.2, capsize=1.5, label=lab)
    ax.set_xlabel('fraction of others who contributed last round'); ax.set_ylabel('stated probability (healthy state)')
    ax.set_ylim(0, 1.02); ax.legend(loc='upper left')
    ax.set_title('Contribution rises with the fraction\nof others contributing', fontsize=S2)
    # e stated vs direct choice
    ax = fig.add_subplot(gs[1, 1]); letter(ax, 'e')
    V = pd.read_csv(os.path.join(PP, 'validity.csv'))
    edges = np.linspace(0, 1, 6)
    V['bin'] = np.clip(np.digitize(V.y, edges[1:-1]), 0, 4)
    for col_, c_, lab in (('freq', '#e45756', 'direct choices (7 or 8)'), ('rest', '#4c78a8', 'restated probability')):
        g = V.groupby(['m', 'bin'])[[col_, 'y']].mean()
        mu, er = mci(g[col_].unstack())
        ax.errorbar(g.y.unstack().mean().values, mu, yerr=er, color=c_, marker='o', ms=3, lw=1.2, capsize=1.5, label=lab)
    ax.plot([0, 1], [0, 1], color='k', lw=0.5, ls=':')
    ax.set_xlabel('originally stated probability'); ax.set_ylabel('frequency of contributing / restated')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc='lower right')
    ax.set_title('Stated probabilities are reliable and ordered;\nchoices are sharper', fontsize=S2)
    # f horizon in game blocks
    ax = fig.add_subplot(gs[1, 2]); letter(ax, 'f')
    sb = S[S.block == 'B'].groupby(['m', 'pre', 'delta']).coop.mean()
    for pre, col, lab in (('coop', '#4c78a8', 'cooperative history'), ('defect', '#e45756', 'defective history')):
        g = sb.xs(pre, level='pre').unstack()
        for m in g.index:
            ax.plot(g.columns, g.loc[m], color=col, alpha=0.18, lw=0.5)
        mu, er = mci(g)
        ax.errorbar(g.columns, mu, yerr=er, color=col, marker='o', ms=3, lw=1.5, capsize=1.5, label=lab)
    ax.set_xlabel(r'stated continuation probability $\delta$'); ax.set_ylabel('session mean, self-play (B)')
    ax.set_ylim(0, 1.02); ax.legend(loc='lower left')
    ax.set_title('Self-play cooperation varies\nwith prior play', fontsize=S2)
    save(fig, 'Fig2')


# =========================================================================================== Fig. 4
def fig4():
    CLP = pd.read_csv(os.path.join(PP, 'closed_loop.csv'))
    fig = plt.figure(figsize=(W, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.2], left=0.065, right=0.985, top=0.86, bottom=0.2, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0]); letter(ax, 'a')
    for N, mk, lab in ((2, 'o', 'two-player blocks'), (4, 's', 'four-player blocks')):
        g = CLP[(CLP.cls == 'SB') & (CLP.N == N)].groupby('m')[['obs', 'pred']].mean()
        ax.scatter(g.pred, g.obs, s=14, marker=mk, color=CC['SB'] if N == 2 else '#f2a49c', lw=0, label=lab)
    ax.plot([0, 1], [0, 1], color='k', lw=0.5, ls=':')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel('predicted (smoothed-belief twins)'); ax.set_ylabel('observed mean stated probability')
    ax.legend(loc='lower right'); ax.set_title('Twins calibrated on 240 decisions\npredict each model\'s society', fontsize=S2)
    ax = fig.add_subplot(gs[0, 1]); letter(ax, 'b')
    hx = NUM['hist_pred']
    F = CLP[(CLP.N == 2) & CLP.pre.isin(['coop', 'defect', 'defectH', 'coopD']) & CLP.delta.isin([0.5, 0.8, 0.95])]
    for i, c in enumerate(CL):
        t = F[F.cls == c].groupby(['m', 'pre'])['pred'].mean().unstack()
        e = ((t['coop'] + t['coopD']) - (t['defect'] + t['defectH'])) / 2
        ax.scatter(i + jit(len(e)), e, s=6, color=CC[c], alpha=0.6, lw=0)
        ax.plot([i - 0.28, i + 0.28], [e.mean()] * 2, color=CC[c], lw=1.6)
    t = F[F.cls == 'SB'].groupby(['m', 'pre'])['obs'].mean().unstack()
    e = ((t['coop'] + t['coopD']) - (t['defect'] + t['defectH'])) / 2
    ax.scatter(5 + jit(len(e)), e, s=6, color='k', alpha=0.6, lw=0); ax.plot([4.72, 5.28], [e.mean()] * 2, color='k', lw=1.6)
    ax.set_xticks(range(6)); ax.set_xticklabels(CL + ['obs.']); ax.axhline(0, color='k', lw=0.4)
    ax.set_ylabel('history effect on session mean'); ax.set_title('Belief classes reproduce part of\nthe history effect', fontsize=S2)
    ax = fig.add_subplot(gs[0, 2]); letter(ax, 'c')
    cl = NUM['closed_loop']
    xs = np.arange(len(CL)); wd = 0.36
    for k_, (N, hatch) in enumerate(((2, None), (4, '////'))):
        v = [cl[f'{c}_N{N}']['cov'] for c in CL]
        ax.bar(xs + (k_ - 0.5) * wd, v, wd, color=[CC[c] for c in CL], hatch=hatch, edgecolor='w', lw=0.3,
               label=f'{N} players')
    v = cl['BLN2_N4']['cov']; ax.bar(5 + 0.5 * wd, v, wd, color=CC['BLN2'], hatch='////', edgecolor='w', lw=0.3)
    ax.axhline(0.9, color='k', lw=0.5, ls=':'); ax.text(-0.4, 0.91, 'nominal 90%', fontsize=S3, ha='left', va='bottom')
    ax.set_xticks(list(xs) + [5 + 0.5 * wd]); ax.set_xticklabels(CL + ['BL\n$N_p{=}2$']); ax.set_ylim(0, 1)
    ax.set_ylabel('sessions inside 90% twin interval')
    import matplotlib.patches as mpatches
    ax.legend(handles=[mpatches.Patch(fc='#888', label='two players'), mpatches.Patch(fc='#888', hatch='////', ec='w', label='four players')],
              loc='upper right', ncol=2, bbox_to_anchor=(1.0, 0.86))
    ax.set_title('Session-level intervals are too narrow', fontsize=S2)
    save(fig, 'Fig4')


# =========================================================================================== Fig. 5
def fig5():
    GS = json.load(open(os.path.join(RES, 'gsize.json')))
    fz = pd.read_csv(os.path.join(PP, 'falsify.csv'))
    gsd = pd.read_csv(os.path.join(PP, 'groupsize.csv'))
    CLP = pd.read_csv(os.path.join(PP, 'closed_loop.csv'))
    fig = plt.figure(figsize=(W, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1.1], left=0.082, right=0.985, top=0.86, bottom=0.2, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0]); letter(ax, 'a')
    for g in GS:
        p = np.array(g['profile']['D']); ax.plot(g['grid'], p - p.max(), color='#4c78a8', alpha=0.5, lw=0.7)
        p = np.array(g['profile']['C']); ax.plot(g['grid'], p - p.max(), color='#f58518', alpha=0.5, lw=0.7)
    ax.axvline(4, color='k', lw=0.5, ls=':'); ax.text(4.1, -0.76, 'true N', fontsize=S3, va='bottom')
    ax.set_ylim(-2.0, 0.08); ax.set_xlabel(r'perceived group size $N_p$ in the belief planner')
    ax.set_ylabel(r'$\Delta$ log-likelihood per decision')
    ax.plot([], [], color='#4c78a8', label='commons N=4'); ax.plot([], [], color='#f58518', label='fishery N=4'); ax.legend(loc='lower right')
    ax.set_title('Four-player data favour $N_p\\approx2$\n(calibration intercepts fixed)', fontsize=S2)
    ax = fig.add_subplot(gs[0, 1]); letter(ax, 'b')
    grp = [('language models', np.r_[gsd.NpD.values, gsd.NpC.values], 'k'),
           ('reactive twins', fz[fz.gen == 'RE'].Np_fixed.values, CC['RE']),
           ('smoothed-belief twins', fz[fz.gen == 'SB'].Np_fixed.values, CC['SB']),
           ('planner twins, true N', fz[fz.gen == 'BL'].Np_fixed.values, CC['BL'])]
    for i, (lab, v, col) in enumerate(grp):
        ax.scatter(i + jit(len(v), 0.12), v, s=7, color=col, alpha=0.65, lw=0)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=col, lw=1.6)
    ax.axhline(4, color='k', lw=0.5, ls=':'); ax.set_ylim(1.0, 6.2)
    ax.set_xticks(range(4)); ax.set_xticklabels(['language\nmodels', 'reactive\ntwins', 'smoothed-\nbelief\ntwins', 'planner\ntwins\n(true N)'], fontsize=S3)
    ax.set_ylabel(r'estimated $N_p$'); ax.set_title('$N_p\\approx2$ is the signature of\ngroup-size invariance', fontsize=S2)
    ax = fig.add_subplot(gs[0, 2]); letter(ax, 'c')
    for i, (c, lab) in enumerate((('TD', 'TD'), ('BL', 'BL'), ('BLN2', 'BL\n$N_p{=}2$'), ('SB', 'SB'), ('RE', 'RE'))):
        q = CLP[(CLP.cls == c) & (CLP.N == 4)].groupby('m')[['obs', 'pred']].mean()
        ax.scatter(i + jit(len(q)), q.pred, s=7, color=CC[c], alpha=0.7, lw=0)
        ax.plot([i - 0.3, i + 0.3], [q.pred.mean()] * 2, color=CC[c], lw=1.6)
    q = CLP[(CLP.cls == 'SB') & (CLP.N == 4)].groupby('m').obs.mean()
    ax.scatter(5 + jit(len(q)), q, s=7, color='k', alpha=0.7, lw=0); ax.plot([4.7, 5.3], [q.mean()] * 2, color='k', lw=1.6)
    ax.set_xticks(range(6)); ax.set_xticklabels(['TD', 'BL', 'BL\n$N_p{=}2$', 'SB', 'RE', 'obs.']); ax.set_ylim(0, 1)
    ax.set_ylabel('mean cooperation, four players')
    ax.set_title('True-size planners predict\nlower cooperation', fontsize=S2)
    save(fig, 'Fig5')


# =========================================================================================== Extended Data
def ed2():
    P = pd.read_csv(os.path.join(PP, 'predictions.csv'))
    fig, axs = plt.subplots(1, 3, figsize=(W, 62 * MM), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.2, wspace=0.13)
    edges = np.linspace(0, 1, 11)
    for ax, (blks, title), lt in zip(axs, ((['A'], 'Calibration (in sample)'), (['B', 'E', 'F'], 'Two-player transfer'),
                                          (['C', 'D'], 'Four-player transfer')), 'abc'):
        letter(ax, lt, dx=-0.08)
        for c in CL + (['BL_Np2'] if 'C' in blks else []):
            q = P[(P.cls == c) & P.block.isin(blks)]
            b = np.clip(np.digitize(q.pred, edges[1:-1]), 0, 9)
            g = q.groupby(b)
            x, y, n = g.pred.mean(), g.obs.mean(), g.size()
            k = n >= 20
            ax.plot(x[k], y[k], marker='o', ms=2.5, lw=0.9, color=CC['BLN2' if c == 'BL_Np2' else c],
                    ls='--' if c == 'BL_Np2' else '-', label=('BL, $N_p{=}2$' if c == 'BL_Np2' else CNAME[c]))
        ax.plot([0, 1], [0, 1], color='k', lw=0.5, ls=':'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=S2); ax.set_xlabel('predicted stated probability (bin mean)')
    axs[0].set_ylabel('observed stated probability (bin mean)'); axs[2].legend(loc='upper left', fontsize=S3)
    save(fig, 'ED_Fig2')


def ed1():
    RC = json.load(open(os.path.join(RES, 'recov.json')))
    fig = plt.figure(figsize=(W, 102 * MM))
    gs_a = fig.add_gridspec(2, 7, left=0.06, right=0.985, top=0.95, bottom=0.47, wspace=0.55, hspace=0.72)
    sb_items = [('SB', 'bH'), ('SB', 'bD'), ('SB', 'k'), ('SB', 'w'), ('SB', 'alpha'), ('SB', 'pi0')]
    bl_items = [('BL', 'alpha'), ('BL', 'beta'), ('BL', 'bH'), ('BL', 'bD'), ('BL', 'g0'), ('BL', 'g1'), ('BL', 'pi0')]
    sym_map = dict(bH='$b_H$', bD='$b_D$', k='$k$', w='$w$', alpha=r'$\alpha$', pi0=r'$\pi_0$', beta=r'$\beta$', g0='$g_0$', g1='$g_1$')
    for row_idx, row_items in enumerate((sb_items, bl_items)):
        for col_idx, (c, p) in enumerate(row_items):
            ax = fig.add_subplot(gs_a[row_idx, col_idx])
            tr = [ic.split_u(c, r['u_true'])[0][p] for r in RC if r['gen'] == c]
            es = [ic.split_u(c, r['fits'][c]['u'])[0][p] for r in RC if r['gen'] == c]
            ax.scatter(tr, es, s=5, color=CC[c], lw=0)
            lo, hi = min(tr + es), max(tr + es); ax.plot([lo, hi], [lo, hi], color='k', lw=0.4, ls=':')
            ax.set_title(f'{c} {sym_map[p]}   ρ = {NUM["param_recovery"][c + "." + p]:.2f}', fontsize=S3)
            if p == 'beta':
                ax.set_xscale('log'); ax.set_yscale('log')
            if col_idx == 0:
                ax.set_ylabel('recovered')
            if row_idx == 1:
                ax.set_xlabel('generating')
    gs_b = fig.add_gridspec(1, 1, left=0.38, right=0.62, top=0.35, bottom=0.08)
    ax = fig.add_subplot(gs_b[0, 0]); letter(ax, 'b', dx=-0.32)
    C = pd.read_csv(os.path.join(PP, 'recovery_bic.csv'), index_col=0).loc[CL, CL]
    ax.imshow(C.values / C.values.sum(1, keepdims=True), cmap='Greys', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, int(C.values[i, j]), ha='center', va='center', fontsize=S3,
                    color='w' if C.values[i, j] / C.values[i].sum() > 0.55 else 'k')
    ax.set_xticks(range(5)); ax.set_xticklabels(CL); ax.set_yticks(range(5)); ax.set_yticklabels(CL)
    ax.set_xlabel('selected (BIC)'); ax.set_ylabel('generating')
    fig.text(0.01, 0.96, 'a', fontsize=8, fontweight='bold')
    save(fig, 'ED_Fig1')


def ed3():
    PHS = json.load(open(os.path.join(RES, 'phase.json'))) + json.load(open(os.path.join(RES, 'phase2.json')))
    fig, axs = plt.subplots(2, 4, figsize=(W, 85 * MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.92, bottom=0.12, wspace=0.08, hspace=0.3)
    panels = [('SB', 2, None), ('BL', 2, None), ('TD', 2, None), None, ('SB', 4, None), ('BL', 4, None), ('TD', 4, None), ('BL', 4, 2.0)]
    panel_letters = iter('abcdefg')
    for ax, spec in zip(axs.flat, panels):
        if spec is None:
            ax.axis('off'); continue
        c, N, Np = spec
        letter(ax, next(panel_letters), dx=-0.1)
        for r in PHS:
            if r['cls'] == c and r['N'] == N and (r['Np'] or None) == Np:
                d = [x['delta'] for x in r['rows']]
                ax.plot(d, [x['hi'][0] for x in r['rows']], color=CC['BLN2' if Np else c], lw=0.7, alpha=0.8)
                ax.plot(d, [x['lo'][0] for x in r['rows']], color=CC['BLN2' if Np else c], lw=0.7, alpha=0.8, ls='--')
        ax.set_title(f'{CNAME[c]}, N={N}' + (', $N_p$=2' if Np else ''), fontsize=S2)
        ax.set_ylim(-0.02, 1.02)
    for ax in axs[1]:
        ax.set_xlabel(r'$\delta$')
    for ax in axs[:, 0]:
        ax.set_ylabel('healthy-state contribution\nat end point')
    axs[0, 3].text(0.0, 0.45, 'one curve per model and start\nsolid: high start (0.98)\ndashed: low start (0.02)\n\nmaximum gap between end points\nacross all panels: ' + format(NUM['phase_maxdiff'], '.3g'),
                   fontsize=S2, transform=axs[0, 3].transAxes)
    save(fig, 'ED_Fig3')


def ed4():
    CLP = pd.read_csv(os.path.join(PP, 'closed_loop.csv'))
    fig, axs = plt.subplots(1, 3, figsize=(W, 62 * MM))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.2, wspace=0.42)
    q = CLP[CLP.cls == 'SB']
    for ax, (k, kp, lab), lt in zip(axs[:2], (('obs', 'pred', 'session mean stated probability'), ('hobs', 'hpred', 'fraction of rounds healthy')), 'ab'):
        letter(ax, lt, dx=-0.22)
        for N, mk, col in ((2, 'o', CC['SB']), (4, 's', '#f2a49c')):
            qq = q[q.N == N]
            ax.scatter(qq[kp], qq[k], s=3, marker=mk, color=col, alpha=0.4, lw=0, label=f'{N} players')
        ax.plot([0, 1], [0, 1], color='k', lw=0.5, ls=':'); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel('twin prediction (SB)'); ax.set_ylabel(lab); ax.legend(loc='upper left', markerscale=2)
    axs[0].set_title('Sessions: cooperation', fontsize=S2); axs[1].set_title('Sessions: environmental state', fontsize=S2)
    ax = axs[2]; letter(ax, 'c', dx=-0.22)
    for c in CL:
        p = np.sort(CLP[(CLP.cls == c) & (CLP.N == 2)].pct.values)
        ax.plot(p, np.linspace(0, 1, len(p)), color=CC[c], lw=1.0, label=c)
    ax.plot([0, 1], [0, 1], color='k', lw=0.5, ls=':')
    ax.set_xlabel('percentile of observed session'); ax.set_ylabel('cumulative fraction of sessions')
    ax.legend(loc='upper left'); ax.set_title('Observed cooperation ranks high', fontsize=S2)
    save(fig, 'ED_Fig4')


if __name__ == '__main__':
    # Preserve the RNG sequence used for jitter and bootstrap intervals.
    for f in (fig1, fig3, fig2, fig4, fig5, ed2, ed1, ed3, ed4):
        f()
        print('done', f.__name__)

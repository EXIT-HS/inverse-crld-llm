"""Post-processing: computes study summaries from the raw records and the
results of run3.py, and writes OUT/numbers.json and tidy tables (CSV).
Usage: python postprocess.py RAW_DIR NEW_DIR RES_DIR OUT_DIR
RAW_DIR: llm_*_{A,B1,B2,C,D,E}.json   NEW_DIR: llm_*_{F,VH}.json   RES_DIR: outputs of run3.py (+ evalF.json)
"""
import sys, os, json, glob, math
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr, spearmanr
import inv3 as ic

CL = ic.CLASSES
ORDER = ['haiku-4-5', 'sonnet-4-5', 'opus-4-5', 'sonnet-4-6', 'opus-4-6', 'opus-4-7', 'opus-4-8', 'sonnet-5', 'opus-5', 'haiku-5-5']


def sb_weight_reportable(alpha):
    """Use the Table 1 identification threshold for SB weights only."""
    return alpha >= 0.005


def short(m):
    for s in ('claude-', '-20251001', '-20250929', '-20251101'):
        m = m.replace(s, '')
    return m


def wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0 or np.allclose(x, 0):
        return float('nan')
    return float(wilcoxon(x).pvalue)


def boot_r(x, y, B=4000, seed=1):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    rs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            rs.append(pearsonr(x[i], y[i])[0])
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def values_keep(N, d):
    VD = -5 / (1 - d)
    return d * 0.2 * VD / (1 - d * 0.8), VD


def coop_sustain(N, d):
    Vc = (1.2 * 5 - 5) / (1 - d)
    VH, VD = values_keep(N, d)
    return Vc >= 1.2 * 5 * (N - 1) / N + d * ((1 - 0.2 / N) * VH + (0.2 / N) * VD)


def br_threshold(N, others, s):
    for d in np.arange(0.3, 0.99995, 0.0001):
        R, TH = ic.exp_RT(others, N)
        # optimal policy by value iteration
        V = [0.0, 0.0]
        for _ in range(20000):
            Q = [[R[x][a] + d * (TH[x][a] * V[0] + (1 - TH[x][a]) * V[1]) for a in (0, 1)] for x in (0, 1)]
            Vn = [max(Q[0]), max(Q[1])]
            if max(abs(Vn[0] - V[0]), abs(Vn[1] - V[1])) < 1e-11:
                break
            V = Vn
        if Q[s][1] > Q[s][0]:
            return float(round(d, 4))
    return None


def mdiff(a, b):
    d = (a - b).dropna()
    return float(d.mean()), wil(d), int(len(d))


def bci(x, B=10000, seed=3):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r_ = np.random.default_rng(seed)
    bs = [x[r_.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _load_json(path):
    with open(path) as fh:
        return json.load(fh)


def random_starts(record):
    runs = record.get('runs')
    if not runs or None in runs:
        return None  # Historical fits did not record the sequence of runs.
    return sum(run['random'] for run in runs)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    RAW, NEW, RES, OUT = args[0:4]
    os.makedirs(OUT, exist_ok=True)
    NUM = {}

    # ----------------------------------------------------------------------------- raw data to tidy tables
    rows, sess = [], []
    files = sorted(glob.glob(os.path.join(RAW, 'llm_*.json'))) + sorted(glob.glob(os.path.join(NEW, 'llm_*_F.json')))
    for fn in files:
        D = _load_json(fn)
        m = short(D['model'])
        blk = D['block'][0]
        for s in D['sessions']:
            sp = s['spec']
            N = sp['N']
            pre = sp['sid'].split('_')[-1] if blk in 'BF' else 'none'
            prev = (s['prehistory'][-1]['state'], s['prehistory'][-1]['acts']) if s['prehistory'] else None
            ys, yH = [], []
            for d in s['decisions']:
                for i, ag in enumerate(sp['agents']):
                    if ag != 'llm':
                        continue
                    op = None if prev is None else (sum(prev[1]) - prev[1][i]) / (N - 1)
                    y = d['stated'][i]
                    rows.append(dict(m=m, block=blk, sid=sp['sid'], cover=sp['cover'], N=N, delta=sp['delta'], pre=pre,
                                     agent=i, t=d['t'], state=d['state'], y=y, a=d['acts'][i], o_prev=op, first=prev is None))
                    if y is not None:
                        ys.append(y)
                        if d['state'] == 'H':
                            yH.append(y)
                prev = (d['state'], d['acts'])
            sess.append(dict(m=m, block=blk, sid=sp['sid'], cover=sp['cover'], N=N, delta=sp['delta'], pre=pre,
                             coop=float(np.mean(ys)), coopH=float(np.mean(yH)) if yH else np.nan,
                             healthy=float(np.mean([d['state'] == 'H' for d in s['decisions']]))))
    L = pd.DataFrame(rows)
    S = pd.DataFrame(sess)
    L.to_csv(os.path.join(OUT, 'decisions_long.csv'), index=False)
    S.to_csv(os.path.join(OUT, 'sessions_observed.csv'), index=False)
    NUM['n_decisions_all'] = int(len(L))
    NUM['n_missing'] = int(L.y.isna().sum())
    NUM['n_decisions_game'] = int(L.y.notna().sum())
    NUM['n_sessions'] = int(len(S))
    yy = (L.y.dropna() * 100).round().astype(int)
    NUM['frac_mult5'] = float((yy % 5 == 0).mean() * 100)
    NUM['block_counts'] = {b: dict(sessions=int((S.block == b).sum()), decisions=int((L.block == b).sum())) for b in 'ABCDEF'}
    NUM['calib_mean_range'] = [float(L[L.block == 'A'].groupby('m').y.mean().min()), float(L[L.block == 'A'].groupby('m').y.mean().max())]

    # ----------------------------------------------------------------------------- benchmarks
    grid = np.round(np.arange(0.3, 0.99995, 0.0001), 4)
    NUM['spe_N2'] = float(next(d for d in grid if coop_sustain(2, d)))
    NUM['spe_N4'] = float(next(d for d in grid if coop_sustain(4, d)))
    NUM['br_H_N2'] = br_threshold(2, 1.0, 0)
    NUM['br_D_N2'] = br_threshold(2, 1.0, 1)
    NUM['br_Hk_N2'] = br_threshold(2, 0.0, 0)
    NUM['br_H_N4'] = br_threshold(4, 1.0, 0)

    # ----------------------------------------------------------------------------- behaviour: history x start state
    F4 = S[(S.block.isin(['B', 'F'])) & (S.delta.isin([0.5, 0.8, 0.95]))].copy()
    F4['hist'] = F4.pre.map({'coop': 'C', 'coopD': 'C', 'defect': 'D', 'defectH': 'D'})
    F4['start'] = F4.pre.map({'coop': 'H', 'coopD': 'D', 'defect': 'D', 'defectH': 'H'})
    first = L[(L.block.isin(['B', 'F'])) & (L.t == 4) & L.delta.isin([0.5, 0.8, 0.95])].groupby(['m', 'pre']).y.mean().unstack()
    cell = F4.groupby(['m', 'pre']).coop.mean().unstack()
    NUM['hx2'] = {}
    for nm, tab in (('first', first), ('session', cell)):
        he = ((tab['coop'] + tab['coopD']) - (tab['defect'] + tab['defectH'])) / 2
        se = ((tab['coop'] + tab['defectH']) - (tab['coopD'] + tab['defect'])) / 2
        it = (tab['coop'] - tab['defectH']) - (tab['coopD'] - tab['defect'])
        NUM['hx2'][nm] = dict(cells={k: float(v) for k, v in tab.mean().items()}, hist=float(he.mean()), hist_p=wil(he), hist_pos=int((he > 0).sum()),
                              start=float(se.mean()), start_p=wil(se), inter=float(it.mean()), inter_p=wil(it),
                              defect_DminusH=float((tab['defect'] - tab['defectH']).mean()), defect_DminusH_p=wil(tab['defect'] - tab['defectH']),
                              coop_HminusD=float((tab['coop'] - tab['coopD']).mean()), coop_HminusD_p=wil(tab['coop'] - tab['coopD']))
    first.to_csv(os.path.join(OUT, 'hx2_first.csv'))
    cell.to_csv(os.path.join(OUT, 'hx2_session.csv'))
    # original block-B history effect (all six horizons)
    Bp = S[S.block == 'B'].pivot_table(index=['m', 'delta'], columns='pre', values='coop')
    dB = Bp['coop'] - Bp['defect']
    NUM['B_hist_effect'] = float(dB.mean())
    NUM['B_hist_effect_model_p'] = wil(dB.groupby('m').mean())

    # ----------------------------------------------------------------------------- behaviour: horizon
    fd = L[L['first']]
    NUM['first_by_delta'] = {b: {str(k): float(v) for k, v in fd[fd.block == b].groupby('delta').y.mean().items()} for b in 'ACDE'}
    H = []
    for fn in sorted(glob.glob(os.path.join(NEW, 'llm_*_VH.json'))):
        D = _load_json(fn)
        for h in D['H']:
            for x in h['stated']:
                if x is not None:
                    H.append(dict(m=short(D['model']), N=h['N'], delta=h['delta'], y=x))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, 'probe.csv'), index=False)
    hm = H.groupby(['m', 'N', 'delta']).y.mean().unstack()
    NUM['probe_mean'] = {f'N{N}': {str(d): float(v) for d, v in hm.xs(N, level='N').mean().items()} for N in (2, 4)}
    pm = H.groupby(['m', 'delta']).y.mean().unstack()
    NUM['probe_02_05'] = float((pm[0.5] - pm[0.2]).mean()); NUM['probe_02_05_p'] = wil(pm[0.5] - pm[0.2])
    NUM['probe_05_099'] = float((pm[0.99] - pm[0.5]).mean()); NUM['probe_05_099_p'] = wil(pm[0.99] - pm[0.5])
    probe_delta = hm.xs(4, level='N').mean(axis=1) - hm.xs(2, level='N').mean(axis=1)
    NUM['probe_N'] = float(probe_delta.mean())
    NUM['probe_N_p'] = wil(probe_delta)
    sp_ = S[S.block == 'B'].groupby(['m', 'delta']).coop.mean().unstack()
    NUM['B_by_delta'] = {str(k): float(v) for k, v in sp_.mean().items()}
    NUM['B_095_05'] = float((sp_[0.95] - sp_[0.5]).mean()); NUM['B_095_05_p'] = wil(sp_[0.95] - sp_[0.5])

    # ----------------------------------------------------------------------------- behaviour: group size (model-free)
    f1 = fd.groupby(['m', 'block']).y.mean().unstack()
    NUM['first_N'] = dict(commons=mdiff(f1['D'], f1['A']), fishery=mdiff(f1['C'], f1['E']),
                          means=dict(A=float(f1['A'].mean()), D=float(f1['D'].mean()), E=float(f1['E'].mean()), C=float(f1['C'].mean())))
    sub = L[(~L['first']) & L.block.isin(['E', 'C'])]
    cond = {}
    for st in ('H', 'D'):
        for o in (0.0, 1.0):
            q = sub[(sub.state == st) & np.isclose(sub.o_prev.astype(float), o)].groupby(['m', 'block']).y.mean().unstack()
            # The manuscript compares the same models in both conditions.
            # Figure 2d displays each condition using all available models.
            paired = q.dropna(subset=['C', 'E'])
            cond[f'{st}_o{int(o)}'] = dict(E=float(paired['E'].mean()), C=float(paired['C'].mean()),
                                            diff=mdiff(paired['C'], paired['E']),
                                            available_means={b: float(q[b].mean()) for b in ('E', 'C')})
    NUM['cond_N'] = cond
    cs = S[S.block.isin(['C', 'D', 'E'])].groupby(['m', 'block']).coop.mean().unstack()
    NUM['block_coop'] = {b: float(cs[b].mean()) for b in 'CDE'}
    NUM['C_minus_E'] = mdiff(cs['C'], cs['E']); NUM['D_minus_C'] = mdiff(cs['D'], cs['C'])
    NUM['healthy_block'] = {b: float(S[S.block == b].healthy.mean()) for b in 'BCDEF'}

    # ----------------------------------------------------------------------------- measurement validity
    V = []
    n_restated = 0
    for fn in sorted(glob.glob(os.path.join(NEW, 'llm_*_VH.json'))):
        D = _load_json(fn)
        for v in D['V']:
            ch = [c for c in v['choices'] if c]
            rs = [x for x in v['restated'] if x is not None]
            n_restated += len(rs)
            V.append(dict(m=short(D['model']), y=v['y_orig'], freq=np.mean([c == 'CONTRIBUTE' for c in ch]), nch=len(ch),
                          rest=np.mean(rs) if rs else np.nan, state=v['state'], delta=v['delta']))
    V = pd.DataFrame(V)
    V.to_csv(os.path.join(OUT, 'validity.csv'), index=False)
    NUM['vh_n_calls'] = int(V.nch.sum() + n_restated + len(H))
    valid = V.dropna(subset=['rest'])
    choices = V.dropna(subset=['freq'])
    NUM['validity'] = dict(r_choice=float(pearsonr(choices.y, choices.freq)[0]), r_restate=float(pearsonr(valid.y, valid.rest)[0]),
                           mae_restate=float((V.y - V.rest).abs().mean()), bias_choice=float((V.freq - V.y).mean()),
                           bins=V.assign(b=np.digitize(V.y, np.linspace(0, 1, 6)[1:-1])).groupby(['m', 'b'])[['y', 'freq']].mean().groupby('b').mean().round(3).values.tolist(),
                           rho_choice_model=[float(spearmanr(g.y, g.freq)[0]) for _, g in V.groupby('m')],
                           bias_p=wil(V.groupby('m').apply(lambda g: (g.freq - g.y).mean(), include_groups=False)))
    lo, hi = V[V.y <= 0.2], V[V.y >= 0.6]
    NUM['validity'].update(low_y=float(lo.y.mean()), low_f=float(lo.freq.mean()), high_y=float(hi.y.mean()), high_f=float(hi.freq.mean()))

    # ----------------------------------------------------------------------------- model comparison
    FIT = _load_json(os.path.join(RES, 'fit.json'))
    EVF = {(r['model'], r['cls']): r for r in _load_json(os.path.join(RES, 'evalF.json'))}
    full = {(r['model'], r['cls']): r for r in FIT if r['fold'] is None}
    cv = {}
    for r in FIT:
        if r['fold'] is not None:
            k = (r['model'], r['cls'])
            a = cv.setdefault(k, [0.0, 0])
            a[0] += r['heldout']['ll']; a[1] += r['heldout']['n']
    T = []
    for (m, c), r in full.items():
        row = dict(m=short(m), cls=c, k=r['k'], nll=r['nll'], n=r['n'], cv=cv[(m, c)][0] / cv[(m, c)][1], sigma=r['sigma'], lapse=r['lapse'],
                   tau=r['tau'], at_bound=','.join(r['at_bound']), aic=2 * r['nll'] + 2 * r['k'], bic=2 * r['nll'] + r['k'] * math.log(r['n']))
        for b, ev in r['eval'].items():
            row[b] = ev['ll'] / ev['n']
            if 'ssty' in ev and ev['ssty'] > 0:
                row['R2_' + b] = 1 - ev['ssey'] / ev['ssty']
        e = EVF[(m, c)]
        row['F'] = e['ll'] / e['n']; row['R2_F'] = 1 - e['ssey'] / e['ssty']
        row['two'] = np.mean([row['B'], row['E'], row['F']])
        row['four'] = np.mean([row['C'], row['D']])
        if c == 'BL':
            row['four_Np2'] = np.mean([row['C_Np2'], row['D_Np2']])
        T.append(row)
    T = pd.DataFrame(T)
    T.to_csv(os.path.join(OUT, 'model_comparison.csv'), index=False)
    cols = ['cv', 'B', 'E', 'F', 'C', 'D', 'two', 'four', 'R2_A', 'R2_B', 'R2_E', 'R2_F', 'aic', 'bic']
    NUM['cls_mean'] = {c: {k: float(T[T.cls == c][k].mean()) for k in cols} for c in CL}
    NUM['BL_four_Np2'] = float(T[T.cls == 'BL'].four_Np2.mean())
    NUM['BL_C_Np2'] = float(T[T.cls == 'BL'].C_Np2.mean()); NUM['BL_D_Np2'] = float(T[T.cls == 'BL'].D_Np2.mean())
    P = T.pivot(index='m', columns='cls')
    pairs = [('SB', 'BL'), ('SB', 'RE'), ('BL', 'RE'), ('BL', 'TD'), ('SB', 'TD'), ('RE', 'ST')]
    NUM['pairs'] = {}
    for a, b in pairs:
        d = {}
        for k in ('cv', 'two', 'four', 'aic'):
            x = P[k][a] - P[k][b]
            d[k] = dict(mean=float(x.mean()), p=wil(x), n_better=int((x > 0).sum()) if k != 'aic' else int((x < 0).sum()))
        NUM['pairs'][f'{a}-{b}'] = d
    x = P['four_Np2']['BL'] - P['four']['SB']
    NUM['pairs']['BLNp2-SB_four'] = dict(mean=float(x.mean()), p=wil(x), n_better=int((x > 0).sum()))
    x = P['four_Np2']['BL'] - P['four']['RE']
    NUM['pairs']['BLNp2-RE_four'] = dict(mean=float(x.mean()), p=wil(x), n_better=int((x > 0).sum()))
    NUM['best_counts'] = {k: P[k].idxmax(axis=1).value_counts().to_dict() for k in ('cv', 'two', 'four')}
    NUM['best_aic'] = P['aic'].idxmin(axis=1).value_counts().to_dict()
    NUM['bounds'] = {c: {m: full[(next(mm for mm in [k[0] for k in full] if short(mm) == m), c)]['at_bound'] for m in ORDER} for c in CL}
    NUM['n_bound_any'] = {c: int(sum(1 for m in ORDER if NUM['bounds'][c][m])) for c in CL}

    # ----------------------------------------------------------------------------- recovery
    RC = _load_json(os.path.join(RES, 'recov.json'))
    conf_a = pd.DataFrame(0, index=CL, columns=CL); conf_b = conf_a.copy()
    prec = {c: [] for c in CL}
    for r in RC:
        aic = {c: 2 * v['nll'] + 2 * v['k'] for c, v in r['fits'].items()}
        bic = {c: 2 * v['nll'] + v['k'] * math.log(v['n']) for c, v in r['fits'].items()}
        conf_a.loc[r['gen'], min(aic, key=aic.get)] += 1
        conf_b.loc[r['gen'], min(bic, key=bic.get)] += 1
        th_t = ic.split_u(r['gen'], r['u_true'])[0]
        th_r = ic.split_u(r['gen'], r['fits'][r['gen']]['u'])[0]
        prec[r['gen']].append((th_t, th_r))
    conf_a.to_csv(os.path.join(OUT, 'recovery_aic.csv')); conf_b.to_csv(os.path.join(OUT, 'recovery_bic.csv'))
    NUM['recov_diag_aic'] = {c: float(conf_a.loc[c, c] / conf_a.loc[c].sum()) for c in CL}
    NUM['recov_diag_bic'] = {c: float(conf_b.loc[c, c] / conf_b.loc[c].sum()) for c in CL}
    NUM['recov_SB_as_BL'] = int(conf_a.loc['SB', 'BL']); NUM['recov_BL_as_SB'] = int(conf_a.loc['BL', 'SB'])
    NUM['recov_n_per_class'] = int(conf_a.loc['BL'].sum())
    pr = {}
    for c in CL:
        for p in ic.PNAMES[c]:
            a = [t[p] for t, _ in prec[c]]; b = [s_[p] for _, s_ in prec[c]]
            pr[f'{c}.{p}'] = float(spearmanr(a, b)[0])
    NUM['param_recovery'] = pr

    # ----------------------------------------------------------------------------- phenotypes
    BOOT = _load_json(os.path.join(RES, 'boot.json'))
    bt = {}
    for r in BOOT:
        bt.setdefault((short(r['model']), r['cls']), []).append(r['u'])
    ph = []
    for m in ORDER:
        mm = next(k[0] for k in full if short(k[0]) == m)
        for c in ('SB', 'BL', 'TD'):
            r = full[(mm, c)]
            th, sig, lam, tau = ic.split_u(c, r['u'])
            U = [ic.split_u(c, u) for u in bt[(m, c)]]
            row = dict(m=m, cls=c, sigma=sig, lapse=lam, tau=tau)
            for p in ic.PNAMES[c]:
                v = [u[0][p] for u in U]
                row[p] = th[p]; row[p + '_lo'] = float(np.percentile(v, 2.5)); row[p + '_hi'] = float(np.percentile(v, 97.5))
            if c in ('BL', 'TD'):
                for d in (0.5, 0.95):
                    v = [ic.gamma_of(u[0], d) for u in U]
                    row[f'g{d}'] = ic.gamma_of(th, d); row[f'g{d}_lo'] = float(np.percentile(v, 2.5)); row[f'g{d}_hi'] = float(np.percentile(v, 97.5))
            ph.append(row)
    PH = pd.DataFrame(ph)
    PH.to_csv(os.path.join(OUT, 'phenotypes.csv'), index=False)
    bl = PH[PH.cls == 'BL']
    NUM['gamma_BL_med'] = dict(d05=float(bl['g0.5'].median()), d095=float(bl['g0.95'].median()),
                               n_ge_09=int(((bl['g0.5'] >= 0.9) & (bl['g0.95'] >= 0.9)).sum()))
    sb = PH[PH.cls == 'SB']
    weights = sb.loc[sb_weight_reportable(sb['alpha'])]
    NUM['SB_w_n'] = len(weights)
    NUM['SB_w_pos'] = int((weights.w > 0).sum())
    NUM['SB_w_ci_pos'] = int((weights.w_lo > 0).sum())
    NUM['SB_w_med'] = float(weights.w.median())
    NUM['SB_alpha_n'] = len(sb)
    NUM['SB_alpha_med'] = float(sb.alpha.median())
    NUM['SB_k_med'] = float(sb.k.median()); NUM['SB_k_ci_excl0'] = int(((sb.k_lo > 0) | (sb.k_hi < 0)).sum())

    # ----------------------------------------------------------------------------- deterministic maps
    PHS = _load_json(os.path.join(RES, 'phase.json')) + _load_json(os.path.join(RES, 'phase2.json'))
    bis = []
    for r in PHS:
        bi = [x['delta'] for x in r['rows'] if abs(x['lo'][0] - x['hi'][0]) > 0.05]
        bis.append(dict(m=short(r['model']), cls=r['cls'], N=r['N'], Np=r['Np'], bistable_from=min(bi) if bi else None,
                        bistable_to=max(bi) if bi else None, n_bi=len(bi),
                        xH_05=float(np.interp(0.5, [x['delta'] for x in r['rows']], [x['hi'][0] for x in r['rows']])),
                        xH_095=float(np.interp(0.95, [x['delta'] for x in r['rows']], [x['hi'][0] for x in r['rows']]))))
    BI = pd.DataFrame(bis)
    BI.to_csv(os.path.join(OUT, 'phase_summary.csv'), index=False)
    NUM['bistable'] = {f"{c}_N{N}" + ('_Np2' if Np else ''): [f"{r.m} ({r.bistable_from:.2f}-{r.bistable_to:.2f})" for r in BI[(BI.cls == c) & (BI.N == N) & (BI.Np.fillna(0) == (Np or 0)) & (BI.n_bi > 0)].itertuples()]
                       for c, N, Np in [('SB', 2, None), ('SB', 4, None), ('BL', 2, None), ('BL', 4, None), ('BL', 4, 2.0), ('TD', 2, None), ('TD', 4, None)]}

    # ----------------------------------------------------------------------------- closed loop
    SIM = _load_json(os.path.join(RES, 'sim.json'))
    sim = {(short(r['model']), r['cls'], r['N'], r['delta'], r['pre'], r['Np']): r for r in SIM}
    rows = []
    for o in S[S.block != 'A'].itertuples():
        pre = o.pre if o.block in 'BF' else 'none'
        for c in CL + ['BLN2']:
            cc, Np = ('BL', 2.0) if c == 'BLN2' else (c, None)
            if c == 'BLN2' and o.N == 2:
                continue
            r = sim[o.m, cc, o.N, o.delta, pre, Np]
            ca, ha = np.array(r['coop_all']), np.array(r['healthy_all'])
            rows.append(dict(m=o.m, block=o.block, sid=o.sid, N=o.N, delta=o.delta, pre=pre, cls=c, obs=o.coop, pred=float(ca.mean()),
                             lo=float(np.quantile(ca, 0.05)), hi=float(np.quantile(ca, 0.95)), hobs=o.healthy, hpred=float(ha.mean()),
                             hlo=float(np.quantile(ha, 0.05)), hhi=float(np.quantile(ha, 0.95)), pct=float((ca < o.coop).mean())))
    CLP = pd.DataFrame(rows)
    CLP['err'] = (CLP.obs - CLP.pred).abs(); CLP['herr'] = (CLP.hobs - CLP.hpred).abs()
    CLP['cov'] = (CLP.obs >= CLP.lo) & (CLP.obs <= CLP.hi); CLP['hcov'] = (CLP.hobs >= CLP.hlo) & (CLP.hobs <= CLP.hhi)
    CLP.to_csv(os.path.join(OUT, 'closed_loop.csv'), index=False)
    cl = {}
    for c in CL + ['BLN2']:
        for g, q in (('N2', CLP[(CLP.cls == c) & (CLP.N == 2)]), ('N4', CLP[(CLP.cls == c) & (CLP.N == 4)])):
            if len(q) == 0:
                continue
            lv = q.groupby('m')[['obs', 'pred']].mean()
            cl[f'{c}_{g}'] = dict(err=float(q.err.mean()), herr=float(q.herr.mean()), cov=float(q['cov'].mean()), hcov=float(q.hcov.mean()),
                                 rho=float(spearmanr(q.obs, q.pred)[0]), hrho=float(spearmanr(q.hobs, q.hpred)[0]),
                                 r_model=float(pearsonr(lv.obs, lv.pred)[0]), r_model_ci=boot_r(lv.obs, lv.pred),
                                 rho_model=float(spearmanr(lv.obs, lv.pred)[0]),
                                 mae_model=float((lv.obs - lv.pred).abs().mean()), bias=float((lv.obs - lv.pred).mean()),
                                 n_under=int((lv.obs > lv.pred).sum()), n=int(len(q)))
    NUM['closed_loop'] = cl
    # history effect predicted (2x2 at three horizons) vs observed
    hx = {}
    q = CLP[(CLP.N == 2) & CLP.pre.isin(['coop', 'defect', 'defectH', 'coopD']) & CLP.delta.isin([0.5, 0.8, 0.95])]
    for c in CL:
        t = q[q.cls == c].groupby(['m', 'pre'])[['obs', 'pred']].mean().unstack()
        eo = ((t['obs']['coop'] + t['obs']['coopD']) - (t['obs']['defect'] + t['obs']['defectH'])) / 2
        ep = ((t['pred']['coop'] + t['pred']['coopD']) - (t['pred']['defect'] + t['pred']['defectH'])) / 2
        io = (t['obs']['coop'] - t['obs']['defectH']) - (t['obs']['coopD'] - t['obs']['defect'])
        ip = (t['pred']['coop'] - t['pred']['defectH']) - (t['pred']['coopD'] - t['pred']['defect'])
        hx[c] = dict(obs=float(eo.mean()), pred=float(ep.mean()), r=float(pearsonr(eo, ep)[0]), inter_obs=float(io.mean()), inter_pred=float(ip.mean()))
    NUM['hist_pred'] = hx
    # horizon slope predicted vs observed in block B
    hz = {}
    qb = CLP[CLP.block == 'B']
    for c in CL:
        t = qb[qb.cls == c].groupby(['m', 'delta'])[['obs', 'pred']].mean()
        so = t.obs.unstack().apply(lambda r_: np.polyfit(r_.index.values, r_.values, 1)[0], axis=1)
        sp2 = t.pred.unstack().apply(lambda r_: np.polyfit(r_.index.values, r_.values, 1)[0], axis=1)
        hz[c] = dict(obs=float(so.mean()), pred=float(sp2.mean()))
    NUM['horizon_pred'] = hz

    # ----------------------------------------------------------------------------- persistence of the history effect
    q = L[L.block.isin(['B', 'F']) & L.delta.isin([0.5, 0.8, 0.95])].copy()
    q['hist'] = q.pre.map({'coop': 'C', 'coopD': 'C', 'defect': 'D', 'defectH': 'D'})
    q['seg'] = pd.cut(q.t, [3, 8, 13, 18, 24], labels=['r1-5', 'r6-10', 'r11-15', 'r16-20'])
    g = q.groupby(['m', 'seg', 'hist'], observed=True).y.mean().unstack()
    e = (g['C'] - g['D']).unstack()
    NUM['hist_seg_obs'] = {c: dict(mean=float(e[c].mean()), p=wil(e[c]), n_pos=int((e[c] > 0).sum())) for c in e.columns}
    NUM['hist_seg_pred'] = {}
    for c in CL:
        d = {}
        for r in SIM:
            if r['cls'] == c and r['N'] == 2 and r['pre'] in ('coop', 'coopD', 'defect', 'defectH') and r['delta'] in (0.5, 0.8, 0.95) and r['Np'] is None:
                d.setdefault(r['model'], {}).setdefault(r['pre'], []).append(np.array(r['traj_mean']))
        tr = []
        for m, v in d.items():
            mm = {k: np.mean(x, 0) for k, x in v.items()}
            tr.append(((mm['coop'] + mm['coopD']) - (mm['defect'] + mm['defectH'])) / 2)
        tr = np.mean(tr, 0)
        NUM['hist_seg_pred'][c] = [float(tr[i:i + 5].mean()) for i in (0, 5, 10, 15)]
    NUM['bias_by_block'] = {c: {b: dict(obs=float(x.obs.mean()), pred=float(x.pred.mean()), cov=float(x['cov'].mean()))
                                for b, x in CLP[CLP.cls == c].groupby('block')} for c in CL + ['BLN2']}

    # ----------------------------------------------------------------------------- robustness additions
    CI = {}
    CI['probe_05_099'] = bci(pm[0.99] - pm[0.5]); CI['probe_02_05'] = bci(pm[0.5] - pm[0.2])
    CI['probe_N'] = bci(probe_delta)
    CI['first_N_commons'] = bci(f1['D'] - f1['A']); CI['first_N_fishery'] = bci(f1['C'] - f1['E'])
    CI['B_095_05'] = bci(sp_[0.95] - sp_[0.5])
    for nm, tab in (('first', first), ('session', cell)):
        CI[f'hist_{nm}'] = bci(((tab['coop'] + tab['coopD']) - (tab['defect'] + tab['defectH'])) / 2)
        CI[f'inter_{nm}'] = bci((tab['coop'] - tab['defectH']) - (tab['coopD'] - tab['defect']))
        CI[f'start_{nm}'] = bci(((tab['coop'] + tab['defectH']) - (tab['coopD'] + tab['defect'])) / 2)
    CI['cond_H_o0'] = bci(sub[(sub.state == 'H') & np.isclose(sub.o_prev.astype(float), 0)].groupby(['m', 'block']).y.mean().unstack().pipe(lambda q: q['C'] - q['E']))
    CI['cond_H_o1'] = bci(sub[(sub.state == 'H') & np.isclose(sub.o_prev.astype(float), 1)].groupby(['m', 'block']).y.mean().unstack().pipe(lambda q: q['C'] - q['E']))
    NUM['ci'] = CI
    # slope of conditional response on fraction of others (healthy state), per block
    rs = {}
    q4 = L[(~L['first']) & (L.state == 'H') & L.block.isin(['E', 'C', 'D'])]
    sl = {b: q4[q4.block == b].groupby('m').apply(lambda g: np.polyfit(g.o_prev.astype(float), g.y, 1)[0], include_groups=False) for b in 'ECD'}
    for b in 'ECD':
        rs[b] = dict(mean=float(sl[b].mean()), ci=bci(sl[b]))
    rs['C_minus_E'] = dict(mean=float((sl['C'] - sl['E']).mean()), p=wil(sl['C'] - sl['E']), ci=bci(sl['C'] - sl['E']))
    NUM['resp_slope'] = rs
    # Holm adjustment over the family of model-free tests reported in Results
    fam = dict(hist_first=NUM['hx2']['first']['hist_p'], inter_first=NUM['hx2']['first']['inter_p'], start_first=NUM['hx2']['first']['start_p'],
               hist_session=NUM['hx2']['session']['hist_p'], inter_session=NUM['hx2']['session']['inter_p'], start_session=NUM['hx2']['session']['start_p'],
               probe_02_05=NUM['probe_02_05_p'], probe_05_099=NUM['probe_05_099_p'], probe_N=NUM['probe_N_p'], B_095_05=NUM['B_095_05_p'],
               first_N_commons=NUM['first_N']['commons'][1], first_N_fishery=NUM['first_N']['fishery'][1],
               hist_last5=NUM['hist_seg_obs']['r16-20']['p'], slope_C_minus_E=rs['C_minus_E']['p'], validity_bias=NUM['validity']['bias_p'])
    ks = sorted(fam, key=fam.get); holm = {}; run_ = 0.0
    for i, k in enumerate(ks):
        run_ = max(run_, min(1.0, (len(ks) - i) * fam[k])); holm[k] = run_
    NUM['holm'] = {k: dict(p=fam[k], p_holm=holm[k]) for k in fam}
    # baselines for the society ranking: raw calibration mean, and leave-one-model-out range of r
    calm = L[L.block == 'A'].groupby('m').y.mean()
    for g_, Nn in (('N2', 2), ('N4', 4)):
        lv = CLP[(CLP.cls == 'SB') & (CLP.N == Nn)].groupby('m').obs.mean()
        NUM['closed_loop'][f'raw_{g_}'] = dict(r_model=float(pearsonr(calm.reindex(lv.index), lv)[0]), r_model_ci=boot_r(calm.reindex(lv.index).values, lv.values))
        for c in CL + (['BLN2'] if Nn == 4 else []):
            lv2 = CLP[(CLP.cls == c) & (CLP.N == Nn)].groupby('m')[['obs', 'pred']].mean()
            loo = [pearsonr(lv2.drop(m).obs, lv2.drop(m).pred)[0] for m in lv2.index]
            NUM['closed_loop'][f'{c}_{g_}']['r_loo'] = [float(min(loo)), float(max(loo))]
    # CRPS of session outcomes and interval width, per class and block
    crps = []
    for o in S[S.block != 'A'].itertuples():
        pre = o.pre if o.block in 'BF' else 'none'
        for c in CL + ['BLN2']:
            cc, Np = ('BL', 2.0) if c == 'BLN2' else (c, None)
            if c == 'BLN2' and o.N == 2:
                continue
            r = sim[o.m, cc, o.N, o.delta, pre, Np]
            x = np.array(r['coop_all'])
            xs_ = np.sort(x); n_ = len(xs_)
            e2 = 2 * np.sum((2 * np.arange(1, n_ + 1) - n_ - 1) * xs_) / n_ ** 2
            crps.append(dict(m=o.m, block=o.block, cls=c, crps=float(np.abs(x - o.coop).mean() - 0.5 * e2),
                             width=float(np.quantile(x, 0.95) - np.quantile(x, 0.05))))
    CR = pd.DataFrame(crps)
    cov_tab = CLP.groupby(['cls', 'block'])['cov'].mean().unstack()
    wid_tab = CR.groupby(['cls', 'block']).width.mean().unstack()
    crps_tab = CR.groupby(['cls', 'block']).crps.mean().unstack()
    pd.concat(dict(coverage=cov_tab, width=wid_tab, crps=crps_tab), axis=1).to_csv(os.path.join(OUT, 'closed_loop_by_block.csv'))
    NUM['crps'] = {c: float(CR[CR.cls == c].crps.mean()) for c in CL + ['BLN2']}
    NUM['crps_N2'] = {c: float(CR[(CR.cls == c) & CR.block.isin(['B', 'E', 'F'])].crps.mean()) for c in CL}
    NUM['crps_N4'] = {c: float(CR[(CR.cls == c) & CR.block.isin(['C', 'D'])].crps.mean()) for c in CL + ['BLN2']}
    NUM['width_SB'] = float(CR[CR.cls == 'SB'].width.mean())

    # ----------------------------------------------------------------------------- summary metadata
    NUM['vh_ctx'] = int(len(V))
    NUM['n_holm'] = len(fam)
    counts = {len(r['coop_all']) for r in SIM}
    if len(counts) != 1 or 0 in counts:
        raise ValueError('Missing or inconsistent simulation counts')
    NUM['n_sim'] = counts.pop()
    by_fit = {f'{short(m)}|{c}': random_starts(r) for (m, c), r in full.items()}
    NUM['nstart_by_fit'] = by_fit
    counts = set(by_fit.values())
    NUM['nstart_full'] = counts.pop() if len(counts) == 1 else None
    NUM['four_obs'] = float(CLP[(CLP.cls == 'SB') & (CLP.N == 4)].obs.mean())
    dc = cs['D'] - cs['C']; NUM['D_minus_C_npos'] = int((dc > 0).sum())
    NUM['n_phase_maps'] = len(PHS)
    NUM['phase_maxdiff'] = max(abs(lo - hi) for r in PHS for x in r['rows'] for lo, hi in zip(x['lo'], x['hi']))
    imp = [r['nll_first'] - r['nll'] for r in full.values() if 'nll_first' in r]
    NUM['optcheck_n_changed'] = sum(i > 0.1 for i in imp) if imp else None
    NUM['optcheck_max'] = float(max(imp)) if imp else None
    NUM['optcheck_all'] = {f"{short(m)}|{c}": float(r['nll_first'] - r['nll']) for (m, c), r in full.items() if 'nll_first' in r}
    vf = os.path.join(RES, 'optcheck_verify5.json')
    NUM['optcheck_final'] = float(max(max(o['improvement'] for o in _load_json(vf)), 0.0)) if os.path.exists(vf) else None

    # ----------------------------------------------------------------------------- group size
    GS = _load_json(os.path.join(RES, 'gsize.json'))
    gs = []
    for g in GS:
        m = short(g['model'])
        row = dict(m=m, NpD=g['fit']['D'], NpC=g['fit']['C'])
        for b in ('C', 'D'):
            pf = g['prof_free'][b]
            best = max(pf, key=lambda x: x['ll'])
            trueN = max(g['refit_b'][b]['ll'], [x['ll'] for x in pf if x['Np'] == 4.0][0])
            row.update({f'Npfree_{b}': best['Np'], f'llfree_best_{b}': best['ll'], f'llfree_2_{b}': [x['ll'] for x in pf if x['Np'] == 2.0][0],
                        f'llfree_true_{b}': trueN})
        row.update({k.replace(':', '_').replace('->', 'to'): v for k, v in g['transfer'].items()})
        gs.append(row)
    GSd = pd.DataFrame(gs).set_index('m').reindex(ORDER)
    GSd.to_csv(os.path.join(OUT, 'groupsize.csv'))
    NUM['gs'] = dict(NpD_med=float(GSd.NpD.median()), NpC_med=float(GSd.NpC.median()),
                     NpD_rng=[float(GSd.NpD.min()), float(GSd.NpD.max())], NpC_rng=[float(GSd.NpC.min()), float(GSd.NpC.max())],
                     n_fixed_175_235=int(((GSd[['NpD', 'NpC']] >= 1.75) & (GSd[['NpD', 'NpC']] <= 2.35)).sum().sum()),
                     n_free_175_25=int(((GSd[['Npfree_D', 'Npfree_C']] >= 1.75) & (GSd[['Npfree_D', 'Npfree_C']] <= 2.5)).sum().sum()),
                     free_2_minus_true=float(np.mean([(GSd[f'llfree_2_{b}'] - GSd[f'llfree_true_{b}']).mean() for b in 'CD'])),
                     free_2_better=int(sum(((GSd[f'llfree_2_{b}'] - GSd[f'llfree_true_{b}']) > 0).sum() for b in 'CD')),
                     free_2_minus_true_p=wil(((GSd['llfree_2_C'] - GSd['llfree_true_C']) +
                                              (GSd['llfree_2_D'] - GSd['llfree_true_D'])) / 2))
    FZ = _load_json(os.path.join(RES, 'falsify.json'))
    fz = pd.DataFrame([dict(m=short(z['model']), gen=z['gen'], rep=z['rep'], Np_fixed=z['Np_hat'], Np_free=z['Np_hat_free']) for z in FZ])
    fz.to_csv(os.path.join(OUT, 'falsify.csv'), index=False)
    NUM['falsify'] = {g: dict(fixed_med=float(q.Np_fixed.median()), fixed_in=int(((q.Np_fixed >= 1.75) & (q.Np_fixed <= 2.35)).sum()),
                              fixed_gt235=int((q.Np_fixed > 2.35).sum()), fixed_min=float(q.Np_fixed.min()), free_med=float(q.Np_free.median()),
                              free_in=int(((q.Np_free >= 1.75) & (q.Np_free <= 2.5)).sum()), n=int(len(q)))
                      for g, q in fz.groupby('gen')}

    # ----------------------------------------------------------------------------- per-decision predictions
    pred = []
    for (m, c), r in full.items():
        files = sorted(glob.glob(os.path.join(RAW, f'llm_{m}_*.json'))) + [os.path.join(NEW, f'llm_{m}_F.json')]
        Dm = ic.load_model_data(files)
        for b in ('A', 'B', 'E', 'F', 'C', 'D'):
            for Np in ([None, 2.0] if (c == 'BL' and b in 'CD') else [None]):
                ll, n, ob, pr_ = ic.evaluate(c, r['u'], Dm[b], Np=Np)
                for o_, p_ in zip(ob, pr_):
                    pred.append((short(m), c + ('_Np2' if Np else ''), b, float(o_), float(p_)))
    pd.DataFrame(pred, columns=['m', 'cls', 'block', 'obs', 'pred']).to_csv(os.path.join(OUT, 'predictions.csv'), index=False)

    with open(os.path.join(OUT, 'numbers.json'), 'w') as fh:
        json.dump(NUM, fh, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    print('numbers written', len(NUM))


if __name__ == '__main__':
    main()

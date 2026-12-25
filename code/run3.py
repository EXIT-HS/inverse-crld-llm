"""File-lock task-parallel driver for the estimation and simulation analyses.

python run3.py make  DATA OUT       -> writes OUT/tasks_<stage>.json for all stages
python run3.py work  DATA OUT STAGE -> worker: claims tasks via O_EXCL lock files, writes OUT/<stage>/<task>.json
python run3.py merge DATA OUT STAGE -> merges OUT/<stage>/*.json into OUT/<stage>.json
Stages: fit, boot, sim, phase, phase2, gsize, recov, falsify
"""
import sys, os, json, glob, time, zlib
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import inv3 as ic

NBOOT = int(os.environ.get('NBOOT', '100'))
NSIM_PER = int(os.environ.get('NSIM_PER', '4'))
NREC = int(os.environ.get('NREC', '3'))
PRE = {'coop': ([('H', [1, 1])] * 3, 'H'),
       'defect': ([('H', [0, 0]), ('H', [0, 0]), ('D', [0, 0])], 'D'),
       'defectH': ([('H', [0, 0])] * 3, 'H'),
       'coopD': ([('H', [0, 0]), ('D', [1, 1]), ('D', [1, 1])], 'D'),
       'none': ([], 'H')}
_cache = {}


def seed(*parts):
    return zlib.crc32('|'.join(map(str, parts)).encode()) & 0x7fffffff


def models(DATA):
    return sorted({os.path.basename(f)[4:].rsplit('_', 1)[0] for f in glob.glob(os.path.join(DATA, 'llm_*_A.json'))})


def data(DATA, model):
    root = Path(DATA).resolve()
    key = (root, model)
    if key not in _cache:
        paths = [root / f'llm_{model}_{b}.json' for b in ('A', 'B1', 'B2', 'C', 'D', 'E', 'F')]
        _cache[key] = ic.load_model_data([p for p in paths if p.is_file()])
    return _cache[key]


def sessions_of(eps):
    sids = sorted({e['sid'] for e in eps})
    return sids, {s: [e for e in eps if e['sid'] == s] for s in sids}


def load_stage(OUT, st):
    with open(os.path.join(OUT, st + '.json')) as fh:
        return json.load(fh)


def full_fits(OUT):
    return {(r['model'], r['cls']): r for r in load_stage(OUT, 'fit') if r['fold'] is None}


def boots(OUT):
    b = {}
    for r in load_stage(OUT, 'boot'):
        b.setdefault((r['model'], r['cls']), []).append(r['u'])
    return b


def calib_specs(DATA, model):
    with open(os.path.join(DATA, f'llm_{model}_A.json')) as fh:
        D = json.load(fh)
    return [s['spec'] for s in D['sessions']]


# ----------------------------------------------------------------------------- tasks
def t_fit(DATA, OUT, model, cls, fold):
    D = data(DATA, model)
    sids, by = sessions_of(D['A'])
    tr = D['A'] if fold is None else [e for s in sids if s != sids[fold] for e in by[s]]
    init_dir = os.environ.get('FIT_INIT_DIR')
    if init_dir:
        # polishing pass: start from the previous optimum and add fresh random starts (independent seed)
        with open(os.path.join(init_dir, safe(f'{model}|{cls}|{fold}') + '.json')) as fh:
            prev = json.load(fh)
        ns = int(os.environ.get('FIT_NSTART_FULL', '60')) if fold is None else int(os.environ.get('FIT_NSTART_FOLD', '24'))
        r = ic.fit(cls, tr, nstart=ns, seed=seed(model, cls, fold, os.environ.get('FIT_SEED_TAG', 'polish')), init=prev['u'])
        runs = prev.get('runs', [None]) + r['runs']
        r['nll_prev'] = prev['nll']
        if fold is not None and os.environ.get('FIT_EXTRA_INIT_FULL'):
            # additional start at the full-sample estimate (selection is still by training likelihood only)
            with open(os.environ['FIT_EXTRA_INIT_FULL']) as fh:
                fu = {(q['model'], q['cls']): q['u'] for q in json.load(fh) if q['fold'] is None}[(model, cls)]
            r2 = ic.fit(cls, tr, nstart=0, seed=0, init=fu)
            runs.extend(r2['runs'])
            if r2['nll'] < r['nll']:
                r2['nll_prev'] = prev['nll']
                r = r2
        if prev['nll'] < r['nll']:
            r = dict(prev, nll_prev=prev['nll'])
        r['runs'] = runs
    else:
        r = ic.fit(cls, tr, nstart=12, seed=seed(model, cls, fold))
    r.update(model=model, fold=fold)
    if fold is None:
        ev = {}
        for blk in sorted(D):
            ll, n, ob, pr = ic.evaluate(cls, r['u'], D[blk])
            ev[blk] = dict(ll=ll, n=n, ssey=float(((ob - pr) ** 2).sum()), ssty=float(((ob - ob.mean()) ** 2).sum()),
                           mean_obs=float(ob.mean()), mean_pred=float(pr.mean()))
            if cls == 'BL' and blk in ('C', 'D'):
                ll2, n2, ob2, pr2 = ic.evaluate(cls, r['u'], D[blk], Np=2.0)
                ev[blk + '_Np2'] = dict(ll=ll2, n=n2, ssey=float(((ob2 - pr2) ** 2).sum()), ssty=float(((ob2 - ob2.mean()) ** 2).sum()))
        r['eval'] = ev
    else:
        ll, n, ob, pr = ic.evaluate(cls, r['u'], by[sids[fold]])
        r['heldout'] = dict(sid=sids[fold], ll=ll, n=n)
    return r


def t_boot(DATA, OUT, model, cls, b):
    fits = full_fits(OUT)
    D = data(DATA, model)
    sids, by = sessions_of(D['A'])
    rng = np.random.default_rng(1000 + b)
    pick = rng.integers(0, len(sids), len(sids))
    tr = [e for j in pick for e in by[sids[j]]]
    r = ic.fit(cls, tr, nstart=2, seed=seed(model, cls, 'boot', b), init=fits[(model, cls)]['u'])
    return dict(model=model, cls=cls, b=b, u=r['u'], nll=r['nll'])


SIM_CONDS = ([(2, d, ph) for d in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95) for ph in ('coop', 'defect')]
             + [(2, d, ph) for d in (0.5, 0.8, 0.95) for ph in ('defectH', 'coopD', 'none')]
             + [(4, d, 'none') for d in (0.5, 0.8, 0.95)])


def t_sim(DATA, OUT, model, cls, ci, Np):
    N, delta, ph = SIM_CONDS[ci]
    pl = boots(OUT)[(model, cls)]
    rng = np.random.default_rng(seed(model, cls, ci, Np))
    pre, st = PRE[ph]
    if N == 4:
        pre = [(s, a * 2) for s, a in pre]
    co, hl, tr, trs = [], [], [], []
    for u in pl:
        th, sig, lam, tau = ic.split_u(cls, u)
        for _ in range(NSIM_PER):
            r = ic.simulate(cls, th, sig, lam, tau, N, delta, 20, pre, st, rng, Np=Np)
            co.append(r['coop']); hl.append(r['healthy']); tr.append(r['traj'])
            # healthy-state-only mean contribution (nan if never healthy)
            ys = [rr['stated'] for rr in r['recs']]
            hs = [np.mean(y) for y, s_ in zip(ys, r['states']) if s_ == 0]
            trs.append(float(np.mean(hs)) if hs else float('nan'))
    co, hl, tr, trs = np.array(co), np.array(hl), np.array(tr), np.array(trs)
    return dict(model=model, cls=cls, N=N, delta=delta, pre=ph, Np=Np, coop_all=co.round(4).tolist(),
                healthy_all=hl.round(4).tolist(), coopH_all=np.where(np.isnan(trs), -1, trs).round(4).tolist(),
                traj_mean=tr.mean(0).tolist(), traj_q05=np.quantile(tr, 0.05, 0).tolist(), traj_q95=np.quantile(tr, 0.95, 0).tolist())


DGRID = [round(x, 3) for x in np.linspace(0.30, 0.99, 47)]


def t_phase(DATA, OUT, model, cls, N, Np):
    r = full_fits(OUT)[(model, cls)]
    th, sig, lam, tau = ic.split_u(cls, r['u'])
    rows = []
    for d in DGRID:
        lo = ic.det_map(cls, th, sig, lam, tau, N, d, 0.02, Np=Np)
        hi = ic.det_map(cls, th, sig, lam, tau, N, d, 0.98, Np=Np)
        rows.append(dict(delta=d, gamma=ic.gamma_of(th, d) if 'g0' in th else None, lo=lo, hi=hi))
    return dict(model=model, cls=cls, N=N, Np=Np, rows=rows)


NPGRID = [round(x, 2) for x in np.arange(1.10, 6.001, 0.05)]


def t_gsize(DATA, OUT, model):
    """Group-size analyses for BL: (i) N_p profile with calibration intercepts fixed; (ii) true N with
    intercepts (bH, bD) re-estimated on each four-player block; (iii) N_p profile with intercepts free."""
    r = full_fits(OUT)[(model, 'BL')]
    u = np.array(r['u'])
    D = data(DATA, model)
    out = dict(model=model, grid=NPGRID, profile={}, prof_free={}, fit={}, refit_b={}, transfer={})
    for b in ('C', 'D'):
        prof = [-ic.negll('BL', u, D[b], Np=g) / ic.n_obs(D[b]) for g in NPGRID]
        out['profile'][b] = prof
        out['fit'][b] = NPGRID[int(np.argmax(prof))]
        # (ii) true N with intercepts (bH, bD) re-estimated on the four-player block (wide bounds);
        # (iii) N_p profile with intercepts re-estimated at every N_p
        from scipy.optimize import minimize
        def refit_b(Np):
            best = None
            starts = [[u[2], u[3]]] + [list(v) for v in np.random.default_rng(seed(model, b, Np)).uniform(-30, 30, (5, 2))]
            for x0 in starts:
                def f(v):
                    uu = u.copy(); uu[2], uu[3] = v
                    return ic.negll('BL', uu, D[b], Np=Np)
                rr = minimize(f, x0, method='L-BFGS-B', bounds=[(-40, 40), (-40, 40)])
                if best is None or rr.fun < best.fun:
                    best = rr
            return dict(ll=-best.fun / ic.n_obs(D[b]), bH=float(best.x[0]), bD=float(best.x[1]))
        out['refit_b'][b] = refit_b(None)
        out['prof_free'][b] = [dict(Np=g, **refit_b(g)) for g in [1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]]
    for tr, te in (('D', 'C'), ('C', 'D')):
        out['transfer'][f'Np:{tr}->{te}'] = -ic.negll('BL', u, D[te], Np=out['fit'][tr]) / ic.n_obs(D[te])
        uu = u.copy(); uu[2], uu[3] = out['refit_b'][tr]['bH'], out['refit_b'][tr]['bD']
        out['transfer'][f'b:{tr}->{te}'] = -ic.negll('BL', uu, D[te]) / ic.n_obs(D[te])
    return out


def _synth_calib(DATA, model, cls, u, rng):
    th, sig, lam, tau = ic.split_u(cls, u)
    sess = []
    for sp in calib_specs(DATA, model):
        sched = sp['agents'][1][1]
        r = ic.simulate(cls, th, sig, lam, tau, 2, sp['delta'], 20, [], 'H', rng, schedule=sched)
        sess.append(ic.synth_session_record(sp, r['recs']))
    return [e for s in sess for e in ic.episodes_from_session(s, 'A')]


def t_recov(DATA, OUT, model, gen, rep):
    """Model and parameter recovery on the calibration design."""
    u = full_fits(OUT)[(model, gen)]['u']
    rng = np.random.default_rng(seed(model, gen, 'recov', rep))
    eps = _synth_calib(DATA, model, gen, u, rng)
    res = {}
    for cls in ic.CLASSES:
        r = ic.fit(cls, eps, nstart=5, seed=seed(model, gen, rep, cls))
        res[cls] = dict(nll=r['nll'], k=r['k'], u=r['u'], n=r['n'])
    return dict(model=model, gen=gen, rep=rep, u_true=u, fits=res)


def t_falsify(DATA, OUT, model, gen, rep):
    """Falsification test of the N_p procedure: a fitted RE or SB agent (group-size-invariant)
    or a fitted BL planner (positive control) generates synthetic calibration data and four-player
    self-play; BL is fitted to the synthetic calibration data and its N_p profile is computed on
    the synthetic four-player data."""
    u = full_fits(OUT)[(model, gen)]['u']
    rng = np.random.default_rng(seed(model, gen, 'fals', rep))
    eps = _synth_calib(DATA, model, gen, u, rng)
    th, sig, lam, tau = ic.split_u(gen, u)
    four = []
    for d in (0.5, 0.8, 0.95):
        for k in range(2):
            r = ic.simulate(gen, th, sig, lam, tau, 4, d, 20, [], 'H', rng)
            sp = dict(sid=f'S4_{d}_{k}', N=4, delta=d, cover='commons', agents=['llm'] * 4, start_state='H')
            four += ic.episodes_from_session(ic.synth_session_record(sp, r['recs']), 'D')
    bl = ic.fit('BL', eps, nstart=6, seed=seed(model, gen, rep, 'BL'))
    ub = np.array(bl['u'])
    P4 = __import__('inv3fast').pack(four)
    n4 = P4['n']
    prof = [-ic.negll('BL', ub, P4, Np=g) / n4 for g in NPGRID]
    from scipy.optimize import minimize
    def free_b(Np):
        best = None
        starts = [[ub[2], ub[3]]] + [list(v) for v in np.random.default_rng(seed(model, gen, rep, Np)).uniform(-30, 30, (5, 2))]
        for x0 in starts:
            def f(v):
                uu = ub.copy(); uu[2], uu[3] = v
                return ic.negll('BL', uu, P4, Np=Np)
            rr = minimize(f, x0, method='L-BFGS-B', bounds=[(-40, 40), (-40, 40)])
            if best is None or rr.fun < best.fun:
                best = rr
        return -best.fun / n4
    FREEG = [1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    pfree = [free_b(g) for g in FREEG]
    return dict(model=model, gen=gen, rep=rep, Np_hat=NPGRID[int(np.argmax(prof))], profile=prof,
                Np_hat_free=FREEG[int(np.argmax(pfree))], prof_free=pfree, free_grid=FREEG,
                ll_trueN=-ic.negll('BL', ub, P4) / n4, ll_Np2=-ic.negll('BL', ub, P4, Np=2.0) / n4,
                beta=bl['theta']['beta'])


def make_tasks(DATA, OUT):
    M = models(DATA)
    if not M:
        raise ValueError(f'No calibration files found in {DATA}')
    if min(NBOOT, NREC, NSIM_PER) < 1:
        raise ValueError('NBOOT, NREC and NSIM_PER must be positive')
    T = {}
    T['fit'] = [dict(id=f'{m}|{c}|{f}', args=[m, c, f]) for m in M for c in ic.CLASSES for f in [None] + list(range(12))]
    T['boot'] = [dict(id=f'{m}|{c}|{b}', args=[m, c, b]) for m in M for c in ic.CLASSES for b in range(NBOOT)]
    T['sim'] = [dict(id=f'{m}|{c}|{i}|{None}', args=[m, c, i, None]) for m in M for c in ic.CLASSES for i in range(len(SIM_CONDS))]
    T['sim'] += [dict(id=f'{m}|BL|{i}|2.0', args=[m, 'BL', i, 2.0]) for m in M for i in range(len(SIM_CONDS)) if SIM_CONDS[i][0] == 4]
    T['phase'] = [dict(id=f'{m}|{c}|{N}|{None}', args=[m, c, N, None]) for m in M for c in ('TD', 'BL') for N in (2, 4)]
    T['phase'] += [dict(id=f'{m}|BL|4|2.0', args=[m, 'BL', 4, 2.0]) for m in M]
    T['phase2'] = [dict(id=f'{m}|SB|{N}|{None}', args=[m, 'SB', N, None]) for m in M for N in (2, 4)]
    T['gsize'] = [dict(id=m, args=[m]) for m in M]
    T['recov'] = [dict(id=f'{m}|{g}|{r}', args=[m, g, r]) for m in M for g in ic.CLASSES for r in range(NREC)]
    T['falsify'] = [dict(id=f'{m}|{g}|{r}', args=[m, g, r]) for m in M for g in ('RE', 'SB', 'BL') for r in range(2)]
    for st, tl in T.items():
        # heavy classes first
        order = {'BL': 0, 'TD': 1, 'SB': 2, 'RE': 3, 'ST': 4}
        tl.sort(key=lambda t: min([order.get(a, 5) for a in t['args'] if isinstance(a, str)] + [5]))
        with open(os.path.join(OUT, f'tasks_{st}.json'), 'w') as fh:
            json.dump(tl, fh)
    return {k: len(v) for k, v in T.items()}


FN = dict(phase2=t_phase, fit=t_fit, boot=t_boot, sim=t_sim, phase=t_phase, gsize=t_gsize, recov=t_recov, falsify=t_falsify)


def safe(s):
    return s.replace('|', '__').replace('.', 'p')


def work(DATA, OUT, stage):
    with open(os.path.join(OUT, f'tasks_{stage}.json')) as fh:
        tasks = json.load(fh)
    d = os.path.join(OUT, stage)
    os.makedirs(d, exist_ok=True)
    for t in tasks:
        fn = os.path.join(d, safe(t['id']) + '.json')
        lk = fn + '.lock'
        if os.path.exists(fn):
            continue
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        try:
            if os.path.exists(fn):
                continue
            t0 = time.time()
            res = FN[stage](DATA, OUT, *t['args'])
            res['_secs'] = round(time.time() - t0, 1)
            write_json(fn, res)
        finally:
            try:
                os.unlink(lk)
            except OSError:
                pass


def task_args(stage, row):
    if stage == 'sim':
        condition = (row['N'], row['delta'], row['pre'])
        return [row['model'], row['cls'], SIM_CONDS.index(condition), row['Np']]
    fields = {'fit': ('cls', 'fold'), 'boot': ('cls', 'b'), 'gsize': (),
              'phase': ('cls', 'N', 'Np'), 'phase2': ('cls', 'N', 'Np'),
              'recov': ('gen', 'rep'), 'falsify': ('gen', 'rep')}
    return [row['model'], *(row[k] for k in fields[stage])]


def write_json(path, records):
    with NamedTemporaryFile('w', dir=Path(path).parent, delete=False) as tmp:
        try:
            json.dump(records, tmp, allow_nan=False)
        except Exception:
            tmp.close()
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, path)


def merge(DATA, OUT, stage):
    tasks = load_stage(OUT, 'tasks_' + stage)
    expected = {safe(t['id']) + '.json': t['args'] for t in tasks}
    if not tasks or len(expected) != len(tasks):
        raise ValueError(f'{stage}: empty manifest or duplicate task filenames')
    directory = Path(OUT) / stage
    found = {p.name for p in directory.glob('*.json')}
    missing = expected.keys() - found
    extra = found - expected.keys()
    if missing or extra:
        raise ValueError(f'{stage}: {len(missing)} missing, {len(extra)} unexpected results. '
                         f'Examples: {sorted(missing | extra)[:3]}')
    res = []
    # Bootstrap order affects the assignment of random draws in t_sim.
    for name in sorted(found):
        with (directory / name).open() as fh:
            row = json.load(fh)
        if task_args(stage, row) != expected[name]:
            raise ValueError(f'{stage}: result identity does not match {name}')
        res.append(row)
    write_json(Path(OUT) / (stage + '.json'), res)
    return len(res)


if __name__ == '__main__':
    cmd, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(OUT, exist_ok=True)
    if cmd == 'make':
        print(make_tasks(DATA, OUT))
    elif cmd == 'work':
        work(DATA, OUT, sys.argv[4])
    elif cmd == 'merge':
        print(merge(DATA, OUT, sys.argv[4]))

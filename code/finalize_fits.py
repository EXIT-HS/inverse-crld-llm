"""Assemble the final calibration fits from all optimisation passes and prepare the final results
directory, reusing downstream results of every (model, class) whose estimate did not change.
Usage: python finalize_fits.py RAW_DIR FINAL_DIR FIRST_DIR FOLD_DIR CANDIDATE_JSONS...
  FIRST_DIR : first-pass fits and task lists, optionally with downstream results
  FOLD_DIR  : directory whose fit.json holds the polished cross-validation folds
  CANDIDATE_JSONS : files with lists of full-fit records {model, cls, u, nll} from further passes
"""
import sys, os, json, shutil
import numpy as np
import inv3 as ic
import run3


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    RAW, FIN, FIRST, FOLD = args[0:4]
    CANDS = args[4:]
    if os.path.isdir(FIN) and os.listdir(FIN):
        raise ValueError('Choose an empty final directory to avoid stale results')
    os.makedirs(FIN, exist_ok=True)
    with open(os.path.join(FIRST, 'fit.json')) as fh:
        records = [r for r in json.load(fh) if r['fold'] is None]
    first = {(r['model'], r['cls']): r for r in records}
    expected = {(m, c) for m in run3.models(RAW) for c in ic.CLASSES}
    if not expected or set(first) != expected or len(first) != len(records):
        raise ValueError('Incomplete or duplicate initial full fits')
    runs = {k: list(r.get('runs', [None])) for k, r in first.items()}
    best = {k: dict(u=list(map(float, r['u'])), nll=r['nll'], src='first') for k, r in first.items()}
    for fn in CANDS:
        with open(fn) as fh:
            cand_recs = json.load(fh)
        for r in cand_recs:
            if r.get('fold') is not None:
                continue
            k = (r['model'], r['cls'])
            for run in r.get('runs', [None]):
                if run not in runs[k]:
                    runs[k].append(run)
            if r['nll'] < best[k]['nll'] - 1e-9:
                best[k] = dict(u=list(map(float, r['u'])), nll=r['nll'], src=os.path.basename(fn))
    recs = []
    for (m, c), b in best.items():
        D = run3.data(RAW, m)
        u = np.array(b['u'])
        nll = ic.negll(c, u, D['A'])
        th, sig, lam, tau = ic.split_u(c, u)
        bnds = ic.BOUNDS[c]
        names = ic.PNAMES[c] + ic.OBS_NAMES
        at_bound = [names[i] for i, (lo, hi) in enumerate(bnds) if min(abs(u[i] - lo), abs(u[i] - hi)) < 1e-3]
        r = dict(cls=c, u=list(map(float, u)), theta=th, sigma=sig, lapse=lam, tau=tau, nll=float(nll), n=ic.n_obs(D['A']), k=len(u),
                 at_bound=at_bound, model=m, fold=None, runs=runs[(m, c)], nll_first=first[(m, c)]['nll'], src=b['src'])
        ev = {}
        for blk in sorted(D):
            ll, n, ob, pr = ic.evaluate(c, u, D[blk])
            ev[blk] = dict(ll=ll, n=n, ssey=float(((ob - pr) ** 2).sum()), ssty=float(((ob - ob.mean()) ** 2).sum()),
                           mean_obs=float(ob.mean()), mean_pred=float(pr.mean()))
            if c == 'BL' and blk in ('C', 'D'):
                ll2, n2, ob2, pr2 = ic.evaluate(c, u, D[blk], Np=2.0)
                ev[blk + '_Np2'] = dict(ll=ll2, n=n2, ssey=float(((ob2 - pr2) ** 2).sum()), ssty=float(((ob2 - ob2.mean()) ** 2).sum()))
        r['eval'] = ev
        recs.append(r)
    with open(os.path.join(FOLD, 'fit.json')) as fh:
        folds = [r for r in json.load(fh) if r['fold'] is not None]
    expected_folds = {(m, c, i) for m, c in expected for i in range(12)}
    if (len(folds) != len(expected_folds) or
            {(r['model'], r['cls'], r['fold']) for r in folds} != expected_folds):
        raise ValueError('Incomplete or duplicate cross-validation fits')
    run3.write_json(os.path.join(FIN, 'fit.json'), recs + folds)
    # changed pairs relative to the first pass
    changed = {k for k in best if best[k]['u'] != first[k]['u']}
    with open(os.path.join(FIN, 'changed.json'), 'w') as fh:
        json.dump(sorted('|'.join(k) for k in changed), fh, indent=0)
    # reuse unchanged downstream results
    for stage in ('boot', 'sim', 'recov', 'falsify', 'gsize', 'phase', 'phase2'):
        shutil.copy(os.path.join(FIRST, f'tasks_{stage}.json'), FIN)
        os.makedirs(os.path.join(FIN, stage), exist_ok=True)
        n_keep = 0
        with open(os.path.join(FIRST, f'tasks_{stage}.json')) as fh:
            stage_tasks = json.load(fh)
        for t in stage_tasks:
            a = t['args']
            key = (a[0], 'BL') if stage == 'gsize' else (a[0], a[1])
            src = os.path.join(FIRST, stage, run3.safe(t['id']) + '.json')
            if key not in changed and os.path.exists(src):
                shutil.copy(src, os.path.join(FIN, stage))
                n_keep += 1
        print(stage, 'reused', n_keep)
    print('changed', len(changed))


if __name__ == '__main__':
    main()

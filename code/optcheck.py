"""Optimisation verification: refit every calibration model from fresh random starts with an
independent seed (OC_TAG) and store the full result.
Usage: python optcheck.py RAW_DIR RES_DIR WORKER NWORKERS | python optcheck.py RAW_DIR RES_DIR merge
"""
import sys, os, json, glob
import inv3 as ic
import run3


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    RAW, RES = args[0], args[1]
    TAG = os.environ.get('OC_TAG', 'optcheck')
    if args[2] == 'merge':
        out = []
        for f in sorted(glob.glob(os.path.join(RES, f'optcheck_{TAG}_part*.json'))):
            with open(f) as fh:
                out += json.load(fh)
        with open(os.path.join(RES, f'optcheck_{TAG}.json'), 'w') as fh:
            json.dump(out, fh, indent=0)
        print(len(out), max(o['improvement'] for o in out) if out else float('nan'))
    else:
        w, nw = int(args[2]), int(args[3])
        with open(os.path.join(RES, 'fit.json')) as fh:
            fits = [r for r in json.load(fh) if r['fold'] is None]
        out = []
        for r in fits[w::nw]:
            D = run3.data(RAW, r['model'])
            f = ic.fit(r['cls'], D['A'], nstart=int(os.environ.get('OC_NSTART', '24')), seed=run3.seed(r['model'], r['cls'], TAG))
            f = {k: (list(map(float, v)) if k == 'u' else v) for k, v in f.items() if k in ('u', 'nll', 'n', 'k', 'at_bound', 'theta', 'sigma', 'lapse', 'tau')}
            f.update(model=r['model'], cls=r['cls'], nll_reported=r['nll'], improvement=r['nll'] - f['nll'])
            out.append(f)
        with open(os.path.join(RES, f'optcheck_{TAG}_part{w:02d}.json'), 'w') as fh:
            json.dump(out, fh)


if __name__ == '__main__':
    main()

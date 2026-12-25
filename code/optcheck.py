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
    with open(os.path.join(RES, 'fit.json')) as fh:
        fits = [r for r in json.load(fh) if r['fold'] is None]
    expected = {(r['model'], r['cls']): r['nll'] for r in fits}
    if not fits or len(expected) != len(fits):
        raise ValueError('Empty or duplicate full fits')
    if args[2] == 'merge':
        out = []
        for f in sorted(glob.glob(os.path.join(RES, f'optcheck_{TAG}_part*.json'))):
            with open(f) as fh:
                out += json.load(fh)
        keys = [(o['model'], o['cls']) for o in out]
        if len(keys) != len(expected) or set(keys) != expected.keys():
            raise ValueError(f'Incomplete or duplicate verification results for {TAG}')
        if any(o['nll_reported'] != expected[k] for k, o in zip(keys, out)):
            raise ValueError(f'Verification used different fits for {TAG}')
        run3.write_json(os.path.join(RES, f'optcheck_{TAG}.json'), out)
        print(len(out), max(o['improvement'] for o in out) if out else float('nan'))
    else:
        w, nw = int(args[2]), int(args[3])
        if not 0 <= w < nw:
            raise ValueError('Worker index must be in [0, n_workers)')
        out = []
        for r in fits[w::nw]:
            D = run3.data(RAW, r['model'])
            f = ic.fit(r['cls'], D['A'], nstart=int(os.environ.get('OC_NSTART', '24')), seed=run3.seed(r['model'], r['cls'], TAG))
            f.update(model=r['model'], cls=r['cls'], nll_reported=r['nll'], improvement=r['nll'] - f['nll'])
            out.append(f)
        run3.write_json(os.path.join(RES, f'optcheck_{TAG}_part{w:02d}.json'), out)


if __name__ == '__main__':
    main()

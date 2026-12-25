"""Prequential transfer evaluation of calibration fits on block F.
Usage: python evalF.py OUT_DIR NEW_DIR
"""
import json, os, sys
import inv3


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    OUT, NEW = args[0], args[1]
    with open(os.path.join(OUT, 'fit.json')) as fh:
        fits = [r for r in json.load(fh) if r['fold'] is None]
    out = []
    for r in fits:
        D = inv3.load_model_data([os.path.join(NEW, f"llm_{r['model']}_F.json")])
        ll, n, ob, pr = inv3.evaluate(r['cls'], r['u'], D['F'])
        out.append(dict(model=r['model'], cls=r['cls'], ll=ll, n=n,
                        ssey=float(((ob - pr) ** 2).sum()), ssty=float(((ob - ob.mean()) ** 2).sum())))
    with open(os.path.join(OUT, 'evalF.json'), 'w') as fh:
        json.dump(out, fh)
    print(len(out))


if __name__ == '__main__':
    main()

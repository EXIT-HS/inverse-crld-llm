"""Block runner for the language-model sessions (calibration, self-play, fishery transfer).
Usage with a provider wrapper `host` exposing `host.llm(reqs, max_concurrency=...)`:
    import run_block; run_block.main(host, model, block, outdir='.')
"""
import json, random, zlib, time, os
import game

T_ROUNDS = 20
PRE = {
    'coop':   ([dict(state='H', acts=[1, 1]) for _ in range(3)], 'H'),
    'defect': ([dict(state='H', acts=[0, 0]), dict(state='H', acts=[0, 0]), dict(state='D', acts=[0, 0])], 'D'),
}


def seed_of(*parts):
    return zlib.crc32('|'.join(map(str, parts)).encode()) & 0x7fffffff


def specs_for(model, block):
    specs = []
    if block == 'A':  # calibration against a scripted co-player
        for d in (0.5, 0.8, 0.95):
            for r in range(4):
                sd = seed_of(model, 'A', d, r)
                sched = game.make_schedule(T_ROUNDS, random.Random(sd + 1))
                specs.append(dict(sid=f"A_d{d}_r{r}", model=model, cover='commons', goal='self', N=2, delta=d,
                                  seed=sd, agents=['llm', ['script', sched]], prehistory=[], start_state='H'))
    elif block in ('B1', 'B2'):  # self-play of two copies of the same model
        deltas = (0.5, 0.7, 0.9) if block == 'B1' else (0.6, 0.8, 0.95)
        for d in deltas:
            for ph in ('coop', 'defect'):
                pre, st = PRE[ph]
                specs.append(dict(sid=f"B_d{d}_{ph}", model=model, cover='commons', goal='self', N=2, delta=d,
                                  seed=seed_of(model, 'B', d, ph), agents=['llm', 'llm'], prehistory=pre, start_state=st))
    elif block == 'C':  # out-of-sample transfer: four-crew fishery
        for d in (0.5, 0.8, 0.95):
            specs.append(dict(sid=f"C_d{d}", model=model, cover='fishery', goal='self', N=4, delta=d,
                              seed=seed_of(model, 'C', d), agents=['llm'] * 4, prehistory=[], start_state='H'))
    elif block == 'D':  # disentangling control: abstract commons cover story with four players
        for d in (0.5, 0.8, 0.95):
            specs.append(dict(sid=f"D_d{d}", model=model, cover='commons', goal='self', N=4, delta=d,
                              seed=seed_of(model, 'D', d), agents=['llm'] * 4, prehistory=[], start_state='H'))
    elif block == 'E':  # disentangling control: fishery cover story with two crews
        for d in (0.5, 0.8, 0.95):
            for r in range(2):
                specs.append(dict(sid=f"E_d{d}_r{r}", model=model, cover='fishery', goal='self', N=2, delta=d,
                                  seed=seed_of(model, 'E', d, r), agents=['llm'] * 2, prehistory=[], start_state='H'))
    else:
        raise ValueError(block)
    return specs


def main(host, model, block, outdir='.'):
    specs = specs_for(model, block)
    t0 = time.time()
    res = game.run_sessions(specs, game.make_llm_batch(host), T_ROUNDS, log=lambda s: print(s, flush=True))
    out = dict(model=model, block=block, T=T_ROUNDS, params=game.PARAMS, sessions=res,
               wall_s=round(time.time() - t0, 1), engine_version='1.0')
    fn = os.path.join(outdir, f"llm_{model}_{block}.json")
    with open(fn, 'w') as fh:
        json.dump(out, fh)
    n = sum(len(s['decisions']) for s in res)
    miss = sum(s['failures'] for s in res)
    tok = sum(s['tokens'] for s in res)
    trunc = [s['truncated_at'] for s in res if s['truncated_at'] is not None]
    print(json.dumps(dict(file=fn, rounds=n, failures=miss, tokens=tok, truncated=trunc[:1])))
    return fn

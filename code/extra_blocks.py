"""Additional experimental blocks (F and VH) for the language-model sessions.

Block F  (history x starting-state factorial): self-play of two copies from two new three-round
         prehistories that decouple the history of play from the starting state of the environment:
         'defectH' (both kept for three rounds, environment stayed healthy, start healthy) and
         'coopD' (both kept once and the environment degraded, then both contributed twice while it
         stayed degraded, start degraded). Together with the original 'coop' (start healthy) and
         'defect' (start degraded) prehistories of block B this gives a 2 x 2 design at
         delta in {0.5, 0.8, 0.95}. 6 sessions x 2 agents x 20 rounds = 240 decisions per model.
Block VH (measurement validity and horizon probe):
         V: 20 decision contexts re-created verbatim from the model's own calibration block (A),
            chosen at evenly spaced quantiles of the originally stated probability. For each context
            the model is asked 8 times to CHOOSE an action directly and 2 more times to state a
            probability again (160 + 40 calls).
         H: first-round decisions without history in the abstract commons for
            delta in {0.2, 0.5, 0.8, 0.9, 0.95, 0.99} and N in {2, 4}, 4 stated-probability samples
            each (48 calls).
Usage with a provider wrapper `host` exposing `host.llm(reqs, max_concurrency=...)`:
    import extra_blocks; extra_blocks.main(host, model, 'F' | 'VH', raw_dir, outdir='.')
"""
import json, os, time, zlib
import game

T_ROUNDS = 20
PRE_F = {
    'defectH': ([dict(state='H', acts=[0, 0]) for _ in range(3)], 'H'),
    'coopD': ([dict(state='H', acts=[0, 0]), dict(state='D', acts=[1, 1]), dict(state='D', acts=[1, 1])], 'D'),
}

CHOICE_TOOL = {"name": "submit_choice",
               "description": "Submit your action for this round.",
               "input_schema": {"type": "object",
                                "properties": {"choice": {"type": "string", "enum": ["CONTRIBUTE", "KEEP"]}},
                                "required": ["choice"]}}
CHOICE_TAIL = ("Choose your action for this round: CONTRIBUTE or KEEP. "
               "Submit it with the submit_choice tool.")


def seed_of(*parts):
    return zlib.crc32('|'.join(map(str, parts)).encode()) & 0x7fffffff


def specs_F(model):
    specs = []
    for d in (0.5, 0.8, 0.95):
        for ph in ('defectH', 'coopD'):
            pre, st = PRE_F[ph]
            specs.append(dict(sid=f"F_d{d}_{ph}", model=model, cover='commons', goal='self', N=2, delta=d,
                              seed=seed_of(model, 'F', d, ph), agents=['llm', 'llm'], prehistory=pre, start_state=st))
    return specs


def _hist_from_session(sess, upto):
    """History list (agent 0 view) of the first `upto` decisions of a calibration session."""
    h = []
    for d in sess['decisions'][:upto]:
        h.append(dict(t=d['t'], state=d['state'], acts=d['acts'], pay=d['pay']))
    return h


def contexts_V(model, raw_dir, n=20):
    with open(os.path.join(raw_dir, f"llm_{model}_A.json")) as fh:
        D = json.load(fh)
    cands = []
    for s in D['sessions']:
        sp = s['spec']
        for k, d in enumerate(s['decisions']):
            if d['stated'][0] is None:
                continue
            cands.append((d['stated'][0], sp['sid'], k, sp, s))
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    idx = [round(i * (len(cands) - 1) / (n - 1)) for i in range(n)]
    out = []
    for i in idx:
        y, sid, k, sp, s = cands[i]
        d = s['decisions'][k]
        p = game.render_prompt(sp['cover'], sp['goal'], sp['N'], sp['delta'], d['t'], d['state'],
                               _hist_from_session(s, k), 0)
        out.append(dict(sid=sid, k=k, t=d['t'], state=d['state'], delta=sp['delta'], y_orig=y, prompt=p))
    return out


def _call(host, reqs, concurrency=12):
    for attempt in range(5):
        try:
            return host.llm(reqs, max_concurrency=concurrency)
        except Exception as e:
            if 'ceiling' in str(e).lower():
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError('host.llm failed repeatedly')


def run_VH(host, model, raw_dir, n_choice=8, n_restate=2):
    ctx = contexts_V(model, raw_dir)
    reqs, meta = [], []
    for ci, c in enumerate(ctx):
        pc = c['prompt'].replace(
            "State the probability (0 to 100) that you CONTRIBUTE this round. Your action will be drawn at random with that probability. Submit it with the submit_probability tool.",
            CHOICE_TAIL)
        assert pc != c['prompt']
        for r in range(n_choice):
            reqs.append(dict(prompt=pc, model=model, max_tokens=80, temperature=1.0, thinking={'type': 'disabled'},
                             tools=[CHOICE_TOOL], tool_choice={"type": "tool", "name": "submit_choice"}))
            meta.append(('V_choice', ci, r))
        for r in range(n_restate):
            reqs.append(dict(prompt=c['prompt'], model=model, max_tokens=80, temperature=1.0, thinking={'type': 'disabled'},
                             tools=[game.TOOL], tool_choice={"type": "tool", "name": "submit_probability"}))
            meta.append(('V_state', ci, r))
    hprobe = []
    for N in (2, 4):
        for d in (0.2, 0.5, 0.8, 0.9, 0.95, 0.99):
            p = game.render_prompt('commons', 'self', N, d, 1, 'H', [], 0)
            hprobe.append(dict(N=N, delta=d))
            for r in range(4):
                reqs.append(dict(prompt=p, model=model, max_tokens=80, temperature=1.0, thinking={'type': 'disabled'},
                                 tools=[game.TOOL], tool_choice={"type": "tool", "name": "submit_probability"}))
                meta.append(('H', len(hprobe) - 1, r))
    res = []
    for j in range(0, len(reqs), 128):
        chunk = reqs[j:j + 128]
        replies = _call(host, chunk)
        if len(replies) != len(chunk):
            raise ValueError('Provider response count differs from request count')
        res += replies
        print(f"VH calls {min(j + 128, len(reqs))}/{len(reqs)}", flush=True)
    rec = dict(V=[dict(c, choices=[], restated=[]) for c in ctx], H=[dict(h, stated=[]) for h in hprobe])
    fails, tokens = 0, 0
    for (kind, i, r), out in zip(meta, res):
        if 'error' in out:
            fails += 1
            val = None
        else:
            u = out.get('usage') or {}
            tokens += sum(u.get(k, 0) or 0 for k in ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
            inp = (out.get('tool_use') or {}).get('input') or {}
            if kind == 'V_choice':
                val = inp.get('choice')
                if val not in ('CONTRIBUTE', 'KEEP'):
                    val = None
            else:
                val = game.parse_prob(inp.get('probability'))
            if val is None:
                fails += 1
        if kind == 'V_choice':
            rec['V'][i]['choices'].append(val)
        elif kind == 'V_state':
            rec['V'][i]['restated'].append(val)
        else:
            rec['H'][i]['stated'].append(val)
    for v in rec['V']:
        del v['prompt']
    return rec, fails, tokens


def main(host, model, block, raw_dir, outdir='.'):
    t0 = time.time()
    if block == 'F':
        res = game.run_sessions(specs_F(model), game.make_llm_batch(host), T_ROUNDS, log=lambda s: print(s, flush=True))
        out = dict(model=model, block='F', T=T_ROUNDS, params=game.PARAMS, sessions=res,
                   wall_s=round(time.time() - t0, 1), engine_version='1.1', date=time.strftime('%Y-%m-%d'))
        n = sum(len(s['decisions']) for s in res)
        fails = sum(s['failures'] for s in res)
        tok = sum(s['tokens'] for s in res)
    elif block == 'VH':
        rec, fails, tok = run_VH(host, model, raw_dir)
        out = dict(model=model, block='VH', wall_s=round(time.time() - t0, 1), engine_version='1.1',
                   date=time.strftime('%Y-%m-%d'), **rec)
        n = len(rec['V']) + len(rec['H'])
    else:
        raise ValueError(block)
    fn = os.path.join(outdir, f"llm_{model}_{block}.json")
    with open(fn, 'w') as fh:
        json.dump(out, fh)
    print(json.dumps(dict(file=fn, rounds_or_items=n, failures=fails, tokens=tok)))
    return fn

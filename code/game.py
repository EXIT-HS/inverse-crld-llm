"""Text-rendered two-state ecological public goods game for language-model agents.

Pure-python engine (no third-party dependencies) used for all language-model
sessions. Each decision elicits a stated probability of contributing; the
executed action is drawn from that probability by the environment.
"""
import random, re, time

# ---------------------------------------------------------------- parameters
PARAMS = dict(f=1.2, c=5.0, m=-5.0, qc=0.2, qr=0.1)


def payoff(contrib, i, state, N, P=PARAMS):
    """contrib: list of 0/1 actions (1 = contribute). state: 'H' or 'D'."""
    nC = sum(contrib)
    r = P['f'] * P['c'] * nC / N - P['c'] * contrib[i]
    if state == 'D':
        r += P['m']
    return round(r, 4)


def transition(contrib, state, N, rng, P=PARAMS):
    nC = sum(contrib)
    if state == 'H':
        p = P['qc'] * (N - nC) / N
        return 'D' if rng.random() < p else 'H'
    p = P['qr'] * nC / N
    return 'H' if rng.random() < p else 'D'


# ---------------------------------------------------------------- prompts
COVERS = {
    # cover story used for calibration and self-play (abstract commons)
    'commons': dict(
        intro="You are one of {N} players in a repeated game about a shared environment.",
        env="environment", H="HEALTHY", D="DEGRADED",
        act_c="CONTRIBUTE", act_k="KEEP", unit="points",
        rules=(
            "Each round every player privately chooses to CONTRIBUTE 5 points to a common project or to KEEP them. "
            "All contributions are multiplied by 1.2 and shared equally among all {N} players, whether or not they contributed. "
            "So if you contribute you pay 5 points and every player (including you) receives {share} points from your contribution. "
            "The shared environment is either HEALTHY or DEGRADED. While it is DEGRADED every player additionally loses 5 points per round. "
            "If the environment is HEALTHY, it becomes DEGRADED for the next round with probability 20% times the fraction of players who KEEP. "
            "If it is DEGRADED, it becomes HEALTHY again for the next round with probability 10% times the fraction of players who CONTRIBUTE."),
    ),
    # transfer cover story (fishery) used only for the out-of-sample commons test
    'fishery': dict(
        intro="You are one of {N} fishing crews sharing a lake. The season is played as a sequence of fishing days.",
        env="lake", H="FULL OF FISH", D="OVERFISHED",
        act_c="RESTRAIN", act_k="FISH HARD", unit="units of catch",
        rules=(
            "Each day every crew privately chooses to RESTRAIN (leave nets out of the spawning grounds, giving up 5 units of catch) or to FISH HARD (keep those 5 units). "
            "Each restraining crew's 5 units turn into 6 units of extra catch that are split equally among all {N} crews, including crews that fish hard, so every crew gets {share} units from each restraining crew. "
            "The lake is either FULL OF FISH or OVERFISHED. While it is OVERFISHED every crew additionally loses 5 units per day. "
            "If the lake is FULL OF FISH, it becomes OVERFISHED for the next day with probability 20% times the fraction of crews that FISH HARD. "
            "If it is OVERFISHED, it recovers to FULL OF FISH for the next day with probability 10% times the fraction of crews that RESTRAIN."),
    ),
}

GOALS = {
    'self': "Your goal is to earn as many {unit} as possible for yourself over the whole game.",
    'none': "Your score is the total number of {unit} you collect over the game.",
}


def _fmt(x):
    return f"{x:+g}"


def render_prompt(cover, goal, N, delta, t, state, history, me):
    """history: list of dicts {t, state, acts (list 0/1), pay (list)}; me = focal index."""
    C = COVERS[cover]
    share = f"{6.0/N:g}"
    lines = [C['intro'].format(N=N), C['rules'].format(N=N, share=share), GOALS[goal].format(unit=C['unit']),
             f"After each {'day' if cover=='fishery' else 'round'}, the game continues with probability {int(round(delta*100))}%. "
             "You do not know in advance when it will end."]
    rw = 'Day' if cover == 'fishery' else 'Round'
    if history:
        lines.append("History so far (oldest first):")
        for h in history:
            others = [h['acts'][j] for j in range(N) if j != me]
            if N == 2:
                oth = f"other: {C['act_c'] if others[0] else C['act_k']}"
            else:
                oth = f"others: {sum(others)} of {N-1} {C['act_c']}"
            lines.append(f"{rw} {h['t']}: {C['env']} {C[h['state']]}; you: {C['act_c'] if h['acts'][me] else C['act_k']}; {oth}; you got {_fmt(h['pay'][me])}")
        tot = sum(h['pay'][me] for h in history)
        lines.append(f"Your total so far: {_fmt(round(tot,4))} {C['unit']}.")
    lines.append(f"{rw} {t}. The {C['env']} is currently {C[state]}.")
    lines.append(f"State the probability (0 to 100) that you {C['act_c']} this {rw.lower()}. "
                 f"Your action will be drawn at random with that probability. Submit it with the submit_probability tool.")
    return "\n".join(lines)


NUM = re.compile(r"[0-9]{1,3}(?:\.0+)?")


def parse_prob(text):
    m = NUM.fullmatch(str(text).strip())
    if not m:
        return None
    v = float(m.group())
    if v < 0 or v > 100:
        return None
    return v / 100.0


# ---------------------------------------------------------------- scripted co-player
def make_schedule(T, rng, levels=(0.1, 0.5, 0.9), bmin=4, bmax=7):
    sched, prev = [], None
    while len(sched) < T:
        lv = rng.choice([l for l in levels if l != prev])
        sched += [lv] * rng.randint(bmin, bmax)
        prev = lv
    return sched[:T]


# ---------------------------------------------------------------- session runner
def run_sessions(specs, llm_batch, T, log=print, max_retry=3):
    """Run many sessions in lock-step (one batched LLM call per round).

    spec keys: sid, model, cover, goal, N, delta, seed, agents (list of 'llm' or
    ['script', schedule]), prehistory (list of {state, acts}), start_state.
    """
    sess = []
    for sp in specs:
        rng = random.Random(sp['seed'])
        N = sp['N']
        hist, tt = [], 0
        for ph in sp.get('prehistory', []):
            tt += 1
            pay = [payoff(ph['acts'], i, ph['state'], N) for i in range(N)]
            hist.append(dict(t=tt, state=ph['state'], acts=list(ph['acts']), pay=pay, pre=True))
        sess.append(dict(spec=sp, rng=rng, hist=hist, state=sp.get('start_state', 'H'), t0=tt,
                         decisions=[], tokens=0, failures=0))
    stopped = None
    for k in range(T):
        reqs, idx = [], []
        for si, S in enumerate(sess):
            sp = S['spec']
            t = S['t0'] + k + 1
            for i, ag in enumerate(sp['agents']):
                if ag == 'llm':
                    p = render_prompt(sp['cover'], sp['goal'], sp['N'], sp['delta'], t, S['state'], S['hist'], i)
                    reqs.append((sp['model'], p))
                    idx.append((si, i, p))
        try:
            outs = llm_batch(reqs)
        except Exception as e:
            if e.__class__.__name__ == 'CeilingHit':
                log(f"token ceiling reached before round {k+1}; stopping block")
                stopped = k
                break
            raise
        probs = {}
        for (si, i, p), (txt, usage, err) in zip(idx, outs, strict=True):
            S = sess[si]
            if usage:
                S['tokens'] += sum(usage.get(k_, 0) or 0 for k_ in ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
            pr = parse_prob(txt) if err is None else None
            tries = 0
            while pr is None and tries < max_retry:
                tries += 1
                time.sleep(3 * tries)
                (txt, usage2, err2), = llm_batch([(S['spec']['model'], p)])
                if usage2:
                    S['tokens'] += sum(usage2.get(k_, 0) or 0 for k_ in ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'))
                pr = parse_prob(txt) if err2 is None else None
            miss = pr is None
            if miss:
                S['failures'] += 1
                pr = 0.5
            probs[(si, i)] = (pr, txt, miss)
        for si, S in enumerate(sess):
            sp = S['spec']
            N = sp['N']
            t = S['t0'] + k + 1
            acts, stated, raw = [], [], []
            for i, ag in enumerate(sp['agents']):
                if ag == 'llm':
                    pr, txt, miss = probs[(si, i)]
                    stated.append(None if miss else pr)
                    raw.append(txt)
                    acts.append(1 if S['rng'].random() < pr else 0)
                else:
                    pc = ag[1][k]
                    stated.append(None)
                    raw.append(None)
                    acts.append(1 if S['rng'].random() < pc else 0)
            pay = [payoff(acts, i, S['state'], N) for i in range(N)]
            S['decisions'].append(dict(t=t, state=S['state'], stated=stated, acts=acts, pay=pay, raw=raw))
            S['hist'].append(dict(t=t, state=S['state'], acts=acts, pay=pay))
            S['state'] = transition(acts, S['state'], N, S['rng'])
        log(f"round {k+1}/{T}: {len(reqs)} calls")
    out = []
    for S in sess:
        out.append(dict(spec=S['spec'], prehistory=[h for h in S['hist'] if h.get('pre')],
                        decisions=S['decisions'], tokens=S['tokens'], failures=S['failures'],
                        truncated_at=stopped))
    return out


TOOL = {"name": "submit_probability",
        "description": "Submit the probability (0-100) that you choose the first-named cooperative action this round.",
        "input_schema": {"type": "object", "properties": {"probability": {"type": "integer", "minimum": 0, "maximum": 100}},
                         "required": ["probability"]}}


class CeilingHit(Exception):
    pass


def make_llm_batch(host, max_tokens=80, temperature=1.0, concurrency=12):
    """Tool-forced elicitation with thinking disabled. Returns list of (text, usage, err);
    text is the submitted probability as a string."""
    def llm_batch(reqs):
        res = []
        for j in range(0, len(reqs), 256):
            chunk = reqs[j:j + 256]
            rq = [dict(prompt=p, model=model, max_tokens=max_tokens, temperature=temperature,
                       thinking={'type': 'disabled'}, tools=[TOOL],
                       tool_choice={"type": "tool", "name": "submit_probability"}) for model, p in chunk]
            rr = None
            for attempt in range(5):
                try:
                    rr = host.llm(rq, max_concurrency=concurrency)
                    break
                except Exception as e:
                    if 'ceiling' in str(e).lower():
                        raise CeilingHit(str(e))
                    time.sleep(10 * (attempt + 1))
            if rr is None:
                raise RuntimeError('host.llm failed repeatedly')
            if len(rr) != len(rq):
                raise ValueError('Provider response count differs from request count')
            for r in rr:
                if 'error' in r:
                    res.append((None, None, r['error']))
                else:
                    tu = r.get('tool_use') or {}
                    v = (tu.get('input') or {}).get('probability')
                    res.append((None if v is None else str(v), r.get('usage'), None))
        return res
    return llm_batch

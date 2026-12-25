"""Inverse collective reinforcement-learning dynamics (inverse CRLD).

Behavioural model classes (all predict the logit eta_t of the stated contribution probability):
  ST  static            eta = b_s + k*l(delta)
  RE  reactive          eta = b_s + k*l(delta) + r_o*(o_{t-1}-1/2) + r_a*(a_{t-1}-1/2)
  SB  smoothed belief   eta = b_s + k*l(delta) + w*(pi_t - 1/2);  pi_{t+1} = pi_t + alpha*(o_t - pi_t)
                        (tracks the others like BL, but has no planning model of the game)
  TD  model-free temporal-difference learning (expected SARSA, fictive update kappa, initial advantage q0)
  BL  model-based belief learning: pooled belief pi_t about each other player's contribution rate;
      action values from exact evaluation of the agent's current policy in the known game
      (one policy-iteration step per round)
Horizon in TD/BL: gamma = GMAX*sigmoid(g0 + g1*l(delta)), GMAX = 0.999 (g1 unrestricted in sign).
Observation model (all classes): stated probabilities are binned at 5-point resolution (21 categories,
interval-censored on the logit scale); P(c) = (1-lam)*[Phi((zhi-eta-u)/sig) - Phi((zlo-eta-u)/sig)] + lam/21,
with an agent-session random intercept u ~ N(0, tau^2) integrated by 15-point Gauss-Hermite quadrature.
"""
import json, math
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

GP = dict(f=1.2, c=5.0, m=-5.0, qc=0.2, qr=0.1)
GMAX = 0.999
NCAT = 21
_edges = np.array([(5 * c - 2.5) / 100 for c in range(NCAT)] + [1.025])
ZLO = np.array([-np.inf] + [math.log(e / (1 - e)) for e in _edges[1:NCAT]])
ZHI = np.array([math.log(e / (1 - e)) for e in _edges[1:NCAT]] + [np.inf])
YMID = np.array([c / 20 for c in range(NCAT)])
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(15)
GH_W = GH_W / GH_W.sum()


def logit(p):
    return math.log(p / (1 - p))


def sigm(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def cat_of(y):
    return int(min(max(round(100 * y / 5), 0), NCAT - 1))


def pay(a_self, n_other_c, s, N):
    r = GP['f'] * GP['c'] * (n_other_c + a_self) / N - GP['c'] * a_self
    return r + (GP['m'] if s == 1 else 0.0)


# ----------------------------------------------------------------------------- data
def episodes_from_session(sess, block):
    sp = sess['spec']
    N = sp['N']
    rounds = [dict(state=h['state'], acts=h['acts'], stated=[None] * N, pre=True) for h in sess['prehistory']]
    rounds += [dict(state=d['state'], acts=d['acts'], stated=d['stated'], pre=False) for d in sess['decisions']]
    eps = []
    for i, ag in enumerate(sp['agents']):
        if ag != 'llm':
            continue
        steps = []
        for k, rd in enumerate(rounds):
            s = 0 if rd['state'] == 'H' else 1
            s1 = (0 if rounds[k + 1]['state'] == 'H' else 1) if k + 1 < len(rounds) else None
            a = rd['acts'][i]
            noc = sum(rd['acts']) - a
            y = rd['stated'][i]
            steps.append(dict(s=s, y=y, c=None if (rd['pre'] or y is None) else cat_of(y), a=a, noc=noc,
                              o=noc / (N - 1), r=pay(a, noc, s, N), s1=s1, pre=rd['pre']))
        eps.append(dict(N=N, delta=sp['delta'], sid=sp['sid'], agent=i, steps=steps, cover=sp['cover'],
                        block=block, start=sp.get('start_state', 'H')))
    return eps


def load_model_data(files):
    out = {}
    for fn in files:
        with open(fn) as fh:
            D = json.load(fh)
        key = D['block'][0]
        for sess in D['sessions']:
            out.setdefault(key, []).extend(episodes_from_session(sess, key))
    return out


# ----------------------------------------------------------------------------- environment expectations
def exp_RT(pi, N):
    """Expected reward R[s][a] and P(healthy next) TH[s][a] when each of the N-1 others contributes with
    probability pi. Linear in the expected number of contributors, so N may be a perceived size."""
    eo = (N - 1) * pi
    R = [[0.0, 0.0], [0.0, 0.0]]
    TH = [[0.0, 0.0], [0.0, 0.0]]
    for s in (0, 1):
        for a in (0, 1):
            nC = eo + a
            R[s][a] = GP['f'] * GP['c'] * nC / N - GP['c'] * a + (GP['m'] if s == 1 else 0.0)
            TH[s][a] = 1 - GP['qc'] * (N - nC) / N if s == 0 else GP['qr'] * nC / N
    return R, TH


def exp_RT_state(pis, N):
    """As exp_RT but with state-specific contribution probabilities of the others (pis[s])."""
    RH, THH = exp_RT(pis[0], N)
    RD, THD = exp_RT(pis[1], N)
    return [RH[0], RD[1]], [THH[0], THD[1]]


def plan_Q(R, TH, x, g):
    rx = [x[s] * R[s][1] + (1 - x[s]) * R[s][0] for s in (0, 1)]
    th = [x[s] * TH[s][1] + (1 - x[s]) * TH[s][0] for s in (0, 1)]
    a11 = 1 - g * th[0]; a12 = -g * (1 - th[0])
    a21 = -g * th[1];    a22 = 1 - g * (1 - th[1])
    det = a11 * a22 - a12 * a21
    VH = (rx[0] * a22 - a12 * rx[1]) / det
    VD = (a11 * rx[1] - a21 * rx[0]) / det
    return [[R[s][a] + g * (TH[s][a] * VH + (1 - TH[s][a]) * VD) for a in (0, 1)] for s in (0, 1)]


# ----------------------------------------------------------------------------- model classes
CLASSES = ['ST', 'RE', 'SB', 'TD', 'BL']
PNAMES = dict(ST=['bH', 'bD', 'k'], RE=['bH', 'bD', 'k', 'ro', 'ra'], SB=['bH', 'bD', 'k', 'w', 'alpha', 'pi0'],
              TD=['alpha', 'beta', 'bH', 'bD', 'g0', 'g1', 'kappa', 'q0'],
              BL=['alpha', 'beta', 'bH', 'bD', 'g0', 'g1', 'pi0'])
NPAR = {k: len(v) for k, v in PNAMES.items()}
OBS_NAMES = ['sigma', 'lapse', 'tau']
NOBS = 3
BB = (-8, 8)
BOUNDS = dict(ST=[BB, BB, BB], RE=[BB, BB, BB, (-12, 12), (-12, 12)],
              SB=[BB, BB, BB, (-16, 16), (-7, 7), (-7, 7)],
              TD=[(-7, 7), (-7, 3), BB, BB, BB, (-6, 6), (-7, 7), (-10, 10)],
              BL=[(-7, 7), (-7, 3), BB, BB, BB, (-6, 6), (-7, 7)])
OBS_BOUNDS = [(math.log(0.05), math.log(6.0)), (-6.9, 0.0), (math.log(0.01), math.log(4.0))]
BOUNDS = {k: v + OBS_BOUNDS for k, v in BOUNDS.items()}


def unpack(cls, u):
    if cls == 'ST':
        return dict(bH=u[0], bD=u[1], k=u[2])
    if cls == 'RE':
        return dict(bH=u[0], bD=u[1], k=u[2], ro=u[3], ra=u[4])
    if cls == 'SB':
        return dict(bH=u[0], bD=u[1], k=u[2], w=u[3], alpha=sigm(u[4]), pi0=sigm(u[5]))
    if cls == 'TD':
        return dict(alpha=sigm(u[0]), beta=math.exp(u[1]), bH=u[2], bD=u[3], g0=u[4], g1=u[5], kappa=sigm(u[6]), q0=u[7])
    if cls == 'BL':
        return dict(alpha=sigm(u[0]), beta=math.exp(u[1]), bH=u[2], bD=u[3], g0=u[4], g1=u[5], pi0=sigm(u[6]))


def split_u(cls, u):
    k = NPAR[cls]
    th = unpack(cls, u[:k])
    return th, math.exp(u[k]), sigm(u[k + 1]), math.exp(u[k + 2])


def gamma_of(th, delta):
    return GMAX * sigm(th['g0'] + th['g1'] * logit(delta))


class Agent:
    def __init__(self, cls, th, delta, N, Np=None):
        self.cls, self.th, self.delta, self.N = cls, th, delta, N
        self.Np = N if Np is None else Np
        self.ld = logit(delta)
        self.b = [th['bH'], th['bD']]
        self.last_o = None
        self.last_a = None
        if cls in ('TD', 'BL'):
            self.g = gamma_of(th, delta)
        if cls == 'TD':
            self.Q = [[0.0, th['q0']], [0.0, th['q0']]]
        if cls in ('BL', 'SB'):
            self.pi = th['pi0']
        if cls == 'BL':
            self.x = [sigm(self.b[0]), sigm(self.b[1])]
            self._plan()

    def _x_td(self, s):
        return sigm(self.th['beta'] * (self.Q[s][1] - self.Q[s][0]) + self.b[s])

    def _plan(self):
        R, TH = exp_RT(self.pi, self.Np)
        Q = plan_Q(R, TH, self.x, self.g)
        self.Qbl = Q
        self.x = [sigm(self.th['beta'] * (Q[s][1] - Q[s][0]) + self.b[s]) for s in (0, 1)]

    def eta(self, s):
        c, th = self.cls, self.th
        if c == 'ST':
            return self.b[s] + th['k'] * self.ld
        if c == 'RE':
            e = self.b[s] + th['k'] * self.ld
            if self.last_o is not None:
                e += th['ro'] * (self.last_o - 0.5) + th['ra'] * (self.last_a - 0.5)
            return e
        if c == 'SB':
            return self.b[s] + th['k'] * self.ld + th['w'] * (self.pi - 0.5)
        if c == 'TD':
            return th['beta'] * (self.Q[s][1] - self.Q[s][0]) + self.b[s]
        Q = self.Qbl
        return th['beta'] * (Q[s][1] - Q[s][0]) + self.b[s]

    def observe(self, s, a, noc, r, s1):
        self.last_o = noc / (self.N - 1)
        self.last_a = a
        c = self.cls
        if c == 'TD' and s1 is not None:
            al, g, ka = self.th['alpha'], self.g, self.th['kappa']
            xs1 = self._x_td(s1)
            V1 = xs1 * self.Q[s1][1] + (1 - xs1) * self.Q[s1][0]
            self.Q[s][a] += al * (r + g * V1 - self.Q[s][a])
            acf = 1 - a
            rcf = pay(acf, noc, s, self.N)
            self.Q[s][acf] += al * ka * (rcf + g * V1 - self.Q[s][acf])
        elif c == 'SB':
            self.pi += self.th['alpha'] * (self.last_o - self.pi)
        elif c == 'BL':
            self.pi += self.th['alpha'] * (self.last_o - self.pi)
            self._plan()


def episode_eta(cls, th, ep, Np=None):
    ag = Agent(cls, th, ep['delta'], ep['N'], Np=Np(ep['N']) if callable(Np) else Np)
    cs, es = [], []
    for st in ep['steps']:
        if not st['pre'] and st['c'] is not None:
            cs.append(st['c'])
            es.append(max(min(ag.eta(st['s']), 40.0), -40.0))
        ag.observe(st['s'], st['a'], st['noc'], st['r'], st['s1'])
    return np.array(cs, int), np.array(es)


def cat_probs(eta, sig, lam, u=0.0):
    """Category probabilities (len(eta) x NCAT) given eta (array) and a shift u."""
    e = (np.asarray(eta) + u)[:, None]
    return (1 - lam) * (ndtr((ZHI[None, :] - e) / sig) - ndtr((ZLO[None, :] - e) / sig)) + lam / NCAT


def episode_loglik(cs, es, sig, lam, tau):
    """Marginal log-likelihood of one agent-session (random intercept integrated)."""
    if len(cs) == 0:
        return 0.0
    e = es[:, None] + tau * GH_X[None, :]
    p = (1 - lam) * (ndtr((ZHI[cs][:, None] - e) / sig) - ndtr((ZLO[cs][:, None] - e) / sig)) + lam / NCAT
    lp = np.log(np.maximum(p, 1e-300)).sum(0)
    m = lp.max()
    return float(m + math.log((GH_W * np.exp(lp - m)).sum()))


def negll_slow(cls, u, eps, Np=None):
    th, sig, lam, tau = split_u(cls, u)
    ll = 0.0
    for ep in eps:
        cs, es = episode_eta(cls, th, ep, Np)
        ll += episode_loglik(cs, es, sig, lam, tau)
    return -ll


def negll(cls, u, eps, Np=None):
    import inv3fast
    P = eps if isinstance(eps, dict) else inv3fast.pack(eps)
    return inv3fast.negll_packed(cls, np.asarray(u, float), P, Np)


def n_obs(eps):
    return sum(1 for ep in eps for st in ep['steps'] if not st['pre'] and st['c'] is not None)


def fit(cls, eps, nstart=12, seed=0, init=None, fixed=None):
    """fixed: dict index->value of transformed parameters held fixed."""
    rng = np.random.default_rng(seed)
    bnds = list(BOUNDS[cls])
    free = [i for i in range(len(bnds)) if not fixed or i not in fixed]
    def full_u(v):
        u = np.zeros(len(bnds))
        u[free] = v
        if fixed:
            for i, val in fixed.items():
                u[i] = val
        return u
    if nstart < 0 or (nstart == 0 and init is None):
        raise ValueError('Expected a random start or an initial estimate')
    starts = []
    if init is not None:
        starts.append(np.array(init, float)[free])
    for _ in range(nstart):
        x0 = np.array([rng.uniform(lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)) for lo, hi in bnds])
        k = NPAR[cls]
        x0[k] = rng.uniform(-0.5, 1.0)
        x0[k + 1] = rng.uniform(-4.5, -2.0)
        x0[k + 2] = rng.uniform(-2.0, 0.5)
        starts.append(x0[free])
    best = None
    import inv3fast
    P = inv3fast.pack(eps)
    discarded = 0
    for x0 in starts:
        try:
            r = minimize(lambda v: negll(cls, full_u(v), P), x0, method='L-BFGS-B',
                         bounds=[bnds[i] for i in free], options=dict(maxiter=500))
        except (ArithmeticError, np.linalg.LinAlgError):
            discarded += 1
            continue
        if not np.isfinite(r.fun) or not np.all(np.isfinite(r.x)):
            discarded += 1
            continue
        if best is None or r.fun < best.fun:
            best = r
    if best is None:
        raise RuntimeError(f'No finite {cls} fit in {len(starts)} starts')
    runs = [dict(seed=int(seed), random=nstart, initial=int(init is not None), discarded=discarded)]
    u = full_u(best.x)
    th, sig, lam, tau = split_u(cls, u)
    at_bound = [PNAMES[cls][i] if i < NPAR[cls] else OBS_NAMES[i - NPAR[cls]]
                for i in free if abs(u[i] - bnds[i][0]) < 1e-3 or abs(u[i] - bnds[i][1]) < 1e-3]
    return dict(cls=cls, u=u.tolist(), theta={k_: float(v) for k_, v in th.items()}, sigma=sig, lapse=lam, tau=tau,
                nll=float(best.fun), n=n_obs(eps), k=len(free), at_bound=at_bound, runs=runs)


def evaluate(cls, u, eps, Np=None):
    """Prequential (random-intercept-marginal) log-likelihood, number of decisions, and
    population-mean predictions for R^2."""
    import inv3fast
    th, sig, lam, tau = split_u(cls, u)
    P = inv3fast.pack(eps)
    if P['n'] == 0:
        return 0.0, 0, np.array([]), np.array([])
    es = inv3fast.etas(cls, th, P, Np)
    ll = float(inv3fast.ep_loglik_vec(P, es, sig, lam, tau).sum())
    return ll, P['n'], YMID[P['cat_obs']], mean_y(es, sig, lam, tau)


def mean_y(eta, sig, lam, tau):
    """Expected stated probability (category midpoints) marginal over noise, lapse and random intercept."""
    eta = np.atleast_1d(np.asarray(eta, float))
    out = np.zeros(len(eta))
    for x, w in zip(GH_X, GH_W):
        out += w * (cat_probs(eta, sig, lam, tau * x) @ YMID)
    return out


# ----------------------------------------------------------------------------- simulation
def draw_y(eta, sig, lam, rng):
    if rng.random() < lam:
        return YMID[rng.integers(NCAT)]
    z = eta + sig * rng.standard_normal()
    c = int(np.searchsorted(ZHI, z))
    return YMID[min(c, NCAT - 1)]


def simulate(cls, th, sig, lam, tau, N, delta, T, prehistory, start_state, rng, Np=None, schedule=None):
    """Simulate one session. All N players are independent twins unless `schedule` is given, in which
    case player 1 is the scripted partner (N must be 2). Returns per-round mean stated contribution
    of the twins, healthy indicator and full records."""
    n_tw = N if schedule is None else 1
    agents = [Agent(cls, th, delta, N, Np=Np) for _ in range(n_tw)]
    us = [tau * rng.standard_normal() for _ in range(n_tw)]
    pre = list(prehistory)
    for k, (st, acts) in enumerate(pre):
        s = 0 if st == 'H' else 1
        s1 = (0 if pre[k + 1][0] == 'H' else 1) if k + 1 < len(pre) else (0 if start_state == 'H' else 1)
        for i, ag in enumerate(agents):
            noc = sum(acts) - acts[i]
            ag.observe(s, acts[i], noc, pay(acts[i], noc, s, N), s1)
    s = 0 if start_state == 'H' else 1
    ys, ss, recs = [], [], []
    for t in range(T):
        stated = [draw_y(max(min(ag.eta(s), 40.0), -40.0) + us[i], sig, lam, rng) for i, ag in enumerate(agents)]
        acts = [1 if rng.random() < y else 0 for y in stated]
        if schedule is not None:
            acts = acts + [1 if rng.random() < schedule[t] else 0]
        nC = sum(acts)
        if s == 0:
            s1 = 1 if rng.random() < GP['qc'] * (N - nC) / N else 0
        else:
            s1 = 0 if rng.random() < GP['qr'] * nC / N else 1
        for i, ag in enumerate(agents):
            noc = nC - acts[i]
            ag.observe(s, acts[i], noc, pay(acts[i], noc, s, N), s1)
        ys.append(sum(stated) / n_tw)
        ss.append(s)
        recs.append(dict(state='H' if s == 0 else 'D', acts=acts, stated=stated + ([None] if schedule is not None else [])))
        s = s1
    return dict(coop=float(np.mean(ys)), healthy=float(1 - np.mean(ss)), traj=ys, states=ss, recs=recs)


def synth_session_record(sp, recs):
    """Wrap simulated rounds into a session record compatible with episodes_from_session."""
    N = sp['N']
    dec = []
    for t, rr in enumerate(recs):
        p = [pay(rr['acts'][i], sum(rr['acts']) - rr['acts'][i], 0 if rr['state'] == 'H' else 1, N) for i in range(N)]
        dec.append(dict(t=t + 1, state=rr['state'], acts=rr['acts'], stated=rr['stated'], pay=p))
    return dict(spec=sp, prehistory=[], decisions=dec)


# ----------------------------------------------------------------------------- deterministic maps
def det_map(cls, th, sig, lam, tau, N, delta, x0, Np=None, steps=6000, tol=1e-10):
    """Deterministic (expected) learning dynamics of N identical agents. Others contribute with the
    expected stated probability (observation noise, lapse and random intercept integrated).
    TD: expected update dQ(s,a) = alpha*rho(s)*w(a|s)*(target - Q), w = x(a|s) + kappa*(1 - x(a|s)),
        rho = stationary state distribution of the current joint policy.
    BL: belief moves toward the stationary-weighted expected contribution of the others; one
        policy-iteration step per update. Returns attracting expected contribution [xbar_H, xbar_D]."""
    b = [th['bH'], th['bD']]
    beta = th.get('beta', 0.0)
    g = gamma_of(th, delta) if cls in ('TD', 'BL') else 0.0
    Npl = N if Np is None else Np
    def xbar(etas):
        return mean_y(np.array(etas), sig, lam, tau)
    def stationary(xb):
        pHD = GP['qc'] * (1 - xb[0]) * 1.0
        pDH = GP['qr'] * xb[1]
        tot = pHD + pDH
        return [pDH / tot if tot > 1e-12 else 1.0, pHD / tot if tot > 1e-12 else 0.0]
    if cls == 'TD':
        al, ka = th['alpha'], th['kappa']
        lx = logit(min(max(x0, 1e-4), 1 - 1e-4))
        Q = [[0.0, (lx - b[s]) / beta] for s in (0, 1)]
        for it in range(steps):
            eta = [beta * (Q[s][1] - Q[s][0]) + b[s] for s in (0, 1)]
            xo = [sigm(e) for e in eta]
            xb = list(xbar(eta))
            R, TH = exp_RT_state(xb, Npl)
            V = [xo[s] * Q[s][1] + (1 - xo[s]) * Q[s][0] for s in (0, 1)]
            rho = stationary(xb)
            dmax = 0.0
            Qn = [[0.0, 0.0], [0.0, 0.0]]
            for s in (0, 1):
                for a in (0, 1):
                    xa = xb[s] if a == 1 else 1 - xb[s]
                    w = xa + ka * (1 - xa)
                    tgt = R[s][a] + g * (TH[s][a] * V[0] + (1 - TH[s][a]) * V[1])
                    step = al * max(rho[s], 1e-3) * w * (tgt - Q[s][a])
                    Qn[s][a] = Q[s][a] + step
                    dmax = max(dmax, abs(step))
            Q = Qn
            if dmax < tol:
                break
        eta = [beta * (Q[s][1] - Q[s][0]) + b[s] for s in (0, 1)]
        return [float(v) for v in xbar(eta)]
    if cls == 'SB':
        al = th['alpha']
        pi = x0
        base = [b[s] + th['k'] * logit(delta) for s in (0, 1)]
        for it in range(steps):
            eta = [base[s] + th['w'] * (pi - 0.5) for s in (0, 1)]
            xb = list(xbar(eta))
            rho = stationary(xb)
            pin = pi + al * (rho[0] * xb[0] + rho[1] * xb[1] - pi)
            if abs(pin - pi) < tol:
                pi = pin
                break
            pi = pin
        eta = [base[s] + th['w'] * (pi - 0.5) for s in (0, 1)]
        return [float(v) for v in xbar(eta)]
    if cls == 'BL':
        al = th['alpha']
        pi = x0
        x = [x0, x0]
        for it in range(steps):
            R, TH = exp_RT(pi, Npl)
            Q = plan_Q(R, TH, x, g)
            eta = [beta * (Q[s][1] - Q[s][0]) + b[s] for s in (0, 1)]
            xn = [sigm(e) for e in eta]
            xb = list(xbar(eta))
            rho = stationary(xb)
            pin = pi + al * (rho[0] * xb[0] + rho[1] * xb[1] - pi)
            d = max(abs(xn[0] - x[0]), abs(xn[1] - x[1]), abs(pin - pi))
            x, pi = xn, pin
            if d < tol:
                break
        return [float(v) for v in xb]

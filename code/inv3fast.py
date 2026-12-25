"""Numba implementation of the agent recursions in inv3 (identical equations), used for fitting.
inv3.Agent remains the reference implementation; tests in check_fast() compare the two.
Falls back to pure Python execution when numba is not installed.
"""
import math
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f
import inv3 as ic

CLS_ID = dict(ST=0, RE=1, SB=2, TD=3, BL=4)
F, C, M, QC, QR, GMAX = ic.GP['f'], ic.GP['c'], ic.GP['m'], ic.GP['qc'], ic.GP['qr'], ic.GMAX


def pack(eps):
    s, a, noc, o, r, s1, obs, cat, ep_start, ep_len, N, ld = [], [], [], [], [], [], [], [], [], [], [], []
    for ep in eps:
        ep_start.append(len(s)); ep_len.append(len(ep['steps']))
        N.append(ep['N']); ld.append(math.log(ep['delta'] / (1 - ep['delta'])))
        for st in ep['steps']:
            s.append(st['s']); a.append(st['a']); noc.append(st['noc']); o.append(st['o']); r.append(st['r'])
            s1.append(-1 if st['s1'] is None else st['s1'])
            ob = (not st['pre']) and st['c'] is not None
            obs.append(1 if ob else 0); cat.append(st['c'] if ob else 0)
    P = dict(s=np.array(s, np.int64), a=np.array(a, np.int64), noc=np.array(noc, np.float64), o=np.array(o, np.float64),
             r=np.array(r, np.float64), s1=np.array(s1, np.int64), obs=np.array(obs, np.int64), cat=np.array(cat, np.int64),
             ep_start=np.array(ep_start, np.int64), ep_len=np.array(ep_len, np.int64), N=np.array(N, np.float64),
             ld=np.array(ld, np.float64))
    obs_idx = np.nonzero(P['obs'])[0]
    P['cat_obs'] = P['cat'][obs_idx]
    # episode id of each observed decision
    epid = np.zeros(len(P['s']), np.int64)
    for i, (st0, L) in enumerate(zip(ep_start, ep_len)):
        epid[st0:st0 + L] = i
    P['epid_obs'] = epid[obs_idx]
    P['n'] = len(obs_idx)
    if len(obs_idx):
        e_ = P['epid_obs']
        P['red_idx'] = np.r_[0, np.nonzero(np.diff(e_))[0] + 1]
    else:
        P['red_idx'] = np.array([], np.int64)
    P['zhi'] = ic.ZHI[P['cat_obs']][:, None]
    P['zlo'] = ic.ZLO[P['cat_obs']][:, None]
    return P


@njit(cache=True)
def _sig(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@njit(cache=True)
def _pay(a, noc, s, N):
    r = F * C * (noc + a) / N - C * a
    if s == 1:
        r += M
    return r


@njit(cache=True)
def _plan(pi, Np, x0, x1, g, out):
    eo = (Np - 1) * pi
    R = np.empty((2, 2)); TH = np.empty((2, 2))
    for s in range(2):
        for a in range(2):
            nC = eo + a
            R[s, a] = F * C * nC / Np - C * a + (M if s == 1 else 0.0)
            TH[s, a] = 1 - QC * (Np - nC) / Np if s == 0 else QR * nC / Np
    rx0 = x0 * R[0, 1] + (1 - x0) * R[0, 0]; rx1 = x1 * R[1, 1] + (1 - x1) * R[1, 0]
    th0 = x0 * TH[0, 1] + (1 - x0) * TH[0, 0]; th1 = x1 * TH[1, 1] + (1 - x1) * TH[1, 0]
    a11 = 1 - g * th0; a12 = -g * (1 - th0); a21 = -g * th1; a22 = 1 - g * (1 - th1)
    det = a11 * a22 - a12 * a21
    VH = (rx0 * a22 - a12 * rx1) / det
    VD = (a11 * rx1 - a21 * rx0) / det
    for s in range(2):
        for a in range(2):
            out[s, a] = R[s, a] + g * (TH[s, a] * VH + (1 - TH[s, a]) * VD)


@njit(cache=True)
def eta_flat(cid, p, Np_mode, Np_val, s, a, noc, o, r, s1, obs, ep_start, ep_len, N, ld):
    """Np_mode: 0 = true N, 1 = fixed value Np_val for every episode."""
    nobs = 0
    for i in range(len(obs)):
        nobs += obs[i]
    out = np.empty(nobs)
    k = 0
    Q = np.zeros((2, 2)); Qb = np.zeros((2, 2))
    for e in range(len(ep_start)):
        Ne = N[e]
        Np = Ne if Np_mode == 0 else Np_val
        lde = ld[e]
        last_o = -1.0; last_a = 0.0
        bH = 0.0; bD = 0.0; kk = 0.0; w = 0.0; al = 0.0; pi = 0.0; beta = 0.0; g = 0.0; ka = 0.0; q0 = 0.0
        x0 = 0.0; x1 = 0.0; g0 = 0.0; g1 = 0.0
        if cid == 0 or cid == 1 or cid == 2:
            bH, bD, kk = p[0], p[1], p[2]
        if cid == 2:
            w, al, pi = p[3], p[4], p[5]
        if cid == 3:
            al, beta, bH, bD, g0, g1, ka, q0 = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
            g = GMAX * _sig(g0 + g1 * lde)
            Q[0, 0] = 0.0; Q[0, 1] = q0; Q[1, 0] = 0.0; Q[1, 1] = q0
        if cid == 4:
            al, beta, bH, bD, g0, g1, pi = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
            g = GMAX * _sig(g0 + g1 * lde)
            x0 = _sig(bH); x1 = _sig(bD)
            _plan(pi, Np, x0, x1, g, Qb)
            x0 = _sig(beta * (Qb[0, 1] - Qb[0, 0]) + bH); x1 = _sig(beta * (Qb[1, 1] - Qb[1, 0]) + bD)
        for t in range(ep_start[e], ep_start[e] + ep_len[e]):
            st = s[t]
            if obs[t] == 1:
                b = bH if st == 0 else bD
                if cid == 0:
                    v = b + kk * lde
                elif cid == 1:
                    v = b + kk * lde
                    if last_o >= 0:
                        v += p[3] * (last_o - 0.5) + p[4] * (last_a - 0.5)
                elif cid == 2:
                    v = b + kk * lde + w * (pi - 0.5)
                elif cid == 3:
                    v = beta * (Q[st, 1] - Q[st, 0]) + b
                else:
                    v = beta * (Qb[st, 1] - Qb[st, 0]) + b
                out[k] = min(max(v, -40.0), 40.0)
                k += 1
            last_o = o[t]; last_a = a[t]
            if cid == 2:
                pi += al * (o[t] - pi)
            elif cid == 3:
                if s1[t] >= 0:
                    n1 = s1[t]
                    b1 = bH if n1 == 0 else bD
                    xs1 = _sig(beta * (Q[n1, 1] - Q[n1, 0]) + b1)
                    V1 = xs1 * Q[n1, 1] + (1 - xs1) * Q[n1, 0]
                    at = a[t]
                    Q[st, at] += al * (r[t] + g * V1 - Q[st, at])
                    acf = 1 - at
                    rcf = _pay(acf, noc[t], st, Ne)
                    Q[st, acf] += al * ka * (rcf + g * V1 - Q[st, acf])
            elif cid == 4:
                pi += al * (o[t] - pi)
                _plan(pi, Np, x0, x1, g, Qb)
                x0 = _sig(beta * (Qb[0, 1] - Qb[0, 0]) + bH); x1 = _sig(beta * (Qb[1, 1] - Qb[1, 0]) + bD)
    return out


def theta_vec(cls, th):
    return np.array([th[k] for k in ic.PNAMES[cls]], np.float64)


def etas(cls, th, P, Np=None):
    return eta_flat(CLS_ID[cls], theta_vec(cls, th), 0 if Np is None else 1, 0.0 if Np is None else float(Np),
                    P['s'], P['a'], P['noc'], P['o'], P['r'], P['s1'], P['obs'], P['ep_start'], P['ep_len'], P['N'], P['ld'])


def ep_loglik_vec(P, es, sig, lam, tau):
    from scipy.special import ndtr
    e = es[:, None] + tau * ic.GH_X[None, :]
    p = (1 - lam) * (ndtr((P['zhi'] - e) / sig) - ndtr((P['zlo'] - e) / sig)) + lam / ic.NCAT
    lp = np.log(np.maximum(p, 1e-300))
    L = np.add.reduceat(lp, P['red_idx'], axis=0)
    m = L.max(1, keepdims=True)
    return m[:, 0] + np.log((ic.GH_W[None, :] * np.exp(L - m)).sum(1))


def negll_packed(cls, u, P, Np=None):
    th, sig, lam, tau = ic.split_u(cls, u)
    if P['n'] == 0:
        return 0.0
    es = etas(cls, th, P, Np)
    return -float(ep_loglik_vec(P, es, sig, lam, tau).sum())


def check_fast(eps):
    rng = np.random.default_rng(0)
    worst = 0.0
    for cls in ic.CLASSES:
        for _ in range(3):
            u = np.array([rng.uniform(lo * 0.5, hi * 0.5) for lo, hi in ic.BOUNDS[cls]])
            P = pack(eps)
            for Np in (None, 2.0, 3.3):
                a = negll_packed(cls, u, P, Np)
                b = ic.negll_slow(cls, u, eps, Np)
                if not math.isfinite(a) or not math.isfinite(b):
                    raise ValueError(f'Non-finite likelihood for {cls} with Np={Np}')
                worst = max(worst, abs(a - b) / max(1.0, abs(b)))
    return worst

"""When does one-step data identify the RK order conditions? Theory checks and a data design.

Defect model (bseries.py):  e_i(h) = sum_tau h^|tau|/sigma(tau) * r_tau(theta) * F_tau(y_i),  r_tau = Phi_tau - 1/gamma_tau.
Design matrix G: rows (sample i, step h, component), columns trees, entries w_h h^|tau| F_tau(y_i)/sigma(tau).
  * identifiability: order-<=q residuals are determined by the data iff G restricted to trees of order <= q has full
    column rank (joint criterion). Full per-order excitation rank + enough distinct h (Vandermonde) is sufficient.
  * bias: an order-p method cannot zero its order-(p+1) residuals; least squares absorbs them into the order-<=p
    residuals: r_<=p ~ -G_<=p^+ G_>p r_>p.
Parts
  ranks     per-order excitation rank / conditioning for every family set used in the project
  bias      notebook-06 settings: linear bias prediction vs the data-loss minimizer reached from a warm start,
            vs the random-init outcomes recorded in results/rk_natural_recovery.json
  window    predicted accuracy of each order's residual from single-h data (bias + rounding) vs h: the order barrier
  design    per-order projected loss (Vandermonde inversion over signed h, each order normalized):
            4 stages on the notebook-06 families, and 6 stages / order 5 on the 8-family suite
Usage: python rk_identifiability.py ranks|bias|window|design4|design6
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.func import jacfwd
from scipy.optimize import least_squares
import rk, bseries as B
from rk_natural_recovery import SETTINGS, residual_function, increment, pack, unpack

torch.set_default_dtype(torch.float64)
OUT = Path('results')


# ------------------------------------------------------------------ problem sets
class Generic:
    def __init__(self, rhs, t0, y0): self.rhs, self.t0, self.y0 = rhs, t0, y0


def suite(fams, n=16, seed=100):
    from rk_adaptive import Suite
    return Suite(seed, n, fams, fixed_h=0.1)


def scalar_set(kind, n=32, seed=0):
    rng = np.random.default_rng(seed); a = torch.tensor(rng.uniform(.5, 2, n)); g = torch.tensor(rng.uniform(.5, 1.5, n))
    y0 = torch.tensor(rng.uniform(.2, .8, (n, 1))); t0 = torch.tensor(rng.uniform(0, 1, n))
    f = {'logistic': lambda t, y: a[:, None]*y*(1-y),
         'riccati': lambda t, y: g[:, None]*torch.cos(2*t)[:, None]-a[:, None]*y**2}[kind]
    return Generic(f, t0, y0)


def nb05(n, linear=False):
    from rk_recovery import PolynomialFlow
    d = PolynomialFlow(100, n, linear); return Generic(d.rhs, torch.zeros(n), d.y0)


def family_sets():
    return {
        'nb05 triangular cubic, N=1': nb05(1), 'nb05 N=2': nb05(2), 'nb05 N=4': nb05(4), 'nb05 N=32': nb05(32),
        'nb05 N=32 linear terms only': nb05(32, True),
        'nb06 rotation (linear)': sub06(0), 'nb06 logistic': sub06(1), 'nb06 triangular': sub06(2),
        'nb06 forced (linear, nonautonomous)': sub06(3), 'nb06 all four': rk.Problems(100, n=8),
        'scalar logistic': scalar_set('logistic'), 'scalar riccati (nonautonomous)': scalar_set('riccati'),
        'suite: rotation': suite([8]), 'suite: van der Pol': suite([3]), 'suite: Brusselator': suite([7]),
        'suite: all 8 families': suite(range(8), n=8),
    }


def sub06(k):
    d = rk.Problems(100, n=8); m = d.kind == k
    for name in ('kind', 'a', 'b', 'g', 'y0', 't0', 'h'): setattr(d, name, getattr(d, name)[m])
    return d


# ------------------------------------------------------------------ part: ranks
def excitation(data, p):
    """Per-order matrices M_q: rows (sample, component), columns trees of order q (F/sigma, unit-normalized columns)."""
    out = {}
    for q in range(1, p+1):
        ts = B.trees(q)
        F = B.elementary_differentials(data.rhs, data.t0, data.y0, ts)            # (N, T, d)
        M = (F/torch.tensor([B.sigma(t) for t in ts])[None, :, None]).permute(0, 2, 1).reshape(-1, len(ts)).numpy()
        out[q] = M
    return out


def rank_info(M, tol=1e-9):
    nrm = np.linalg.norm(M, axis=0); Mn = M/np.where(nrm > 0, nrm, 1)
    sv = np.linalg.svd(Mn, compute_uv=False); r = int((sv > tol*sv[0]).sum()) if sv[0] > 0 else 0
    return r, float(sv[0]/sv[r-1]) if r else float('inf')


def ranks(p=6):
    res = {}
    print(f'{"family set":38s}' + ''.join(f'  order {q}' for q in range(1, p+1)) + '   joint<=5 (h=0.1)')
    for name, data in family_sets().items():
        M = excitation(data, p); row = {}
        cells = []
        for q in range(1, p+1):
            r, c = rank_info(M[q]); row[q] = dict(rank=r, trees=M[q].shape[1], cond=c)
            cells.append(f'{r:>3d}/{M[q].shape[1]:<3d}' + (f'({c:.0e})' if r > 1 else '       '))
        # joint matrix at a single h: columns h^q F_tau/sigma across all orders <= 5
        J = np.concatenate([0.1**q*M[q] for q in range(1, 6)], 1); rj, cj = rank_info(J)
        row['joint5'] = dict(rank=rj, trees=J.shape[1], cond=cj)
        res[name] = row
        print(f'{name:38s}' + ' '.join(f'{c:>14s}' for c in cells) + f'   {rj}/{J.shape[1]}', flush=True)
    json.dump(res, open(OUT/'rk_identifiability_ranks.json', 'w'), indent=1)


# ------------------------------------------------------------------ part: bias
def design_matrix(data, hs, scaled, s, ts):
    """Rows (h, sample, component), columns trees; weights as in notebook 06 (1/|h|^s if scaled)."""
    F = B.elementary_differentials(data.rhs, data.t0, data.y0, ts).numpy()   # (N, T, d)
    sig = np.array([B.sigma(t) for t in ts]); o = np.array([B.order(t) for t in ts])
    blocks = []
    for h in hs:
        w = 1/abs(h)**s if scaled else 1.
        blocks.append((w*np.sign(h)**o*abs(h)**o/sig)[None, :, None]*F)
    return np.concatenate([b_.transpose(0, 2, 1).reshape(-1, len(ts)) for b_ in blocks])


def fit_data(s, setting, z0, nfev=5000):
    data = rk.Problems(100, n=8); res, _ = residual_function(s, setting, data)
    jac = jacfwd(res); cache = {}
    def ev(x):
        if cache.get('x') is None or not np.array_equal(x, cache['x']):
            z = rk.tensor(x); cache.update(x=x.copy(), r=res(z).detach().numpy(), j=jac(z).detach().numpy())
        return cache
    sol = least_squares(lambda x: ev(x)['r'], z0, jac=lambda x: ev(x)['j'], x_scale='jac', max_nfev=nfev,
                        ftol=1e-15, xtol=1e-15, gtol=1e-15)
    return sol


def bias():
    rec = json.load(open(OUT/'rk_natural_recovery.json'))['runs']; data = rk.Problems(100, n=8); res = {}
    for s, p, warm in [(2, 2, ('Midpoint', 'Ralston', 'Heun')), (4, 4, ('RK4', '3/8'))]:
        lo, hi = B.up_to(p), [t for n in range(p+1, p+4) for t in B.trees(n)]
        for setting, (hs, scaled) in SETTINGS.items():
            best = None
            for name in warm:
                sol = fit_data(s, setting, pack(*rk.baseline(name)).numpy())
                if best is None or sol.cost < best[0].cost: best = (sol, name)
            sol, name = best; A, b = unpack(rk.tensor(sol.x), s)
            r_lo = B.residuals(A, b, lo).numpy(); r_hi = B.residuals(A, b, hi).numpy()
            Glo, Ghi = design_matrix(data, hs, scaled, s, lo), design_matrix(data, hs, scaled, s, hi)
            pred = -np.linalg.lstsq(Glo, Ghi@r_hi, rcond=None)[0]
            rand = [r['max_target_residual'] for r in rec if r['stages'] == s and r['setting'] == setting]
            res[f'{s} {setting}'] = dict(warm=name, warm_max=float(abs(r_lo).max()), pred_max=float(abs(pred).max()),
                                         per_order_warm=[float(abs(r_lo[[B.order(t) == q for t in lo]]).max()) for q in range(1, p+1)],
                                         per_order_pred=[float(abs(pred[[B.order(t) == q for t in lo]]).max()) for q in range(1, p+1)],
                                         random_init=rand, nfev=int(sol.nfev))
            v = res[f'{s} {setting}']
            print(f'{s} stages {setting:20s} warm({name}) minimizer max|r|={v["warm_max"]:.2e} per order '
                  f'{np.array2string(np.array(v["per_order_warm"]), precision=1)}  | linear prediction '
                  f'{np.array2string(np.array(v["per_order_pred"]), precision=1)} | random inits (nb06) '
                  f'{np.array2string(np.array(rand), precision=1)}  nfev {sol.nfev}', flush=True)
    json.dump(res, open(OUT/'rk_identifiability_bias.json', 'w'), indent=1)


# ------------------------------------------------------------------ part: window
def window(eps=1e-16):
    """Single positive step size h, order-p fit: predicted max error of each order's residual estimate,
    = bias from orders p+1..p+3 (at RK4 / Kutta-optimal, s = p = 4) + rounding eps*|y| propagated by G^+."""
    out = {}
    for name, data in {'nb06 all four': rk.Problems(100, n=8), 'suite: all 8 families': suite(range(8), n=8)}.items():
        A, b = rk.baseline('RK4'); lo, hi = B.up_to(4), [t for n in range(5, 8) for t in B.trees(n)]
        r_hi = B.residuals(A, b, hi).numpy(); rows = []
        for h in np.geomspace(1e-4, 0.5, 23):
            Glo, Ghi = design_matrix(data, [h], False, 4, lo), design_matrix(data, [h], False, 4, hi)
            P = np.linalg.pinv(Glo); bias_ = abs(P@Ghi@r_hi)
            noise = eps*np.sqrt((P**2).sum(1))*float(data.y0.abs().max())
            per = [float((bias_+noise)[[B.order(t) == q for t in lo]].max()) for q in range(1, 5)]
            rows.append(dict(h=float(h), per_order=per))
        out[name] = rows
        print(name)
        for q in range(4):
            e = np.array([r['per_order'][q] for r in rows]); i = e.argmin()
            print(f'  order {q+1}: best achievable max|r| {e[i]:.1e} at h={rows[i]["h"]:.1e};  '
                  f'h with error < 1e-6: {[round(r["h"], 4) for r in rows if r["per_order"][q] < 1e-6][:1]}..'
                  f'{[round(r["h"], 4) for r in rows if r["per_order"][q] < 1e-6][-1:]}')
    json.dump(out, open(OUT/'rk_identifiability_window.json', 'w'), indent=1)


# ------------------------------------------------------------------ part: design (per-order projected loss)
def vander(hs, Q): return np.array([[h**q for q in range(1, Q+1)] for h in hs])


def projected_residual(data, hs, targets, s, p, Q=None):
    """Residual vector: for orders q<=p, (V^+ e)_q / RMS((V^+ target)_q). e = increment(theta, h) - target(h)."""
    Q = Q or len(hs); Vp = torch.tensor(np.linalg.pinv(vander(hs, Q)))           # (Q, m)
    T = torch.stack(targets)                                                       # (m, N, d)
    Tq = torch.einsum('qm,mnd->qnd', Vp, T)[:p]
    scale = Tq.square().mean((1, 2)).sqrt()                                        # (p,)
    n = T[0].numel()
    def res(z):
        A, b = unpack(z, s)
        E = torch.stack([increment(data.rhs, data.t0, data.y0, h, A, b) for h in hs])-T
        Eq = torch.einsum('qm,mnd->qnd', Vp, E)[:p]/scale[:, None, None]
        return Eq.flatten()/np.sqrt(p*n)
    return res


def conventional_residual(data, hs, targets, s):
    """Notebook-06 style: all errors divided by |h|^s, one global normalization."""
    def res(z):
        A, b = unpack(z, s)
        return torch.cat([((increment(data.rhs, data.t0, data.y0, h, A, b)-T)/abs(h)**s).flatten()
                          for h, T in zip(hs, targets)])
    z = pack(*rk.Tableau(s, 'free', 0)()).detach(); c = res(z).square().mean().sqrt().item()
    return lambda z: res(z)/(c*np.sqrt(len(res(z))))


def order_residual_fun(s, p):
    ts = B.up_to(p)
    return lambda z: B.residuals(*unpack(z, s), ts)


def solve(res, z0, nfev):
    jac = jacfwd(res); cache = {}
    def ev(x):
        if cache.get('x') is None or not np.array_equal(x, cache['x']):
            z = rk.tensor(x); cache.update(x=x.copy(), r=res(z).detach().numpy(), j=jac(z).detach().numpy())
        return cache
    return least_squares(lambda x: ev(x)['r'], z0, jac=lambda x: ev(x)['j'], x_scale='jac', max_nfev=nfev,
                         ftol=1e-15, xtol=1e-15, gtol=1e-15)


def conv_slope(A, b, data_fn):
    """Global error slope at T = 1 over 4 families/suite, reference by the problem set."""
    errs = []; ns = [10, 20, 40, 80]
    for n in ns:
        d = data_fn(); h = torch.full_like(d.t0, 1/n); y = d.y0
        for k in range(n): y = rk.step(d.rhs, d.t0+k*h, y, h, A, b)
        errs.append(float((y-d.final(h*n)).abs().max()))
    return float(np.polyfit(np.log(1/np.array(ns[-3:])), np.log(errs[-3:]), 1)[0]), errs


def design(s, p, data, hs, target_fn, seeds, nfev, slope_fn, tag, thr=1e-6):
    targets = [target_fn(h) for h in hs]
    losses = {'projected (per order)': projected_residual(data, hs, targets, s, p),
              'conventional |h|^-s': conventional_residual(data, hs, targets, s),
              'conventional, positive h only': conventional_residual(data, [h for h in hs if h > 0],
                                                                     [T for h, T in zip(hs, targets) if h > 0], s),
              'direct order conditions (oracle)': order_residual_fun(s, p)}
    rfun = order_residual_fun(s, p); out = {}
    for name, res in losses.items():
        rows = []
        for seed in seeds:
            z0 = pack(*rk.Tableau(s, 'free', seed)()).detach().numpy(); t0 = time.time()
            sol = solve(res, z0, nfev); z = rk.tensor(sol.x); A, b = unpack(z, s)
            r = rfun(z).detach().numpy(); ok = bool(abs(r).max() < thr)
            slope = slope_fn(A, b)[0] if ok else None
            rows.append(dict(seed=seed, max_res=float(abs(r).max()),
                             per_order=[float(abs(r[[B.order(t) == q for t in B.up_to(p)]]).max()) for q in range(1, p+1)],
                             nfev=int(sol.nfev), slope=slope, A=A.tolist(), b=b.tolist(), sec=time.time()-t0))
            print(f'  {name:34s} seed {seed}: max|r| {rows[-1]["max_res"]:.1e} per order '
                  f'{np.array2string(np.array(rows[-1]["per_order"]), precision=0)} nfev {sol.nfev} slope {slope}', flush=True)
        out[name] = rows
        print(f'{name}: recovered {sum(r["max_res"] < thr for r in rows)}/{len(rows)} (max|r| < {thr:g})', flush=True)
        json.dump(out, open(OUT/f'rk_identifiability_{tag}.json', 'w'), indent=1)


def design4(seeds=range(10)):
    data = rk.Problems(100, n=8)
    hs = [-.2, -.15, -.1, -.05, .05, .1, .15, .2]
    def fresh():
        d = rk.Problems(300, n=6); d.final = lambda dt, d=d: d.exact(dt); return d
    design(4, 4, data, hs, lambda h: data.exact(h)-data.y0, seeds, 800,
           lambda A, b: conv_slope(A, b, fresh), 'design4')


def design6(seeds=range(10)):
    from rk_adaptive import Suite
    data = Suite(100, 8, range(7), fixed_h=0.1)           # Brusselator held out (its large derivatives
    hs = list(0.1*np.cos(np.pi*(np.arange(12)+.5)/12))     # contaminate the h-projection); 12 Chebyshev steps
    def target(h):
        return data.reference(data.t0, data.y0, torch.full_like(data.t0, h), nsub=1024)-data.y0
    def fresh():
        d = Suite(300, 4, range(8), fixed_h=0.1)
        d.final = lambda dt, d=d: d.reference(d.t0, d.y0, dt, nsub=2048); return d
    design(6, 5, data, hs, target, seeds, 2000, lambda A, b: conv_slope(A, b, fresh), 'design6', thr=1e-5)


if __name__ == '__main__':
    dict(ranks=ranks, bias=bias, window=window, design4=design4, design6=design6)[sys.argv[1]]()

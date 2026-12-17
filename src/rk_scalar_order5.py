"""Scalar ODEs: an equation-dependent 4-stage explicit method of local order 5?

For a 4-stage order-4 tableau in Kutta's (c2, c3) chart the local error is
    LTE = h^5 E(c; t, y) + O(h^6),   E(c; t, y) = sum_{|tau|=5} e_tau(c) F_tau(t, y).
For a SCALAR equation E is one real number, so {c : E(c; t, y) = 0} is generically a curve in the (c2, c3)
plane. If the curve meets a region where the tableau coefficients are bounded, choosing c on it at every step
gives LTE = O(h^6); the choice depends only on (t_n, y_n), coefficients stay bounded, so the global error is
O(h^5): a 4-stage, equation-dependent method of order 5 (it needs exact derivatives of f up to order 4, so
it is a statement about what a 4-stage RK step can do, not a cheap method).

Obstructions predicted by the B-series:
  - two error coefficients are the same for every member of the family (tall tree f'f'f'f'f: -1/120;
    f''(f'f'f, f): +1/120), so a root needs the variable trees to cancel them;
  - linear autonomous y' = -a y: only the tall tree is nonzero -> no root anywhere;
  - near an equilibrium (f -> 0) the tall tree dominates (other trees carry extra factors of f), so the root
    curve must leave any bounded region.

Parts:  feas  -- for many states per problem: does a bounded root exist? how far from Ralston's point?
        conv  -- global error vs h at T = 1 (and T = 3 for equilibrium-approaching problems) for RK4, Ralston,
                 min-|E| selector (grid), root selector (order-5 attempt, falls back to min-|E|),
                 Ralston + leading-term correction (order 5 by construction), Dormand-Prince 5th order.
"""
import json, math, sys, time
import numpy as np
import torch
from rk_order4 import kutta, batched_step
from rk_adaptive_derivs import TREES, err_coeffs, elementary_differentials

torch.set_default_dtype(torch.float64)
T = lambda x: torch.as_tensor(x, dtype=torch.float64)
C_RAL = (0.4, (14-3*math.sqrt(5))/16)
BOUND = 20.0          # admissible tableaux: max |a_ij|, |b_i| <= BOUND

# ---------------------------------------------------------------- scalar problems (params a, g per instance)
PROBLEMS = {
    'linear':     (lambda t, y, a, g: -a*y,                                   (0.2, 0.9)),
    'logistic':   (lambda t, y, a, g: a*y*(1-y),                              (0.1, 0.9)),
    'quadratic':  (lambda t, y, a, g: -a*y*y,                                 (0.3, 1.5)),
    'cubic':      (lambda t, y, a, g: -a*y**3,                                (0.3, 1.5)),
    'bistable':   (lambda t, y, a, g: a*y*(1-y)*(y-0.3),                      (0.35, 0.95)),
    'gompertz':   (lambda t, y, a, g: -a*y*torch.log(y),                      (0.1, 0.9)),
    'sine':       (lambda t, y, a, g: -a*torch.sin(3*y),                      (0.2, 0.9)),
    'forced lin': (lambda t, y, a, g: -a*y+g*torch.sin(3*t),                  (0.2, 0.9)),
    'riccati':    (lambda t, y, a, g: g*torch.cos(2*t)-a*y*y,                 (0.2, 0.9)),
}
NAMES = list(PROBLEMS)


class Scalar:
    def __init__(self, name, n, seed, fixed_h=None):
        rng = np.random.default_rng(seed); f, (lo, hi) = PROBLEMS[name]
        self.f, self.name = f, name
        self.a = T(rng.uniform(0.5, 2.0, n)); self.g = T(rng.uniform(0.5, 1.5, n))
        self.y0 = T(rng.uniform(lo, hi, (n, 1))); self.t0 = T(rng.uniform(0, 1, n))

    def rhs(self, t, y):
        return self.f(t, y[:, 0], self.a, self.g)[:, None]

    def reference(self, t, y, h, nsub=64):
        A = T([[0, 0, 0, 0], [.5, 0, 0, 0], [0, .5, 0, 0], [0, 0, 1, 0]]); b = T([1/6, 1/3, 1/3, 1/6])
        dt = h/nsub
        for i in range(nsub):
            y = batched_step(self.rhs, t+i*dt, y, dt, A.expand(len(y), 4, 4), b.expand(len(y), 4))
        return y


# ---------------------------------------------------------------- grid over the chart (precomputed)
def chart_grid(n=260, lo=-1.0, hi=1.6):
    g = lo+(np.arange(n)+.5)*(hi-lo)/n
    g3 = g+0.37*(hi-lo)/n                    # offset so no grid point lies exactly on c2 = c3
    C2, C3 = np.meshgrid(g, g3, indexing='ij')
    c2, c3 = T(C2.ravel()), T(C3.ravel())
    with torch.no_grad():
        A, b = kutta(c2, c3); e = err_coeffs(c2, c3)
    size = torch.maximum(A.abs().flatten(1).max(1).values, b.abs().max(1).values)
    ok = torch.isfinite(e).all(1) & torch.isfinite(size) & (size <= BOUND)
    return dict(c=torch.stack([c2, c3], 1), e=torch.nan_to_num(e), ok=ok, n=n)


GRID = None


def E_values(F):
    """F (B, 9) scalar elementary differentials -> E on the grid (B, G)."""
    return F@GRID['e'].T


def newton_root(c, F, iters=6):
    """Minimum-norm Newton steps on E(c) = 0 from c (B,2); returns c and |E| after."""
    for _ in range(iters):
        c = c.detach().requires_grad_(True)
        E = (err_coeffs(c[:, 0], c[:, 1])*F).sum(-1)
        g, = torch.autograd.grad(E.sum(), c)
        c = c-(E/(g.pow(2).sum(-1)+1e-30))[:, None]*g
    with torch.no_grad():
        E = (err_coeffs(c[:, 0], c[:, 1])*F).sum(-1)
    return c.detach(), E.abs()


def tableau_size(c):
    A, b = kutta(c[:, 0], c[:, 1])
    return torch.maximum(A.abs().flatten(1).max(1).values, b.abs().max(1).values)


def select(F, anchor=C_RAL):
    """Per instance: (root selector c, root found?, min-|E| grid c, relative |E| at both)."""
    E = E_values(F)                                                   # (B, G)
    n = GRID['n']; Eg = E.view(-1, n, n); ok = GRID['ok'].view(n, n)
    # cells straddling the zero set (sign change to a right/up neighbour), both ends admissible
    s = torch.sign(Eg)
    cross = torch.zeros_like(Eg, dtype=torch.bool)
    cross[:, :-1, :] |= (s[:, :-1, :]*s[:, 1:, :] <= 0) & ok[:-1, :] & ok[1:, :]
    cross[:, :, :-1] |= (s[:, :, :-1]*s[:, :, 1:] <= 0) & ok[:, :-1] & ok[:, 1:]
    cross = cross.view(len(F), -1)
    d = (GRID['c']-T(anchor)).norm(dim=-1)                            # (G,)
    dist = torch.where(cross, d[None], torch.full_like(E, float('inf')))
    has = torch.isfinite(dist.min(1).values)
    c0 = GRID['c'][dist.argmin(1)]
    absE = torch.where(GRID['ok'][None], E.abs(), torch.full_like(E, float('inf')))
    cmin = GRID['c'][absE.argmin(1)]
    scale = (GRID['e'].abs().max(0).values*F.abs()).sum(-1)+1e-300  # size of the variable+fixed terms
    # Newton from two starts (crossing cell nearest the anchor, and the grid min-|E| point); accept a result
    # only if it is admissible AND actually a root (|E| tiny relative to the size of the terms)
    best_c, best_E = cmin.clone(), torch.full((len(F),), float('inf'))
    for start in (c0, cmin):
        cr, Er = newton_root(start, F)
        good = (tableau_size(cr) <= BOUND) & torch.isfinite(Er) & (Er < 1e-10*scale)
        better = good & (Er < best_E)
        best_c[better] = cr[better]; best_E[better] = Er[better]
    has = torch.isfinite(best_E); c0 = best_c
    c = torch.where(has[:, None], c0, cmin)
    Eral = (err_coeffs(T([anchor[0]]), T([anchor[1]]))*F).sum(-1).abs()
    return c, has, cmin, Eral/scale


# ---------------------------------------------------------------- steppers
def chart_step(c):
    def step(prob, t, y, h):
        A, b = kutta(T([c[0]]).expand(len(y)), T([c[1]]).expand(len(y)))
        return batched_step(prob.rhs, t, y, h, A, b)
    return step


def rk4_step(prob, t, y, h):
    A = T([[0, 0, 0, 0], [.5, 0, 0, 0], [0, .5, 0, 0], [0, 0, 1, 0]]); b = T([1/6, 1/3, 1/3, 1/6])
    return batched_step(prob.rhs, t, y, h, A.expand(len(y), 4, 4), b.expand(len(y), 4))


class Selector:
    def __init__(self, mode): self.mode, self.found, self.total = mode, 0, 0

    def __call__(self, prob, t, y, h):
        F, _, _ = elementary_differentials(prob.rhs, t, y); F = F[..., 0]
        c, has, cmin, _ = select(F)
        if self.mode == 'minE': c = cmin
        self.found += int(has.sum()); self.total += len(has)
        A, b = kutta(c[:, 0], c[:, 1])
        with torch.no_grad():
            return batched_step(prob.rhs, t, y, h, A, b)


def corrected_step(prob, t, y, h):
    """Ralston step minus its leading error term: order 5 by construction (same derivative information)."""
    F, _, _ = elementary_differentials(prob.rhs, t, y); F = F[..., 0]
    E = (err_coeffs(T([C_RAL[0]]), T([C_RAL[1]]))*F).sum(-1)
    return chart_step(C_RAL)(prob, t, y, h)-(h**5*E)[:, None]


DP_A = [[], [1/5], [3/40, 9/40], [44/45, -56/15, 32/9], [19372/6561, -25360/2187, 64448/6561, -212/729],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656]]
DP_B = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]
DP_C = [0, 1/5, 3/10, 4/5, 8/9, 1]


def dopri5_step(prob, t, y, h):
    ks = []
    for i in range(6):
        yi = y+h[:, None]*sum(DP_A[i][j]*ks[j] for j in range(i)) if i else y
        ks.append(prob.rhs(t+DP_C[i]*h, yi))
    return y+h[:, None]*sum(DP_B[i]*ks[i] for i in range(6))


# ---------------------------------------------------------------- parts
def feas(n=400):
    out = {}
    for name in NAMES:
        p = Scalar(name, n, 11)
        # states along the exact trajectory up to T = 3 (approaching equilibria where they exist)
        rows = []
        for Tt in (0.0, 1.0, 3.0):
            y = p.reference(p.t0, p.y0, torch.full((n,), max(Tt, 1e-9)), nsub=max(int(Tt*64), 1)) if Tt > 0 else p.y0
            t = p.t0+Tt
            F, f0, _ = elementary_differentials(p.rhs, t, y); F = F[..., 0]
            c, has, _, relRal = select(F)
            d = (c[has]-T(C_RAL)).norm(dim=-1)
            rows.append(dict(T=Tt, frac_root=has.double().mean().item(),
                             median_dist=d.median().item() if has.any() else float('nan'),
                             median_f=f0.abs().median().item()))
        out[name] = rows
        print(f'{name:11s} ' + '  '.join(f'T={r["T"]:.0f}: root {r["frac_root"]:.2f} (dist {r["median_dist"]:.2f}, |f| {r["median_f"]:.2e})' for r in rows), flush=True)
    return out


def conv(n=24, Tend=1.0, ns=(10, 20, 40, 80, 160, 320)):
    out = {}
    for name in NAMES:
        p = Scalar(name, n, 21)
        ref = p.reference(p.t0, p.y0, torch.full((n,), Tend), nsub=8192)
        methods = {'RK4': rk4_step, 'Ralston': chart_step(C_RAL), 'min-|E| selector': Selector('minE'),
                   'root selector (order-5 attempt)': Selector('root'), 'Ralston + correction': corrected_step,
                   'Dormand-Prince 5 (6 stages)': dopri5_step}
        res = {}
        for mname, st in methods.items():
            errs = []
            for m in ns:
                h = torch.full((n,), Tend/m); y = p.y0
                for i in range(m):
                    y = st(p, p.t0+i*h, y, h)
                    y = y.detach()
                errs.append(((y-ref)**2).mean().sqrt().item())
            e = np.array(errs); ok = e > 1e-13          # stay above round-off for the slope
            idx = np.where(ok)[0][-3:] if ok.sum() >= 3 else np.arange(len(ns))[:3]
            slope = float(np.polyfit(np.log(1/np.array(ns)[idx]), np.log(e[idx]), 1)[0])
            r = dict(errs=errs, slope=slope)
            if isinstance(st, Selector): r['root_fraction'] = st.found/max(st.total, 1)
            res[mname] = r
        out[name] = res
        print(f'== {name} (T={Tend})', flush=True)
        for mname, r in res.items():
            extra = f"  roots found {r['root_fraction']:.2f}" if 'root_fraction' in r else ''
            print(f'   {mname:32s} slope {r["slope"]:5.2f}  err@h={Tend/ns[2]:.4f} {r["errs"][2]:.2e}  err@h={Tend/ns[-1]:.5f} {r["errs"][-1]:.2e}{extra}', flush=True)
    return out


if __name__ == '__main__':
    GRID = chart_grid()
    print('admissible grid fraction', GRID['ok'].double().mean().item())
    part = sys.argv[1]; res = {}
    if part in ('feas', 'all'): res['feas'] = feas()
    if part in ('conv', 'all'):
        res['conv_T1'] = conv()
        res['conv_T3'] = conv(Tend=3.0, ns=(30, 60, 120, 240, 480))
    json.dump(res, open(f'results/rk_scalar_order5_{part}.json', 'w'))

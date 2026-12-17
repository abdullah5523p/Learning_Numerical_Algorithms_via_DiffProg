"""Does exact local derivative information suffice to choose the order-4 tableau on UNSEEN families?

For any 4-stage order-4 tableau the local error is
    LTE = h^5 sum_{|tau|=5} (1/sigma(tau)) (Phi_tau(A, b) - 1/gamma(tau)) F_tau(y) + O(h^6)
over the 9 rooted trees of order 5. Here the elementary differentials F_tau(y) are computed EXACTLY by
nested forward-mode AD (non-autonomous problems are autonomised, z = (t, y)). This is an expensive
"derivative oracle", not a practical method; it separates "the information is not available from cheap
features" from "the map is too hard to learn from 7 families".

  selector  no learning: per step, the box tableau (grid) minimising |h^5 sum_tau e_tau(c) F_tau| -- the
            leading term only, so it transfers by construction.
  deriv-*   the network sees rotation/scale-invariant summaries of the exact F_tau (plus log h and size
            ratios) and is trained on the 7 seen families with 384 instances/family (same as before),
            either on the trajectory log loss ('traj') or the per-step local-error loss ('local').
Usage: python rk_adaptive_derivs.py check | lofo <folds>
"""
import json, sys, time
import numpy as np
import torch
from torch.func import jvp
from rk_adaptive import *
from rk_adaptive_wideh import WTask, WIDE
from rk_adaptive_logloss import LogTask
from rk_adaptive_features import BOX, RLog, RW, metrics, conv_slope, GreedyOracle
from rk_adaptive_imitate import train_local

# order-5 trees: (name, sigma, gamma, Phi(A, b, c) for batched (B,4,4)/(B,4))
def _Ac(A, v): return (A@v[..., None])[..., 0]
TREES = [
    ('f4(f,f,f,f)',   24, 5,   lambda A, b, c: (b*c**4).sum(-1)),
    ('f3(f1f,f,f)',   2,  10,  lambda A, b, c: (b*_Ac(A, c)*c**2).sum(-1)),
    ('f2(f2(f,f),f)', 2,  15,  lambda A, b, c: (b*c*_Ac(A, c**2)).sum(-1)),
    ('f2(f1f1f,f)',   1,  30,  lambda A, b, c: (b*c*_Ac(A, _Ac(A, c))).sum(-1)),
    ('f2(f1f,f1f)',   2,  20,  lambda A, b, c: (b*_Ac(A, c)**2).sum(-1)),
    ('f1f3(f,f,f)',   6,  20,  lambda A, b, c: (b*_Ac(A, c**3)).sum(-1)),
    ('f1f2(f1f,f)',   1,  40,  lambda A, b, c: (b*_Ac(A, c*_Ac(A, c))).sum(-1)),
    ('f1f1f2(f,f)',   2,  60,  lambda A, b, c: (b*_Ac(A, _Ac(A, c**2))).sum(-1)),
    ('f1f1f1f1f',     1,  120, lambda A, b, c: (b*_Ac(A, _Ac(A, _Ac(A, c)))).sum(-1)),
]


def err_coeffs(c2, c3):
    """(B, 9) leading error coefficients e_tau = (Phi_tau - 1/gamma)/sigma."""
    A, b = kutta(c2, c3); c = A.sum(-1)
    return torch.stack([(phi(A, b, c)-1/g)/s for _, s, g, phi in TREES], -1)


def elementary_differentials(rhs, t, y):
    """Exact F_tau(y) for the 9 order-5 trees, y-components: (B, 9, 2). Also f'f (B,2)."""
    z = torch.cat([t[:, None], y], -1)
    F = lambda z: torch.cat([torch.ones_like(z[:, :1]), rhs(z[:, 0], z[:, 1:])], -1)
    def d(fun, v):                           # directional derivative operator
        return lambda z: jvp(fun, (z,), (v(z) if callable(v) else v,))[1]
    f0 = F(z)
    def D1(v): return jvp(F, (z,), (v,))[1]
    def D2(u, v): return jvp(lambda w: jvp(F, (w,), (u,))[1], (z,), (v,))[1]
    def D3(u, v, w): return jvp(lambda x: jvp(lambda q: jvp(F, (q,), (u,))[1], (x,), (v,))[1], (z,), (w,))[1]
    def D4(u, v, w, r):
        return jvp(lambda x: jvp(lambda q: jvp(lambda p: jvp(F, (p,), (u,))[1], (q,), (v,))[1], (x,), (w,))[1], (z,), (r,))[1]
    f1f = D1(f0); f1f1f = D1(f1f); f2ff = D2(f0, f0)
    out = [D4(f0, f0, f0, f0), D3(f1f, f0, f0), D2(f2ff, f0), D2(f1f1f, f0), D2(f1f, f1f),
           D1(D3(f0, f0, f0)), D1(D2(f1f, f0)), D1(D1(f2ff)), D1(D1(f1f1f))]
    return torch.stack(out, 1)[..., 1:], f0[:, 1:], f1f[:, 1:]


def check():
    """Predicted leading LTE vs actual one-step error at small h, random box tableaux."""
    d = Suite(5, 8, range(8), fixed_h=1.0)
    c2 = T(np.random.default_rng(0).uniform(*BOX[0], len(d.kind))); c3 = T(np.random.default_rng(1).uniform(*BOX[1], len(d.kind)))
    Ft, _, _ = elementary_differentials(d.rhs, d.t0, d.y0); e = err_coeffs(c2, c3)
    A, b = kutta(c2, c3)
    for h in (0.02, 0.01, 0.005):
        hh = torch.full_like(d.t0, h)
        y1 = batched_step(d.rhs, d.t0, d.y0, hh, A, b); yr = d.reference(d.t0, d.y0, hh, nsub=64)
        pred = h**5*(e[..., None]*Ft).sum(1)
        rel = ((y1-yr)-pred).norm(dim=-1)/(y1-yr).norm(dim=-1)
        print(f'h {h}: median |actual - predicted| / |actual| = {rel.median():.3e}, max {rel.max():.3e}')


def deriv_features(rhs, t, y, h):
    Ft, f, f1f = elementary_differentials(rhs, t, y)
    G = Ft/T([s for _, s, _, _ in TREES])[None, :, None]       # sigma-weighted
    nf = f.norm(dim=-1, keepdim=True)+1e-300; e = f/nf
    nG = G.flatten(1).norm(dim=-1, keepdim=True)+1e-300
    g = G/nG[..., None]
    par = (g*e[:, None]).sum(-1); perp = e[:, None, 0]*g[..., 1]-e[:, None, 1]*g[..., 0]
    extra = torch.stack([torch.log(h), torch.log(h**4*nG[:, 0]/nf[:, 0]), torch.log(h*f1f.norm(dim=-1)/nf[:, 0]+1e-300)], -1)
    return torch.cat([par, perp, extra/10], -1).detach(), Ft.detach()


class DerivAdaptive(Adaptive):
    def __init__(self, box, init, width=32, seed=0):
        torch.nn.Module.__init__(self)
        torch.manual_seed(seed); self.box, self.mode = box, 'state'
        self.net = torch.nn.Sequential(torch.nn.Linear(21, width), torch.nn.Tanh(), torch.nn.Linear(width, width),
                                       torch.nn.Tanh(), torch.nn.Linear(width, 2))
        torch.nn.init.zeros_(self.net[-1].weight)
        u = [min(max((init[i]-box[i][0])/(box[i][1]-box[i][0]), .02), .98) for i in range(2)]
        with torch.no_grad(): self.net[-1].bias.copy_(torch.logit(T(u)))

    def __call__(self, rhs, t, y, h):
        x, _ = deriv_features(rhs, t, y.detach(), h)
        s = torch.sigmoid(self.net(x))
        lo = T([self.box[0][0], self.box[1][0]]); hi = T([self.box[0][1], self.box[1][1]])
        c = lo+(hi-lo)*s
        A, b = kutta(c[:, 0], c[:, 1])
        return batched_step(rhs, t, y, h, A, b), c


class PrincipalSelector:
    """No learning: per step, the grid tableau minimising the leading-term LTE norm."""
    def __init__(self, box, n=12):
        g2, g3 = np.linspace(*box[0], n), np.linspace(*box[1], n)
        self.grid = T([(a, b) for a in g2 for b in g3]); self.E = err_coeffs(self.grid[:, 0], self.grid[:, 1])  # (G, 9)

    @torch.no_grad()
    def __call__(self, rhs, t, y, h):
        Ft, _, _ = elementary_differentials(rhs, t, y)
        L = torch.einsum('gk,bkd->bgd', self.E, Ft).norm(dim=-1)        # (B, G)
        c = self.grid[L.argmin(-1)]
        A, b = kutta(c[:, 0], c[:, 1])
        return batched_step(rhs, t, y, h, A, b), c


@torch.no_grad()
def cache(task, init, steps=4):
    """Features, states and one-step references along the constant-tableau trajectory. Learned choices move
    the states only by ~local error (~1e-5), so cached features equal on-policy ones to that accuracy."""
    d = task.data; y = d.y0; st = chart(*init); X, Y, R = [], [], []
    for n in range(steps):
        t = d.t0+n*d.h; x, _ = deriv_features(d.rhs, t, y, d.h); X.append(x); Y.append(y)
        R.append(d.reference(t, y, d.h, nsub=16)); y, _ = st(d.rhs, t, y, d.h)
    return X, Y, R


def step_with(model, x, rhs, t, y, h):
    s = torch.sigmoid(model.net(x))
    lo = T([model.box[0][0], model.box[1][0]]); hi = T([model.box[0][1], model.box[1][1]]); c = lo+(hi-lo)*s
    A, b = kutta(c[:, 0], c[:, 1]); return batched_step(rhs, t, y, h, A, b)


def train_cached(model, task, va, X, Y, R, kind, iters=400, lr=3e-3):
    d = task.data; opt = torch.optim.Adam(model.parameters(), lr=lr); best = (float('inf'), None)
    for it in range(iters+1):
        if it % 40 == 0:
            with torch.no_grad(): v = va.balanced(model).item()
            if np.isfinite(v) and v < best[0]: best = (v, {k: x.clone() for k, x in model.state_dict().items()})
        if it == iters: break
        if kind == 'traj':                      # 4-step trajectory log loss (as LogTask.balanced)
            y, e = d.y0, 0
            for n in range(task.steps):
                y = step_with(model, X[n], d.rhs, d.t0+n*d.h, y, d.h); e = e+((y-task.target[n])**2).mean(-1)
            L = torch.log(task.group_mse(e/task.steps)).mean()
        else:                                   # per-step local error from the cached states
            L = sum(torch.log(((step_with(model, X[n], d.rhs, d.t0+n*d.h, Y[n], d.h)-R[n])**2).sum(-1).clamp_min(1e-300)).mean()
                    for n in range(len(X)))/len(X)
        opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.); opt.step()
    model.load_state_dict(best[1]); return best[0]


def lofo(folds, seeds=(0, 1)):
    res = {}
    for k in folds:
        t0 = time.time(); keep = [j for j in range(8) if j != k]
        tr_data = WTask(Suite(100, 384, keep, hs=WIDE)).data
        tr, va = RLog(Suite(100, 384, keep, hs=WIDE)), RLog(Suite(200, 192, keep, hs=WIDE))
        ho = RW(Suite(300, 128, [k], hs=WIDE)); iv = RW(Suite(300, 64, keep, hs=WIDE))
        init = box_optimum(BOX, tr); r = dict(init=init)
        sel = PrincipalSelector(BOX)
        for name, task in (('heldout', ho), ('in', iv)):
            m = metrics(task, sel); r[f'selector | {name}'] = m['geo']
            if name == 'heldout': r['selector per-h'] = per_h(task, sel)
        r['selector slope'] = conv_slope(sel, k)
        X, Y, R = cache(tr, init)
        for s in seeds:
            m = DerivAdaptive(BOX, init, seed=s); train_cached(m, tr, va, X, Y, R, 'traj')
            r[f'deriv traj s{s} | heldout'] = metrics(ho, m)['geo']; r[f'deriv traj s{s} | in'] = metrics(iv, m)['geo']
            m = DerivAdaptive(BOX, init, seed=s); train_cached(m, tr, va, X, Y, R, 'local')
            r[f'deriv local s{s} | heldout'] = metrics(ho, m)['geo']; r[f'deriv local s{s} | in'] = metrics(iv, m)['geo']
            if s == 0: r['deriv local slope'] = conv_slope(m, k)
        res[FAMS[k]] = r
        print(FAMS[k], f'({time.time()-t0:.0f}s)', {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
        json.dump(res, open(OUT/f'rk_adaptive_derivs_lofo_{"".join(map(str, folds))}.json', 'w'))


@torch.no_grad()
def per_h(task, stepper):
    r = task.group_mse(task.per_instance(stepper))/task.ref
    hid = torch.tensor([g % len(task.hs) for g in task.groups])
    return {str(task.hs[i]): torch.exp(torch.log(r[hid == i]).mean()).item() for i in sorted(set(hid.tolist()))}


if __name__ == '__main__':
    if sys.argv[1] == 'check': check()
    else: lofo([int(x) for x in sys.argv[2].split(',')])

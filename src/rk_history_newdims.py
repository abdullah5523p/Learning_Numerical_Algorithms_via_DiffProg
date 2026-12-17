"""Transfer of the free history selector to new, higher-dimensional families (prior fit on the 8 two-dimensional
suite families only): Lorenz-63 (d=3), Lorenz-96 (d=10), viscous Burgers semi-discretisation (d=16), and the
Robertson-free (non-stiff) Arenstorf-like restricted three-body problem (d=4).
Metric: per instance MSE over a 32-step rollout / RK4's, geometric mean per h, then over h.
Usage: python rk_history_newdims.py
"""
import json, time
import numpy as np
import torch
from rk_order4 import batched_step
from rk_adaptive import RK4A, RK4B, fixed, chart, OUT
from rk_history_selector import HistBayes, Refresh, LearnedPrior

torch.set_default_dtype(torch.float64)
T = torch.tensor


class Fam:
    def __init__(self, name, rhs, y0, hs, n, seed):
        g = torch.Generator().manual_seed(seed); self.name = name; self.rhs_ = rhs
        self.y0 = y0(n, g); self.t0 = torch.rand(n, generator=g); self.hs = hs
        self.par = None

    def rhs(self, t, y): return self.rhs_(t, y)


def lorenz63(t, y):
    x, yy, z = y.unbind(-1); return torch.stack([10*(yy-x), x*(28-z)-yy, x*yy-8/3*z], -1)


def lorenz96(t, y, F=8.0):
    return (torch.roll(y, -1, -1)-torch.roll(y, 2, -1))*torch.roll(y, 1, -1)-y+F


def burgers(t, u, nu=0.1):
    n = u.shape[-1]; dx = 2*np.pi/n
    up, um = torch.roll(u, -1, -1), torch.roll(u, 1, -1)
    return -u*(up-um)/(2*dx)+nu*(up-2*u+um)/dx**2


def threebody(t, y, mu=0.012277471):
    x, yy, vx, vy = y.unbind(-1)
    r1 = ((x+mu)**2+yy**2)**1.5; r2 = ((x-1+mu)**2+yy**2)**1.5
    ax = x+2*vy-(1-mu)*(x+mu)/r1-mu*(x-1+mu)/r2
    ay = yy-2*vx-(1-mu)*yy/r1-mu*yy/r2
    return torch.stack([vx, vy, ax, ay], -1)


FAMILIES = [
    ('lorenz63 (d=3)', lorenz63, lambda n, g: T([1., 1., 20.])+5*torch.randn(n, 3, generator=g), (0.002, 0.005, 0.01, 0.02)),
    ('lorenz96 (d=10)', lorenz96, lambda n, g: 8+torch.randn(n, 10, generator=g), (0.005, 0.01, 0.02, 0.05)),
    ('burgers (d=16)', burgers, lambda n, g: (lambda x: torch.sin(x)[None]*(1+0.5*torch.rand(n, 1, generator=g))
                                             + 0.3*torch.cos(2*x+6*torch.rand(n, 1, generator=g)))(torch.linspace(0, 2*np.pi, 17)[:-1]),
     (0.01, 0.02, 0.05, 0.1)),
    ('3-body (d=4)', threebody, lambda n, g: T([0.994, 0., 0., -2.0015851063790825])+0.01*torch.randn(n, 4, generator=g)
     + T([0.2, 0., 0., 0.])*torch.rand(n, 1, generator=g), (0.0005, 0.001, 0.002, 0.005)),
]


@torch.no_grad()
def rollout(stepper, rhs, t0, y0, h, steps):
    if hasattr(stepper, 'reset'): stepper.reset()
    y, out = y0, []
    for n in range(steps):
        y, _ = stepper(rhs, t0+n*h, y, h); out.append(y)
    return torch.stack(out)


@torch.no_grad()
def reference(rhs, t0, y0, h, steps, nsub=64):
    y, out = y0, []; dt = h/nsub; n = len(y0)
    for k in range(steps):
        for i in range(nsub):
            y = batched_step(rhs, t0+k*h+i*dt, y, dt, RK4A.expand(n, 4, 4), RK4B.expand(n, 4))
        out.append(y)
    return torch.stack(out)


def main(steps=32, n=48):
    prior = LearnedPrior(list(range(8))); res = {}
    for name, rhs, y0f, hs in FAMILIES:
        t0 = time.time(); g = torch.Generator().manual_seed(7)
        y0 = y0f(n, g); ts = torch.rand(n, generator=g)
        methods = {'Ralston': chart(0.4, 0.45573725), 'best constant (box)': chart(0.2996, 0.5553), 'exact selector': Refresh(1),
                   'free, isotropic': HistBayes(W=4, p=6), 'free, learned prior (2-D families)': HistBayes(W=4, p=6, prior=prior)}
        r = {m: {} for m in methods}
        for hv in hs:
            h = torch.full((n,), hv); ref = reference(rhs, ts, y0, h, steps)
            mse = lambda st: ((rollout(st, rhs, ts, y0, h, steps)-ref)**2).mean((0, 2))
            base = mse(fixed(RK4A, RK4B)); ok = torch.isfinite(base) & (base > 0)
            for m, st in methods.items():
                ratio = mse(st)/base; k = ok & torch.isfinite(ratio) & (ratio > 0)
                r[m][str(hv)] = torch.exp(torch.log(ratio[k]).mean()).item()
        res[name] = {m: dict(per_h=v, geo=float(np.exp(np.mean(np.log(list(v.values())))))) for m, v in r.items()}
        print(f'{name} ({time.time()-t0:.0f}s)')
        for m, v in res[name].items():
            print(f"   {m:36s} geo {v['geo']:.3f}  per-h " + ' '.join(f'{x:.2f}' for x in v['per_h'].values()), flush=True)
    json.dump(res, open(OUT/'rk_history_newdims.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

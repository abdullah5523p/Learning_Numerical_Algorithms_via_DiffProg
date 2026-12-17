"""Extensive study of the state-dependent order-4 tableau (idea 1b).

Every step picks (c2, c3) = box(g_theta(features at the start of the step)) and uses Kutta's exact
4-stage order-4 tableau for that point. The box is a closed pole-free cell of the (c2, c3) chart, so the
coefficients are uniformly bounded and the scheme has global order 4 for ANY network output.

Problem suite: 8 two-dimensional families (rotation is excluded from training: on linear autonomous
problems every order-4 tableau gives the identical step, so it carries no signal; it is kept as a check).
References: classical RK4 with NSUB substeps per step (relative error ~ NSUB^-4 of the tested error).

Loss: "balanced" = mean over (family, h) groups of MSE / MSE(RK4).

Stages (run `python rk_adaptive.py <stage>`):
  map    balanced loss over the chart, per-family maps and oracles
  main   in-distribution comparison: RK4, 3/8, best constant, adaptive (raw / scale-free features),
         random-in-box control, free state-dependent tableau (no order conditions), free constant
  lofo   leave-one-family-out transfer
  ablate box / width / data-size ablations
  cost   wall-clock overhead per step
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from rk_order4 import kutta, batched_step

torch.set_default_dtype(torch.float64)
T = lambda x: torch.as_tensor(x, dtype=torch.float64)
FAMS = ['logistic', 'triangular', 'forced', 'vanderpol', 'lotka', 'pendulum', 'duffing', 'brusselator']
HS = (0.05, 0.1, 0.2)
NSUB = 64
SHIFT = 1.3
OUT = Path('results'); OUT.mkdir(exist_ok=True)
RK4A = T([[0, 0, 0, 0], [.5, 0, 0, 0], [0, .5, 0, 0], [0, 0, 1, 0]]); RK4B = T([1/6, 1/3, 1/3, 1/6])
R38A = T([[0, 0, 0, 0], [1/3, 0, 0, 0], [-1/3, 1, 0, 0], [1, -1, 1, 0]]); R38B = T([1/8, 3/8, 3/8, 1/8])


# ============================================================ problem suite
class Suite:
    """n instances per family in `fams` (indices into FAMS, plus 8 = rotation), each with its own
    parameters, y0, t0 and h. `scale` > 1 widens parameter ranges (distribution shift)."""
    RANGES = {  # (a, b, g) ranges and y0 box per family
        'logistic': ((.3, 1.5), (.5, 2), (0, 0), (.15, .85)),
        'triangular': ((.3, 1.5), (.5, 2), (.2, .8), (.15, .85)),
        'forced': ((.3, 1.5), (.5, 2), (.2, .8), (.15, .85)),
        'vanderpol': ((.5, 2), (0, 0), (0, 0), (-2, 2)),
        'lotka': ((.5, 1.5), (.5, 1.5), (.5, 1.5), (.3, 2)),
        'pendulum': ((.5, 2), (0, .3), (0, 0), (-2, 2)),
        'duffing': ((.5, 1.5), (.2, 1.5), (0, .3), (-1.5, 1.5)),
        'brusselator': ((.7, 1.3), (1.5, 3), (0, 0), (.3, 3)),
        'rotation': ((.3, 1.5), (.5, 2), (0, 0), (.15, .85)),
    }

    def __init__(self, seed, n=128, fams=range(8), fixed_h=None, hs=HS, scale=1.0):
        rng = np.random.default_rng(seed)
        fams = list(fams)
        self.kind = torch.tensor(np.repeat(fams, n))
        N = len(self.kind); P = np.zeros((N, 3)); Y = np.zeros((N, 2))
        names = FAMS+['rotation']
        for i, k in enumerate(self.kind.tolist()):
            ra, rb, rg, ry = self.RANGES[names[k]]
            for j, r in enumerate((ra, rb, rg)):
                mid, half = (r[0]+r[1])/2, (r[1]-r[0])/2*scale
                P[i, j] = rng.uniform(max(mid-half, 0), mid+half)
            mid, half = (ry[0]+ry[1])/2, (ry[1]-ry[0])/2*scale
            Y[i] = rng.uniform(mid-half, mid+half, 2)
            if names[k] in ('logistic', 'lotka', 'brusselator'):
                Y[i] = np.clip(Y[i], .02, None) if names[k] != 'logistic' else np.clip(Y[i], .02, .98)
        self.a, self.b, self.g = T(P[:, 0]), T(P[:, 1]), T(P[:, 2])
        self.y0 = T(Y); self.t0 = T(rng.uniform(0, 1, N))
        self.h = T(rng.choice(hs, N) if fixed_h is None else np.full(N, fixed_h))
        self.fams = fams

    def subset(self, mask):
        s = object.__new__(Suite)
        for k in ('kind', 'a', 'b', 'g', 'y0', 't0', 'h'):
            setattr(s, k, getattr(self, k)[mask])
        s.fams = sorted(set(s.kind.tolist())); return s

    def rhs(self, t, y):
        u, v = y.unbind(-1); a, b, g = self.a, self.b, self.g
        opts = torch.stack([
            torch.stack([a*u*(1-u), b*v*(1-v)], -1),                                  # logistic
            torch.stack([-a*u, -b*v+g*u*u], -1),                                      # triangular
            torch.stack([-a*u+g*torch.sin(b*t), -a*v+g*torch.cos(b*t)], -1),          # forced
            torch.stack([v, a*(1-u*u)*v-u], -1),                                      # van der Pol
            torch.stack([u*(a-b*v), v*(g*u-1)], -1),                                  # Lotka-Volterra
            torch.stack([v, -a*torch.sin(u)-b*v], -1),                                # damped pendulum
            torch.stack([v, -a*u-b*u**3-g*v], -1),                                    # Duffing
            torch.stack([a-(b+1)*u+u*u*v, b*u-u*u*v], -1),                            # Brusselator
            torch.stack([-a*u-b*v, b*u-a*v], -1)], 1)                                 # rotation
        return opts[torch.arange(len(y)), self.kind]

    def reference(self, t, y, h, nsub=NSUB):
        """Accurate one-step solution from (t, y) over h (per-instance h)."""
        dt = h/nsub
        for i in range(nsub):
            y = batched_step(self.rhs, t+i*dt, y, dt, RK4A.expand(len(y), 4, 4), RK4B.expand(len(y), 4))
        return y


def rollout_targets(data, steps):
    """Reference trajectory at the step points (steps, N, 2)."""
    y, out = data.y0, []
    for n in range(steps):
        y = data.reference(data.t0+n*data.h, y, data.h); out.append(y)
    return torch.stack(out)


# ============================================================ steppers
def fixed(A, b):
    def step(rhs, t, y, h):
        return batched_step(rhs, t, y, h, A.expand(len(y), *A.shape), b.expand(len(y), *b.shape)), None
    return step


def chart(c2, c3):
    A, b = kutta(T([c2]), T([c3])); return fixed(A[0], b[0])


def features(kind, y, h, k1):
    hk = h[:, None]*k1
    if kind == 'raw':          # state, step size, Euler increment
        return torch.cat([y, torch.log(h)[:, None], hk], -1)
    if kind == 'scalefree':    # no absolute state: Euler increment, its size, step size
        return torch.cat([hk, torch.log(hk.norm(dim=-1, keepdim=True)+1e-12), torch.log(h)[:, None]], -1)
    if kind == 'logh':         # step size only: an h-dependent (not state-dependent) tableau
        return torch.log(h)[:, None]
    if kind == 'logh+fam':     # step size + one-hot family label (oracle-style conditioning)
        raise ValueError('needs family labels')
    raise ValueError(kind)


FDIM = dict(raw=5, scalefree=4, logh=1)


class Adaptive(torch.nn.Module):
    """(c2, c3) = box(MLP(features)). mode: 'state' (learned), 'const' (bias only), 'random' (uniform in box)."""
    def __init__(self, box, init, feats='scalefree', width=32, seed=0, mode='state'):
        super().__init__()
        torch.manual_seed(seed)
        self.box, self.feats, self.mode = box, feats, mode
        d = FDIM[feats]
        self.net = torch.nn.Sequential(torch.nn.Linear(d, width), torch.nn.Tanh(), torch.nn.Linear(width, width),
                                       torch.nn.Tanh(), torch.nn.Linear(width, 2))
        torch.nn.init.zeros_(self.net[-1].weight)
        u = [(init[i]-box[i][0])/(box[i][1]-box[i][0]) for i in range(2)]
        u = [min(max(x, .02), .98) for x in u]
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.logit(T(u)))

    def coeffs(self, t, y, h, k1):
        x = features(self.feats, y, h, k1)
        if self.mode == 'const': x = torch.zeros_like(x)
        s = torch.sigmoid(self.net(x)) if self.mode != 'random' else torch.rand(len(y), 2)
        lo = T([self.box[0][0], self.box[1][0]]); hi = T([self.box[0][1], self.box[1][1]])
        c = lo+(hi-lo)*s
        return c[:, 0], c[:, 1]

    def __call__(self, rhs, t, y, h):
        c2, c3 = self.coeffs(t, y, h, rhs(t, y))
        A, b = kutta(c2, c3)
        return batched_step(rhs, t, y, h, A, b), torch.stack([c2, c3], -1)


class FreeAdaptive(torch.nn.Module):
    """State-dependent 4-stage explicit tableau WITHOUT order conditions (only c = A1 and sum b = 1):
    the network outputs corrections to the 6 strictly-lower A entries and 3 b entries of an initial tableau."""
    def __init__(self, A0, b0, feats='scalefree', width=32, seed=0, const=False, scale=1e-3):
        super().__init__()
        torch.manual_seed(seed)
        self.feats, self.const, self.scale = feats, const, scale
        self.net = torch.nn.Sequential(torch.nn.Linear(FDIM[feats], width), torch.nn.Tanh(), torch.nn.Linear(width, width),
                                       torch.nn.Tanh(), torch.nn.Linear(width, 9))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)
        self.idx = torch.tril_indices(4, 4, -1)
        self.p0 = torch.cat([A0[self.idx[0], self.idx[1]], b0[:3]])

    def __call__(self, rhs, t, y, h):
        k1 = rhs(t, y); x = features(self.feats, y, h, k1)
        if self.const: x = torch.zeros_like(x)
        p = self.p0+self.scale*self.net(x)
        A = torch.zeros(len(y), 4, 4); A[:, self.idx[0], self.idx[1]] = p[:, :6]
        b = torch.cat([p[:, 6:], 1-p[:, 6:].sum(-1, keepdim=True)], -1)
        return batched_step(rhs, t, y, h, A, b), None


# ============================================================ losses / evaluation
class Task:
    """Fixed data + reference + RK4 normaliser per (family, h) group."""
    def __init__(self, data, steps=4):
        self.data, self.steps = data, steps
        self.target = rollout_targets(data, steps)
        hid = torch.tensor([HS.index(round(x, 6)) if round(x, 6) in HS else 0 for x in data.h.tolist()])
        self.group = data.kind*len(HS)+hid
        self.groups = sorted(set(self.group.tolist()))
        with torch.no_grad():
            self.ref = self.group_mse(self.per_instance(fixed(RK4A, RK4B)))

    def per_instance(self, stepper):
        y, e = self.data.y0, 0
        for n in range(self.steps):
            y, _ = stepper(self.data.rhs, self.data.t0+n*self.data.h, y, self.data.h)
            e = e+((y-self.target[n])**2).mean(-1)
        return e/self.steps

    def group_mse(self, e):
        return torch.stack([e[self.group == g].mean() for g in self.groups])

    def balanced(self, stepper):
        return (self.group_mse(self.per_instance(stepper))/self.ref).mean()

    def family_ratios(self, stepper):
        r = self.group_mse(self.per_instance(stepper))/self.ref
        fam = torch.tensor([g//len(HS) for g in self.groups])
        return {FAMS[k] if k < 8 else 'rotation': r[fam == k].mean().item() for k in sorted(set(fam.tolist()))}


def train(model, tr, va, iters=400, lr=3e-3, every=20):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = (float('inf'), None); hist = []
    for it in range(iters+1):
        if it % every == 0:
            with torch.no_grad():
                v = va.balanced(model).item()
            hist.append((it, v))
            if math.isfinite(v) and v < best[0]:
                best = (v, {k: x.clone() for k, x in model.state_dict().items()})
        if it == iters: break
        L = tr.balanced(model)
        if not torch.isfinite(L): break
        opt.zero_grad(); L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
    if best[1] is not None: model.load_state_dict(best[1])
    return dict(best_valid=best[0], hist=hist)


@torch.no_grad()
def convergence(stepper, fams, seed=900, n=16, ns=(10, 20, 40, 80, 160)):
    """Global error at T = 1 vs number of steps, per family; slope from the last 3 points."""
    out = {}
    for k in fams:
        d = Suite(seed, n, [k], fixed_h=1.0)
        ref = d.reference(d.t0, d.y0, d.h, nsub=2048)
        errs = []
        for m in ns:
            dm = Suite(seed, n, [k], fixed_h=1/m); y = dm.y0
            for i in range(m):
                y, _ = stepper(dm.rhs, dm.t0+i*dm.h, y, dm.h)
            errs.append(((y-ref)**2).mean().sqrt().item())
        sl = float(np.polyfit(np.log(1/np.array(ns[-3:])), np.log(errs[-3:]), 1)[0])
        out[FAMS[k] if k < 8 else 'rotation'] = dict(errs=errs, slope=sl)
    return out


@torch.no_grad()
def long_horizon(stepper, fams, h=0.1, Tend=10.0, seed=950, n=16):
    """RMSE over a T=10 trajectory vs the substepped reference, per family."""
    out = {}; m = int(round(Tend/h))
    for k in fams:
        d = Suite(seed, n, [k], fixed_h=h); y = yr = d.y0; se = 0
        for i in range(m):
            t = d.t0+i*d.h
            y, _ = stepper(d.rhs, t, y, d.h); yr = d.reference(t, yr, d.h, nsub=32)
            se = se+((y-yr)**2).mean().item()
        out[FAMS[k] if k < 8 else 'rotation'] = math.sqrt(se/m) if math.isfinite(se) else float('nan')
    return out


@torch.no_grad()
def h_transfer(stepper, fams, seed=970, n=64):
    """Balanced ratio vs RK4 at step sizes outside training."""
    out = {}
    for h in (0.02, 0.3, 0.4):
        d = Suite(seed, n, fams, fixed_h=h); tk = Task(d)
        out[str(h)] = tk.balanced(stepper).item()
    return out


def full_eval(stepper, test, test_shift, fams, rich=True):
    with torch.no_grad():
        r = dict(test=test.balanced(stepper).item(), family=test.family_ratios(stepper),
                 shift=test_shift.balanced(stepper).item(),
                 diverged=(~torch.isfinite(test.per_instance(stepper))).double().mean().item(),
                 diverged_shift=(~torch.isfinite(test_shift.per_instance(stepper))).double().mean().item())
    if rich:
        r['conv'] = convergence(stepper, fams+[8])
        r['long'] = long_horizon(stepper, fams)
        r['h'] = h_transfer(stepper, fams)
    return r


# ============================================================ stage: map
def stage_map(n_grid=160):
    tr = Task(Suite(100, 64))
    g = -1.0+(np.arange(n_grid)+.5)*2.5/n_grid             # c2, c3 in [-1, 1.5]
    Zb = np.full((n_grid, n_grid), np.nan); Zf = np.full((8, n_grid, n_grid), np.nan)
    fam = torch.tensor([x//len(HS) for x in tr.groups])
    t0 = time.time()
    with torch.no_grad():
        for i, c2 in enumerate(g):
            for j, c3 in enumerate(g):
                try:
                    r = tr.group_mse(tr.per_instance(chart(c2, c3)))/tr.ref
                except RuntimeError:
                    continue
                if not torch.isfinite(r).all(): continue
                Zb[i, j] = r.mean().item()
                for k in range(8): Zf[k, i, j] = r[fam == k].mean().item()
    # best point overall, refined with L-BFGS
    def refine(c2, c3, task):
        p = T([c2, c3]).requires_grad_()
        opt = torch.optim.LBFGS([p], max_iter=100, line_search_fn='strong_wolfe')
        def cl():
            opt.zero_grad(); L = task.balanced(chart_t(p)); L.backward(); return L
        opt.step(cl); return p.detach().tolist()
    i, j = np.unravel_index(np.nanargmin(Zb), Zb.shape)
    best = refine(g[i], g[j], tr)
    oracle = {}
    for k in range(8):
        ii, jj = np.unravel_index(np.nanargmin(Zf[k]), Zf[k].shape)
        oracle[FAMS[k]] = dict(c2=g[ii], c3=g[jj], train_ratio=Zf[k, ii, jj])
    res = dict(grid=g.tolist(), Z=np.nan_to_num(Zb, nan=-1).tolist(), Zf=np.nan_to_num(Zf, nan=-1).tolist(),
               best=best, best_ratio_grid=Zb[i, j], oracle=oracle, seconds=time.time()-t0)
    json.dump(res, open(OUT/'rk_adaptive_map.json', 'w'))
    print('best', best, 'grid ratio', Zb[i, j], 'seconds', round(res['seconds']))
    for k, v in oracle.items(): print(f'  oracle {k:12s} c2 {v["c2"]:.3f} c3 {v["c3"]:.3f} ratio {v["train_ratio"]:.3f}')
    return res


def chart_t(p):
    def step(rhs, t, y, h):
        A, b = kutta(p[:1], p[1:]); return batched_step(rhs, t, y, h, A.expand(len(y), 4, 4), b.expand(len(y), 4)), None
    return step


# ============================================================ stage: box selection (validation only)
def stage_select(box, init):
    tr, va, _, _ = data_tasks()
    cands = dict(main=box, **BOX_VARIANTS); res = {}
    for name, bx in cands.items():
        v = []
        for feats in ('raw', 'scalefree'):
            m = Adaptive(bx, init, feats=feats); v.append(train(m, tr, va)['best_valid'])
        res[name] = dict(box=bx, valid=v, mean=float(np.mean(v)))
        print(name, res[name], flush=True)
    best = min(res, key=lambda k: res[k]['mean'])
    cfg = json.load(open(OUT/'rk_adaptive_config.json')); cfg['chosen_box'] = res[best]['box']; cfg['select'] = res
    json.dump(cfg, open(OUT/'rk_adaptive_config.json', 'w')); print('chosen', best)


def train_free(A0, b0, tr, va, const=False, seed=0, lrs=(1e-4, 1e-3, 1e-2)):
    """Free (no order conditions) tableau; learning rate picked on validation."""
    best = None
    for lr in lrs:
        m = FreeAdaptive(A0, b0, seed=seed, const=const); info = train(m, tr, va, lr=lr); info['lr'] = lr
        if best is None or info['best_valid'] < best[1]['best_valid']: best = (m, info)
    return best


def box_optimum(box, task, n=25):
    """Best constant (c2, c3) on a grid over the box (no gradients; used as initialisation)."""
    best = (float('inf'), None)
    with torch.no_grad():
        for c2 in np.linspace(*box[0], n):
            for c3 in np.linspace(*box[1], n):
                v = task.balanced(chart(c2, c3)).item()
                if v < best[0]: best = (v, [float(c2), float(c3)])
    return best[1]


# ============================================================ stage: main
def data_tasks(fams=range(8), n_train=256, n_valid=128, n_test=128):
    fams = list(fams)
    return (Task(Suite(100, n_train, fams)), Task(Suite(200, n_valid, fams)), Task(Suite(300, n_test, fams)),
            Task(Suite(400, n_test, fams, scale=SHIFT)))


def stage_main(box, init, seeds=(0, 1, 2)):
    tr, va, te, ts = data_tasks()
    fams = list(range(8)); res = dict(box=box, init=init)
    def rec(name, stepper, extra=None, rich=True):
        t0 = time.time(); r = full_eval(stepper, te, ts, fams, rich); r.update(extra or {}); res[name] = r
        print(f'{name:34s} test {r["test"]:.3f} shift {r["shift"]:.3f} div {r["diverged"]:.3f}/{r["diverged_shift"]:.3f} ' +
              ' '.join(f'{k[:4]} {v:.2f}' for k, v in r['family'].items()) + f'  ({time.time()-t0:.0f}s)', flush=True)
        json.dump(res, open(OUT/'rk_adaptive_main.json', 'w'))
    rec('RK4', fixed(RK4A, RK4B)); rec('3/8 rule', fixed(R38A, R38B))
    rec('map optimum (unrestricted chart)', chart(*init))
    m = Adaptive(box, init, mode='const'); info = train(m, tr, va)
    c = m.coeffs(None, te.data.y0[:1], te.data.h[:1], te.data.y0[:1])
    rec('constant in box (trained)', m, dict(train=info, c=[c[0].item(), c[1].item()]))
    rec('random in box (control)', Adaptive(box, init, mode='random'), rich=False)
    for feats in ('raw', 'scalefree'):
        for s in seeds:
            m = Adaptive(box, init, feats=feats, seed=s); info = train(m, tr, va)
            torch.save(m.state_dict(), OUT/f'rk_adaptive_{feats}_seed{s}.pt')
            rec(f'adaptive {feats} seed {s}', m, dict(train=info))
    A0, b0 = kutta(T([init[0]]), T([init[1]]))
    m, info = train_free(A0[0], b0[0], tr, va, const=True)
    rec('free constant (no order cond.)', m, dict(train=info))
    for s in seeds:
        m, info = train_free(A0[0], b0[0], tr, va, seed=s)
        rec(f'free adaptive (no order) seed {s}', m, dict(train=info))
    mp = json.load(open(OUT/'rk_adaptive_map.json'))['oracle']
    with torch.no_grad():
        e = torch.zeros(len(te.data.kind))
        for k in fams:
            mask = te.data.kind == k
            e[mask] = te.per_instance(chart(mp[FAMS[k]]['c2'], mp[FAMS[k]]['c3']))[mask]
        r = te.group_mse(e)/te.ref
        res['per-family oracle constant'] = dict(test=r.mean().item())
        print('per-family oracle constant test', r.mean().item())
    json.dump(res, open(OUT/'rk_adaptive_main.json', 'w'))
    return res


# ============================================================ stage: leave-one-family-out
def stage_lofo(box, init, seeds=(0, 1)):
    res = {}
    for k in range(8):
        keep = [j for j in range(8) if j != k]
        tr, va = Task(Suite(100, 256, keep)), Task(Suite(200, 128, keep))
        ho = Task(Suite(300, 128, [k])); hos = Task(Suite(400, 128, [k], scale=SHIFT))
        ini = box_optimum(box, tr)                      # fold-specific: no access to the held-out family
        r = dict(init=ini)
        def ev(name, m, slope=False):
            with torch.no_grad():
                e = ho.per_instance(m)
                r[name] = ho.balanced(m).item(); r[name+' div'] = (~torch.isfinite(e)).double().mean().item()
                r[name+' shift'] = hos.balanced(m).item(); r[name+' in'] = va.balanced(m).item()
                if slope: r[name+' slope'] = convergence(m, [k])[FAMS[k]]['slope']
        ev('3/8', fixed(R38A, R38B))
        ev('oracle constant in box (held-out fit)', chart(*box_optimum(box, ho)))
        m = Adaptive(box, ini, mode='const'); train(m, tr, va); ev('constant', m)
        for feats in ('raw', 'scalefree'):
            for s in seeds:
                m = Adaptive(box, ini, feats=feats, seed=s); train(m, tr, va); ev(f'adaptive {feats} s{s}', m, slope=True)
        A0, b0 = kutta(T([ini[0]]), T([ini[1]]))
        m, _ = train_free(A0[0], b0[0], tr, va, const=True); ev('free constant', m, slope=True)
        m, _ = train_free(A0[0], b0[0], tr, va); ev('free adaptive', m, slope=True)
        res[FAMS[k]] = r
        print(FAMS[k], {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()
                        if not a.endswith(('shift', ' in'))}, flush=True)
        json.dump(res, open(OUT/'rk_adaptive_lofo.json', 'w'))
    return res


# ============================================================ stage: ablations
def stage_ablate(box, init):
    res = {}
    _, va, te, ts = data_tasks()
    for n in (32, 64, 128, 256, 512, 1024):
        tr = Task(Suite(100, n))
        for s in (0, 1):
            m = Adaptive(box, init, feats='raw', seed=s); train(m, tr, va)
            with torch.no_grad(): res[f'n{n} s{s}'] = dict(test=te.balanced(m).item(), shift=ts.balanced(m).item())
            print(f'n{n} s{s}', res[f'n{n} s{s}'], flush=True)
    tr = Task(Suite(100, 256))
    for w in (8, 64, 128):
        m = Adaptive(box, init, feats='raw', width=w); train(m, tr, va)
        with torch.no_grad(): res[f'width{w}'] = dict(test=te.balanced(m).item(), shift=ts.balanced(m).item())
        print(f'width{w}', res[f'width{w}'], flush=True)
    for steps in (1, 16):          # training horizon (number of steps in the loss)
        trs, vas = Task(Suite(100, 256), steps=steps), Task(Suite(200, 128), steps=steps)
        m = Adaptive(box, init, feats='raw'); train(m, trs, vas)
        with torch.no_grad(): res[f'horizon{steps}'] = dict(test=te.balanced(m).item(), shift=ts.balanced(m).item())
        print(f'horizon{steps}', res[f'horizon{steps}'], flush=True)
    for name, bx in dict(main=CFG['box'], **BOX_VARIANTS).items():
        ini = box_optimum(bx, tr)
        m = Adaptive(bx, ini, mode='const'); train(m, tr, va)
        with torch.no_grad(): mc = te.balanced(m).item()
        m = Adaptive(bx, ini, feats='raw'); train(m, tr, va)
        with torch.no_grad(): res[f'box {name}'] = dict(box=bx, const=mc, test=te.balanced(m).item(), shift=ts.balanced(m).item())
        print(f'box {name}', res[f'box {name}'], flush=True)
    json.dump(res, open(OUT/'rk_adaptive_ablate.json', 'w'))
    return res


# ============================================================ stage: cost
def stage_cost(box, init):
    d = Suite(7, 4096)
    res = {}
    with torch.no_grad():
        for name, st in [('RK4', fixed(RK4A, RK4B)), ('adaptive', Adaptive(box, init))]:
            st(d.rhs, d.t0, d.y0, d.h); t0 = time.perf_counter()
            for _ in range(50): st(d.rhs, d.t0, d.y0, d.h)
            res[name] = (time.perf_counter()-t0)/50
    res['ratio'] = res['adaptive']/res['RK4']
    print(res); json.dump(res, open(OUT/'rk_adaptive_cost.json', 'w'))
    return res


BOX_VARIANTS = {}
CFG = {}

if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'map':
        stage_map()
    else:
        cfg = json.load(open(OUT/'rk_adaptive_config.json')); CFG.update(cfg)
        BOX_VARIANTS.update(cfg.get('box_variants', {}))
        box = cfg['box'] if stage == 'select' else cfg['chosen_box']
        init = cfg['init']
        if stage != 'select':      # initialise at the best constant inside the chosen box (training data only)
            init = box_optimum(box, Task(Suite(100, 256)))
        dict(select=stage_select, main=stage_main, lofo=stage_lofo, ablate=stage_ablate, cost=stage_cost)[stage](box, init)

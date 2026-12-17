"""Richer, family-agnostic features for the state-dependent order-4 tableau.

Earlier features (raw: y, log h, h k1; scalefree: h k1, |h k1|, log h) identify the training families but
do not transfer to unseen ones. Here the network sees "history" features: dimensionless, rotation- and
scale-invariant summaries of the local dynamics built from quantities the solver already computed, so they
cost no extra f-evaluations:
  - previous step's stage differences (k_i - k_1)/|k_1|, i = 2..4, split into components parallel and
    perpendicular to k_1 (estimates of h J f / |f| and higher elementary differentials along the path),
    plus that step's (c2, c3);
  - the change of k1 between steps, (k1_n - k1_{n-1})/|k1_n|, parallel / perpendicular;
  - log h and a has-history flag (the first step of a rollout has no history).
The choice still uses only information available before the step and stays in the pole-free box, so every
step is an exact order-4 method with bounded coefficients and global order 4 is kept.

Also: a greedy local oracle (no learning, uses the reference): at every step it picks the box tableau with
the smallest one-step error from the current state. It bounds what per-step selection can achieve.

Loss: mean log MSE over (family, h) groups (reference-free). Metric: geometric mean of MSE/MSE_RK4.
Usage: python rk_adaptive_features.py lofo <fold indices, e.g. 0,1,2,3> | indist | oracle
"""
import json, sys, time
import numpy as np
import torch
from rk_adaptive import *
from rk_adaptive_wideh import WTask, WIDE, SWEEP
from rk_adaptive_logloss import LogTask

BOX = json.load(open(OUT/'rk_adaptive_config.json'))['chosen_box']
EPS = 1e-12


def stages(rhs, t, y, h, A, b):
    c = A.sum(-1); ks = []
    for i in range(4):
        yi = y if i == 0 else y+h[:, None]*sum(A[:, i, j, None]*ks[j] for j in range(i))
        ks.append(rhs(t+c[:, i]*h, yi))
    return y+h[:, None]*sum(b[:, i, None]*ks[i] for i in range(4)), ks


def par_perp(v, e):
    """Components of v parallel and perpendicular (signed, 2-D) to unit vector e."""
    return (v*e).sum(-1), e[:, 0]*v[:, 1]-e[:, 1]*v[:, 0]


class HistAdaptive(torch.nn.Module):
    NF = 12

    def __init__(self, box, init, width=32, seed=0, feats='hist'):
        super().__init__()
        torch.manual_seed(seed)
        self.box, self.feats = box, feats
        nin = self.NF+(5 if feats == 'hist+raw' else 0)
        self.net = torch.nn.Sequential(torch.nn.Linear(nin, width), torch.nn.Tanh(), torch.nn.Linear(width, width),
                                       torch.nn.Tanh(), torch.nn.Linear(width, 2))
        torch.nn.init.zeros_(self.net[-1].weight)
        u = [min(max((init[i]-box[i][0])/(box[i][1]-box[i][0]), .02), .98) for i in range(2)]
        with torch.no_grad(): self.net[-1].bias.copy_(torch.logit(T(u)))
        self.reset()

    def reset(self):
        self.prev = None

    def features(self, y, h, k1):
        N = len(y); n1 = k1.norm(dim=-1, keepdim=True)+EPS; e = k1/n1
        f = torch.zeros(N, self.NF)
        f[:, 0] = torch.log(h)
        if self.prev is not None:
            ks, c, k1p = self.prev
            np1 = k1p.norm(dim=-1, keepdim=True)+EPS; ep = k1p/np1
            for i in range(1, 4):
                p, q = par_perp((ks[i]-ks[0])/np1, ep); f[:, 2*i-1], f[:, 2*i] = p, q
            f[:, 7], f[:, 8] = c[:, 0], c[:, 1]
            p, q = par_perp((k1-k1p)/n1, e); f[:, 9], f[:, 10] = p, q
            f[:, 11] = 1.0
            f[:, 1:7] = torch.asinh(f[:, 1:7]*10); f[:, 9:11] = torch.asinh(f[:, 9:11]*10)
        if self.feats == 'hist+raw':
            f = torch.cat([f, y, torch.log(h)[:, None], h[:, None]*k1], -1)
        return f

    def __call__(self, rhs, t, y, h):
        k1 = rhs(t, y)
        s = torch.sigmoid(self.net(self.features(y, h, k1)))
        lo = T([self.box[0][0], self.box[1][0]]); hi = T([self.box[0][1], self.box[1][1]])
        c = lo+(hi-lo)*s
        A, b = kutta(c[:, 0], c[:, 1])
        ynew, ks = stages(rhs, t, y, h, A, b)
        self.prev = (ks, c, k1)
        return ynew, c


class GreedyOracle:
    """Per step and instance: the box tableau (grid) with the smallest one-step error vs the reference."""
    def __init__(self, box, data, n=12):
        g2, g3 = np.linspace(*box[0], n), np.linspace(*box[1], n)
        self.grid = [(a, b) for a in g2 for b in g3]; self.data = data

    def reset(self): pass

    @torch.no_grad()
    def __call__(self, rhs, t, y, h):
        yr = self.data.reference(t, y, h, nsub=32)
        best_e = torch.full((len(y),), float('inf')); best_y = y.clone()
        for c2, c3 in self.grid:
            yn, _ = chart(c2, c3)(rhs, t, y, h)
            e = ((yn-yr)**2).sum(-1); e = torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))
            m = e < best_e; best_e = torch.where(m, e, best_e); best_y[m] = yn[m]
        return best_y, None


def with_reset(TaskCls):
    class R(TaskCls):
        def per_instance(self, stepper):
            if hasattr(stepper, 'reset'): stepper.reset()
            return super().per_instance(stepper)
    return R


RLog, RW = with_reset(LogTask), with_reset(WTask)


def metrics(task, stepper):
    with torch.no_grad():
        r = task.group_mse(task.per_instance(stepper))/task.ref
        fam = torch.tensor([g//len(task.hs) for g in task.groups])
        famgeo = {FAMS[k]: torch.exp(torch.log(r[fam == k]).mean()).item() for k in sorted(set(fam.tolist()))}
        return dict(geo=torch.exp(torch.log(r).mean()).item(), family=famgeo,
                    nonfinite=int((~torch.isfinite(r)).sum()))


@torch.no_grad()
def conv_slope(stepper, k, seed=900, n=16, ns=(40, 80, 160)):
    d = Suite(seed, n, [k], fixed_h=1.0); ref = d.reference(d.t0, d.y0, d.h, nsub=2048); errs = []
    for m in ns:
        dm = Suite(seed, n, [k], fixed_h=1/m); y = dm.y0
        if hasattr(stepper, 'reset'): stepper.reset()
        for i in range(m): y, _ = stepper(dm.rhs, dm.t0+i*dm.h, y, dm.h)
        errs.append(((y-ref)**2).mean().sqrt().item())
    return float(np.polyfit(np.log(1/np.array(ns)), np.log(errs), 1)[0])


def make_models(init, seeds):
    out = [('constant', lambda s: Adaptive(BOX, init, mode='const'), (0,))]
    out += [('scalefree', lambda s: Adaptive(BOX, init, feats='scalefree', seed=s), seeds),
            ('raw', lambda s: Adaptive(BOX, init, feats='raw', seed=s), seeds),
            ('hist', lambda s: HistAdaptive(BOX, init, seed=s), seeds),
            ('hist+raw', lambda s: HistAdaptive(BOX, init, seed=s, feats='hist+raw'), seeds)]
    return out


def lofo(folds, seeds=(0, 1)):
    res = {}
    for k in folds:
        t0 = time.time()
        keep = [j for j in range(8) if j != k]
        tr, va = RLog(Suite(100, 384, keep, hs=WIDE)), RLog(Suite(200, 192, keep, hs=WIDE))
        ho = RW(Suite(300, 128, [k], hs=WIDE)); iv = RW(Suite(300, 64, keep, hs=WIDE))
        init = box_optimum(BOX, tr); r = dict(init=init)
        r['greedy oracle'] = metrics(ho, GreedyOracle(BOX, ho.data))['geo']
        for name, mk, ss in make_models(init, seeds):
            for s in ss:
                m = mk(s); train(m, tr, va)
                key = name if name == 'constant' else f'{name} s{s}'
                r[key] = metrics(ho, m)['geo']; r[key+' in'] = metrics(iv, m)['geo']
                if s == ss[0]: r[key+' slope'] = conv_slope(m, k)
        res[FAMS[k]] = r
        print(FAMS[k], f'({time.time()-t0:.0f}s)', {a: round(b, 3) for a, b in r.items() if isinstance(b, float) and not a.endswith(' in')}, flush=True)
        json.dump(res, open(OUT/f'rk_adaptive_features_lofo_{"".join(map(str, folds))}.json', 'w'))


def indist(seeds=(0, 1, 2)):
    tr, va = RLog(Suite(100, 384, hs=WIDE)), RLog(Suite(200, 192, hs=WIDE)); te = RW(Suite(300, 128, hs=WIDE))
    init = box_optimum(BOX, tr); res = {}
    res['greedy oracle'] = metrics(te, GreedyOracle(BOX, te.data))
    print('greedy oracle', round(res['greedy oracle']['geo'], 3), {f[:4]: round(v, 2) for f, v in res['greedy oracle']['family'].items()}, flush=True)
    for name, mk, ss in make_models(init, seeds):
        for s in ss:
            m = mk(s); train(m, tr, va); key = name if name == 'constant' else f'{name} s{s}'
            res[key] = metrics(te, m)
            if s == ss[0]: res[key]['slopes'] = {FAMS[j]: conv_slope(m, j) for j in range(8)}
            print(key, round(res[key]['geo'], 3), {f[:4]: round(v, 2) for f, v in res[key]['family'].items()}, flush=True)
    json.dump(res, open(OUT/'rk_adaptive_features_indist.json', 'w'))


if __name__ == '__main__':
    if sys.argv[1] == 'lofo': lofo([int(x) for x in sys.argv[2].split(',')])
    else: indist()

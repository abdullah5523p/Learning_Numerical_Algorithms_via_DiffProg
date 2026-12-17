"""Train the state-dependent order-4 tableau to imitate the greedy local oracle.

The greedy oracle (rk_adaptive_features.GreedyOracle) picks, at every step, the box tableau with the smallest
one-step error from the current state; it reaches ~0.17x RK4 even on held-out families, while networks trained
on the 4-step trajectory loss do not beat a constant tableau there. Two imitation schemes:

  local  "learn the oracle's objective": the network rolls out on-policy; each step is scored by its own
         local error log ||Phi_h(y_n; c(theta)) - y_ref(y_n)||^2 against a substepped reference from the
         SAME state y_n. States are detached between steps (no backprop through the trajectory), so every
         step is an independent, dense training signal.
  bc     behaviour cloning: roll out the oracle on the training families, record the features it would see
         and its chosen (c2, c3); regress the network output (in box coordinates) onto them.

Evaluation identical to rk_adaptive_features.py (4-step trajectory MSE, geometric mean of ratios to RK4,
leave-one-family-out over wide h). Order 4 is unaffected: choices use start-of-step information only and stay
in the pole-free box.
Usage: python rk_adaptive_imitate.py lofo <folds> | indist
"""
import json, sys, time
import numpy as np
import torch
from rk_adaptive import *
from rk_adaptive_wideh import WTask, WIDE
from rk_adaptive_features import (BOX, HistAdaptive, GreedyOracle, RLog, RW, metrics, conv_slope, stages)

NSUB_TRAIN = 16


def detach_prev(m):
    if getattr(m, 'prev', None) is not None:
        ks, c, k1 = m.prev; m.prev = ([k.detach() for k in ks], c.detach(), k1.detach())


def local_loss(model, data, steps=4):
    """Mean over steps and instances of log local error, on-policy, states detached between steps."""
    if hasattr(model, 'reset'): model.reset()
    y, L = data.y0, 0
    for n in range(steps):
        t = data.t0+n*data.h
        with torch.no_grad(): yr = data.reference(t, y, data.h, nsub=NSUB_TRAIN)
        yn, _ = model(data.rhs, t, y, data.h)
        e = ((yn-yr)**2).sum(-1).clamp_min(1e-300)
        L = L+torch.log(e).mean()
        y = yn.detach(); detach_prev(model)
    return L/steps


def train_local(model, tr_data, va, iters=300, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr); best = (float('inf'), None)
    for it in range(iters+1):
        if it % 20 == 0:
            with torch.no_grad(): v = va.balanced(model).item()      # trajectory log loss on validation
            if np.isfinite(v) and v < best[0]: best = (v, {k: x.clone() for k, x in model.state_dict().items()})
        if it == iters: break
        L = local_loss(model, tr_data)
        if not torch.isfinite(L): break
        opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.); opt.step()
    model.load_state_dict(best[1]); return best[0]


@torch.no_grad()
def oracle_dataset(data, feat_model, steps=4, n=12):
    """Roll out the greedy oracle; return features seen at each step and the chosen box coordinates."""
    g2, g3 = np.linspace(*BOX[0], n), np.linspace(*BOX[1], n)
    grid = T([(a, b) for a in g2 for b in g3])
    lo = T([BOX[0][0], BOX[1][0]]); hi = T([BOX[0][1], BOX[1][1]])
    if hasattr(feat_model, "reset"): feat_model.reset()
    y = data.y0; X, U = [], []
    for s in range(steps):
        t = data.t0+s*data.h; k1 = data.rhs(t, y)
        X.append(feat_model.features(y, data.h, k1) if isinstance(feat_model, HistAdaptive)
                 else features(feat_model.feats, y, data.h, k1))
        yr = data.reference(t, y, data.h, nsub=32)
        best_e = torch.full((len(y),), float('inf')); best_c = torch.zeros(len(y), 2)
        for c in grid:
            yn, _ = chart(c[0].item(), c[1].item())(data.rhs, t, y, data.h)
            e = ((yn-yr)**2).sum(-1); e = torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))
            m = e < best_e; best_e = torch.where(m, e, best_e); best_c[m] = c
        A, b = kutta(best_c[:, 0], best_c[:, 1])
        y, ks = stages(data.rhs, t, y, data.h, A, b)
        if isinstance(feat_model, HistAdaptive): feat_model.prev = (ks, best_c, k1)
        U.append((best_c-lo)/(hi-lo))
    return torch.cat(X), torch.cat(U).clamp(.01, .99)


def train_bc(model, X, U, va, iters=600, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr); best = (float('inf'), None)
    for it in range(iters+1):
        if it % 30 == 0:
            with torch.no_grad(): v = va.balanced(model).item()
            if np.isfinite(v) and v < best[0]: best = (v, {k: x.clone() for k, x in model.state_dict().items()})
        if it == iters: break
        L = ((torch.sigmoid(model.net(X))-U)**2).mean()
        opt.zero_grad(); L.backward(); opt.step()
    model.load_state_dict(best[1]); return best[0]


FEATS = ('hist', 'hist+raw', 'scalefree')


def mk(feats, init, s):
    return HistAdaptive(BOX, init, seed=s, feats=feats) if feats.startswith('hist') else Adaptive(BOX, init, feats=feats, seed=s)


def run_split(keep, evals, seeds=(0, 1), n_train=384, feats=FEATS):
    tr_data = WTask(Suite(100, n_train, keep, hs=WIDE)).data
    tr, va = RLog(Suite(100, n_train, keep, hs=WIDE)), RLog(Suite(200, 192, keep, hs=WIDE))
    init = box_optimum(BOX, tr); r = dict(init=init); models = {}
    bc_data = {f: oracle_dataset(tr_data, mk(f, init, 0)) for f in feats}
    for f in feats:
        for s in seeds:
            m = mk(f, init, s); t0 = time.time(); train_local(m, tr_data, va); models[f'local {f} s{s}'] = m
            m = mk(f, init, s); train_bc(m, *bc_data[f], va); models[f'bc {f} s{s}'] = m
    for name, task in evals.items():
        for k, m in models.items():
            r[f'{k} | {name}'] = metrics(task, m)['geo']
    return r, models


def lofo(folds, n_train=384, feats=FEATS, tag=''):
    res = {}
    for k in folds:
        t0 = time.time(); keep = [j for j in range(8) if j != k]
        ho = RW(Suite(300, 128, [k], hs=WIDE)); iv = RW(Suite(300, 64, keep, hs=WIDE))
        r, models = run_split(keep, {'heldout': ho, 'in': iv}, n_train=n_train, feats=feats)
        for f in feats: r[f'local {f} s0 slope'] = conv_slope(models[f'local {f} s0'], k)
        res[FAMS[k]] = r
        print(FAMS[k], f'({time.time()-t0:.0f}s)', {a.replace(' | heldout', ''): round(b, 3) for a, b in r.items()
                                                    if isinstance(b, float) and not a.endswith('| in')}, flush=True)
        json.dump(res, open(OUT/f'rk_adaptive_imitate{tag}_lofo_{"".join(map(str, folds))}.json', 'w'))


def indist():
    te = RW(Suite(300, 128, hs=WIDE))
    r, models = run_split(list(range(8)), {'test': te})
    for k, m in models.items():
        fam = metrics(te, m)['family']
        print(f'{k:22s} {r[k+" | test"]:.3f}', {f[:4]: round(v, 2) for f, v in fam.items()}, flush=True)
    json.dump(r, open(OUT/'rk_adaptive_imitate_indist.json', 'w'))


if __name__ == '__main__':
    if sys.argv[1] == 'lofo': lofo([int(x) for x in sys.argv[2].split(',')])
    elif sys.argv[1] == 'lofo_big':   # 4x training data, history features only
        lofo([int(x) for x in sys.argv[2].split(',')], n_train=1536, feats=('hist', 'hist+raw'), tag='_big')
    else: indist()

"""State-dependent order-4 tableau trained across a wide range of step sizes.

rk_adaptive.py trains on h in {0.05, 0.1, 0.2}; there the adaptive tableau lost to RK4 at h = 0.02
(1.3-1.5x) and blew up more at h = 0.3. Here training uses h in WIDE = {0.01, ..., 0.3}; the balanced
loss averages MSE/MSE(RK4) over (family, h) groups, so every step size counts equally. Instances on
which RK4 itself is unstable (possible at h = 0.3) are dropped from training/validation.

Evaluation: an h sweep from 0.005 to 0.4 (robust: instances where any compared method blows up are
excluded and counted), the in-distribution test at the original h set, convergence slopes and
leave-one-family-out transfer. Compared against the narrow-h models saved by rk_adaptive.py.
"""
import json, sys, time
import torch
import rk_adaptive as R
from rk_adaptive import *

WIDE = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
SWEEP = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4)


class WTask(Task):
    """Task with an arbitrary h set; drops instances where RK4 is unstable."""
    def __init__(self, data, hs=WIDE, steps=4, drop_unstable=True):
        self.hs = hs
        if drop_unstable:
            with torch.no_grad():
                y = data.y0; ok = torch.ones(len(y), dtype=torch.bool); yr = data.y0
                for n in range(steps):
                    t = data.t0+n*data.h
                    y, _ = fixed(RK4A, RK4B)(data.rhs, t, y, data.h); yr = data.reference(t, yr, data.h)
                    ok &= torch.isfinite(y).all(-1) & ((y-yr).norm(dim=-1) < 1e-1)
            data = data.subset(ok)
        self.data, self.steps = data, steps
        self.target = rollout_targets(data, steps)
        hid = torch.tensor([min(range(len(hs)), key=lambda i: abs(hs[i]-x)) for x in data.h.tolist()])
        self.group = data.kind*len(hs)+hid
        self.groups = sorted(set(self.group.tolist()))
        with torch.no_grad():
            self.ref = self.group_mse(self.per_instance(fixed(RK4A, RK4B)))

    def family_ratios(self, stepper):
        r = self.group_mse(self.per_instance(stepper))/self.ref
        fam = torch.tensor([g//len(self.hs) for g in self.groups])
        return {FAMS[k]: r[fam == k].mean().item() for k in sorted(set(fam.tolist()))}


@torch.no_grad()
def h_sweep(methods, fams=range(8), seed=970, n=64):
    out = {}
    for h in SWEEP:
        d = Suite(seed, n, fams, fixed_h=h); tk = WTask(d, hs=(h,), drop_unstable=False)
        E = {k: tk.per_instance(st) for k, st in methods.items()}
        rk4 = E['RK4']; cap = 1e3*rk4[torch.isfinite(rk4)].max()
        good = {k: torch.isfinite(e) & (e < cap) for k, e in E.items()}
        ok = torch.stack(list(good.values())).all(0)
        sub = WTask(d.subset(ok), hs=(h,), drop_unstable=False)
        out[str(h)] = {k: dict(ratio=sub.balanced(st).item(), blown=int((~good[k]).sum()),
                               family=sub.family_ratios(st)) for k, st in methods.items()}
        out[str(h)]['kept'] = [int(ok.sum()), len(ok)]
    return out


def main(seeds=(0, 1, 2)):
    cfg = json.load(open(OUT/'rk_adaptive_config.json')); box = cfg['chosen_box']
    tr = WTask(Suite(100, 384, hs=WIDE)); va = WTask(Suite(200, 192, hs=WIDE))
    te_wide = WTask(Suite(300, 128, hs=WIDE))
    te_narrow = Task(Suite(300, 128))          # the original test set (h in {0.05, 0.1, 0.2})
    print('train kept', len(tr.data.kind), 'valid kept', len(va.data.kind), flush=True)
    init = box_optimum(box, tr)
    init_narrow = json.load(open(OUT/'rk_adaptive_main.json'))['init']
    methods, info = {'RK4': fixed(RK4A, RK4B)}, {}
    # narrow-h models from rk_adaptive.py (same box, same architecture)
    m = Adaptive(box, init_narrow, mode='const'); train(m, Task(Suite(100, 256)), Task(Suite(200, 128)))
    methods['constant (narrow h)'] = m
    for s in seeds:
        m = Adaptive(box, init_narrow, feats='raw', seed=s)
        m.load_state_dict(torch.load(OUT/f'rk_adaptive_raw_seed{s}.pt')); methods[f'adaptive raw (narrow h) s{s}'] = m
    # wide-h models
    m = Adaptive(box, init, mode='const'); info['constant (wide h)'] = train(m, tr, va); methods['constant (wide h)'] = m
    for feats in ('raw', 'scalefree'):
        for s in seeds:
            t0 = time.time()
            m = Adaptive(box, init, feats=feats, seed=s); info[f'adaptive {feats} (wide h) s{s}'] = train(m, tr, va)
            torch.save(m.state_dict(), OUT/f'rk_adaptive_wideh_{feats}_seed{s}.pt')
            methods[f'adaptive {feats} (wide h) s{s}'] = m
            print(f'trained {feats} s{s} valid {info[f"adaptive {feats} (wide h) s{s}"]["best_valid"]:.3f} ({time.time()-t0:.0f}s)', flush=True)
    A0, b0 = kutta(T([init[0]]), T([init[1]]))
    m, info['free adaptive (wide h)'] = train_free(A0[0], b0[0], tr, va, seed=0); methods['free adaptive (wide h)'] = m
    res = dict(box=box, init=init, train_info=info, methods={})
    with torch.no_grad():
        for k, st in methods.items():
            res['methods'][k] = dict(test_wide=te_wide.balanced(st).item(), test_narrow=te_narrow.balanced(st).item(),
                                     family_wide=te_wide.family_ratios(st))
            print(f'{k:32s} test(wide h) {res["methods"][k]["test_wide"]:.3f}  test(narrow h) {res["methods"][k]["test_narrow"]:.3f}', flush=True)
    res['sweep'] = h_sweep(methods)
    print('h sweep (robust balanced ratio vs RK4; blown instances in brackets)')
    print(' '*32+''.join(f'{h:>11}' for h in SWEEP))
    for k in methods:
        print(f'{k:32s}'+''.join(f'{res["sweep"][str(h)][k]["ratio"]:7.3f}[{res["sweep"][str(h)][k]["blown"]:1d}] ' for h in SWEEP))
    for k in ('constant (wide h)', 'adaptive raw (wide h) s0', 'adaptive scalefree (wide h) s0', 'free adaptive (wide h)'):
        c = convergence(methods[k], list(range(8)))
        res['methods'][k]['conv'] = c
        print('slopes', k, {f[:4]: round(v['slope'], 2) for f, v in c.items()})
    json.dump(res, open(OUT/'rk_adaptive_wideh.json', 'w'))


def lofo(seeds=(0, 1)):
    cfg = json.load(open(OUT/'rk_adaptive_config.json')); box = cfg['chosen_box']
    old = json.load(open(OUT/'rk_adaptive_lofo.json')); res = {}
    for k in range(8):
        keep = [j for j in range(8) if j != k]
        tr, va = WTask(Suite(100, 384, keep, hs=WIDE)), WTask(Suite(200, 192, keep, hs=WIDE))
        ho = WTask(Suite(300, 128, [k], hs=WIDE)); ho_n = Task(Suite(300, 128, [k]))
        ini = box_optimum(box, tr); r = {}
        m = Adaptive(box, ini, mode='const'); train(m, tr, va)
        with torch.no_grad(): r['constant'] = (ho.balanced(m).item(), ho_n.balanced(m).item())
        for feats in ('raw', 'scalefree'):
            for s in seeds:
                m = Adaptive(box, ini, feats=feats, seed=s); train(m, tr, va)
                with torch.no_grad(): r[f'adaptive {feats} s{s}'] = (ho.balanced(m).item(), ho_n.balanced(m).item())
        r['narrow-h run (held-out, narrow h)'] = {a: old[FAMS[k]][a] for a in ('constant', 'adaptive raw s0', 'adaptive raw s1',
                                                                             'adaptive scalefree s0', 'adaptive scalefree s1')}
        res[FAMS[k]] = r
        print(FAMS[k], {a: (tuple(round(x, 3) for x in b) if isinstance(b, tuple) else b) for a, b in r.items()
                        if not a.startswith('narrow')}, flush=True)
        json.dump(res, open(OUT/'rk_adaptive_wideh_lofo.json', 'w'))


if __name__ == '__main__':
    dict(main=main, lofo=lofo)[sys.argv[1]]()

"""Reference-free loss: mean over (family, h) groups of log MSE.

The ratio loss of rk_adaptive_wideh.py weights each group by 1/MSE_RK4(group) ~ 1/(C_k h^10); the C_k are
RK4's family-specific error constants, i.e. an arbitrary choice of family weights. With log MSE every
per-group scale is an additive constant, so the minimiser does not depend on any reference method.

Same data, box, architecture and optimiser as the wide-h run. Evaluation reports, for both the new
log-loss models and the saved ratio-loss models:
  arith  = mean over groups of MSE/MSE_RK4        (the old metric)
  geo    = exp(mean over groups of log(MSE/MSE_RK4))  (reference-independent ranking)
  per-family geometric ratios, wins (#families with geo ratio < 1), and an h sweep.
"""
import json
import numpy as np
import torch
from rk_adaptive import *
from rk_adaptive_wideh import WTask, WIDE, SWEEP


class LogTask(WTask):
    def balanced(self, stepper):          # used by train(): loss and validation score
        return torch.log(self.group_mse(self.per_instance(stepper))).mean()


def metrics(task, stepper, hs):
    with torch.no_grad():
        r = task.group_mse(task.per_instance(stepper))/task.ref
        fam = torch.tensor([g//len(hs) for g in task.groups])
        famgeo = {FAMS[k]: torch.exp(torch.log(r[fam == k]).mean()).item() for k in sorted(set(fam.tolist()))}
        return dict(arith=r.mean().item(), geo=torch.exp(torch.log(r).mean()).item(), family=famgeo,
                    wins=sum(v < 1 for v in famgeo.values()), losses=sum(v > 1.05 for v in famgeo.values()))


def sweep(methods, seed=970, n=64):
    out = {}
    with torch.no_grad():
        for h in SWEEP:
            d = Suite(seed, n, range(8), fixed_h=h); tk = WTask(d, hs=(h,), drop_unstable=False)
            E = {k: tk.per_instance(st) for k, st in methods.items()}
            cap = 1e3*E['RK4'][torch.isfinite(E['RK4'])].max()
            good = {k: torch.isfinite(e) & (e < cap) for k, e in E.items()}
            ok = torch.stack(list(good.values())).all(0)
            sub = WTask(d.subset(ok), hs=(h,), drop_unstable=False)
            out[str(h)] = {k: dict(blown=int((~good[k]).sum()), **metrics(sub, st, (h,))) for k, st in methods.items()}
    return out


def main(seeds=(0, 1, 2)):
    box = json.load(open(OUT/'rk_adaptive_config.json'))['chosen_box']
    tr = LogTask(Suite(100, 384, hs=WIDE)); va = LogTask(Suite(200, 192, hs=WIDE))
    te = WTask(Suite(300, 128, hs=WIDE))
    old = json.load(open(OUT/'rk_adaptive_wideh.json'))
    init_ratio = old['init']
    init = box_optimum(box, tr)            # best constant in the box under the log loss
    print('init (log loss)', init, ' init (ratio loss)', init_ratio, flush=True)
    methods = {'RK4': fixed(RK4A, RK4B)}
    m = Adaptive(box, init_ratio, mode='const'); train(m, WTask(Suite(100, 384, hs=WIDE)), WTask(Suite(200, 192, hs=WIDE)))
    methods['ratio loss: constant'] = m
    for s in seeds:
        m = Adaptive(box, init_ratio, feats='raw', seed=s); m.load_state_dict(torch.load(OUT/f'rk_adaptive_wideh_raw_seed{s}.pt'))
        methods[f'ratio loss: adaptive raw s{s}'] = m
    m = Adaptive(box, init, mode='const'); train(m, tr, va); methods['log loss: constant'] = m
    for feats in ('raw', 'scalefree'):
        for s in seeds:
            m = Adaptive(box, init, feats=feats, seed=s); train(m, tr, va)
            torch.save(m.state_dict(), OUT/f'rk_adaptive_logloss_{feats}_seed{s}.pt')
            methods[f'log loss: adaptive {feats} s{s}'] = m
    res = dict(box=box, init=init, test={}, sweep=None)
    print(f'{"":34s} {"arith":>6s} {"geo":>6s} wins/losses  per-family geometric ratio')
    for k, st in methods.items():
        r = metrics(te, st, WIDE); res['test'][k] = r
        print(f'{k:34s} {r["arith"]:6.3f} {r["geo"]:6.3f}  {r["wins"]}/{r["losses"]}    ' +
              ' '.join(f'{f[:4]} {v:.2f}' for f, v in r['family'].items()), flush=True)
    res['sweep'] = sweep(methods)
    print('h sweep: geometric ratio [blown]')
    print(' '*34+''.join(f'{h:>11}' for h in SWEEP))
    for k in methods:
        print(f'{k:34s}'+''.join(f'{res["sweep"][str(h)][k]["geo"]:7.3f}[{res["sweep"][str(h)][k]["blown"]:1d}] ' for h in SWEEP))
    for k in ('log loss: constant', 'log loss: adaptive raw s0'):
        res['test'][k]['conv'] = c = convergence(methods[k], list(range(8)))
        print('slopes', k, {f[:4]: round(v['slope'], 2) for f, v in c.items()})
    json.dump(res, open(OUT/'rk_adaptive_logloss.json', 'w'))


if __name__ == '__main__':
    main()

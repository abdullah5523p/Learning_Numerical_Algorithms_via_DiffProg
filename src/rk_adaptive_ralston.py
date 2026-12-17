"""Baseline: Ralston's (1962) minimum-error-bound 4-stage order-4 tableau, c2 = 0.4, c3 = (14 - 3 sqrt 5)/16.

Compared on the wide-h test set (geometric mean of MSE/MSE_RK4 over (family, h) groups) with RK4, the 3/8 rule,
the best constant in the box and over the whole chart (both trained on the same data, log loss), the
log-loss adaptive models, and the leading-error selector; and per held-out family against the
leave-one-family-out results. Ralston involves no training, so its score on a family is its held-out score.
"""
import json, glob, math
import numpy as np
import torch
from rk_adaptive import *
from rk_adaptive_wideh import WTask, WIDE, SWEEP
from rk_adaptive_features import BOX, RLog, RW, metrics
from rk_adaptive_derivs import PrincipalSelector, err_coeffs

C2R, C3R = 0.4, (14-3*math.sqrt(5))/16
A, b = kutta(T([C2R]), T([C3R]))
print('Ralston b', b[0].numpy().round(8), ' a32', A[0, 2, 1].item())
E = lambda c2, c3: err_coeffs(T([c2]), T([c3]))[0]
for name, (c2, c3) in {'RK4-generic-limit?': (0.5, 0.5)}.items(): pass
tr = RLog(Suite(100, 384, hs=WIDE)); te = RW(Suite(300, 128, hs=WIDE))
grid = -1.0+(np.arange(100)+.5)*2.5/100
best = (np.inf, None)
with torch.no_grad():
    for c2 in grid:
        for c3 in grid:
            try: v = tr.balanced(chart(c2, c3)).item()
            except RuntimeError: continue
            if np.isfinite(v) and v < best[0]: best = (v, (c2, c3))
init = box_optimum(BOX, tr)
m_box = Adaptive(BOX, init, mode='const'); train(m_box, tr, RLog(Suite(200, 192, hs=WIDE)))
methods = {'RK4': fixed(RK4A, RK4B), '3/8 rule': fixed(R38A, R38B), 'Ralston min-error-bound': chart(C2R, C3R),
           'best constant, whole chart (log loss)': chart(*best[1]), 'best constant, box (log loss)': m_box,
           'leading-error selector': PrincipalSelector(BOX)}
for s in (0, 1, 2):
    m = Adaptive(BOX, init, feats='raw', seed=s); m.load_state_dict(torch.load(OUT/f'rk_adaptive_logloss_raw_seed{s}.pt'))
    methods[f'adaptive raw (log loss) s{s}'] = m
print('whole-chart best constant', best[1])
res = {}
for k, st in methods.items():
    r = metrics(te, st); res[k] = r
    print(f'{k:40s} geo {r["geo"]:.3f}  ' + ' '.join(f'{f[:4]} {v:.2f}' for f, v in r['family'].items()), flush=True)
# principal error coefficient norms (problem-independent)
for name, (c2, c3) in {'Ralston': (C2R, C3R), 'whole-chart best': best[1], 'box best': tuple(init)}.items():
    print(f'{name:18s} ||e_tau||_2 = {E(c2, c3).norm():.4e}')
lofo = {}
for f in glob.glob(str(OUT/'rk_adaptive_features_lofo_*.json')): lofo.update(json.load(open(f)))
print('\nheld-out family: Ralston vs fold-trained constant vs best learned (hist) vs selector')
for fam in FAMS:
    print(f'  {fam:12s} Ralston {res["Ralston min-error-bound"]["family"][fam]:.3f}  constant {lofo[fam]["constant"]:.3f}  '
          f'hist {math.exp((math.log(lofo[fam]["hist s0"])+math.log(lofo[fam]["hist s1"]))/2):.3f}')
g = lambda xs: math.exp(np.mean(np.log(xs)))
print('geo over held-out families: Ralston', round(g([res["Ralston min-error-bound"]["family"][f] for f in FAMS]), 3),
      ' fold constant', round(g([lofo[f]['constant'] for f in FAMS]), 3))
json.dump(dict(methods=res, whole_chart_best=best[1]), open(OUT/'rk_adaptive_ralston.json', 'w'))

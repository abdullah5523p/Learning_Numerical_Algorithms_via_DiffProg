"""Does the best order-4 tableau depend on the step size?

(1) For each h in SWEEP and each family, the best constant (c2, c3) on a grid over the whole chart
    and over the training box, plus the balanced optimum over families. Theory: local error =
    E5(c) h^5 + E6(c) h^6 + ..., so c*(h) -> argmin |E5| as h -> 0 with an O(h) drift.
(2) An h-only tableau, (c2, c3) = box(MLP(log h)), trained across WIDE h, versus the state-dependent
    tableau (raw features) and the constant tableau, on the same wide-h data.
"""
import json, numpy as np, torch
from rk_adaptive import *
from rk_adaptive_wideh import WTask, WIDE, SWEEP, h_sweep

cfg = json.load(open(OUT/'rk_adaptive_config.json')); box = cfg['chosen_box']


def grid_opt(task, c2s, c3s):
    best, Z = (np.inf, None), np.full((len(c2s), len(c3s)), np.nan)
    fam = torch.tensor([g//len(task.hs) for g in task.groups])
    Zf = np.full((8, len(c2s), len(c3s)), np.nan)
    with torch.no_grad():
        for i, c2 in enumerate(c2s):
            for j, c3 in enumerate(c3s):
                try:
                    r = task.group_mse(task.per_instance(chart(c2, c3)))/task.ref
                except RuntimeError:
                    continue
                if not torch.isfinite(r).all(): continue
                Z[i, j] = r.mean().item()
                for k in range(8): Zf[k, i, j] = r[fam == k].mean().item()
    def am(M):
        i, j = np.unravel_index(np.nanargmin(M), M.shape); return [float(c2s[i]), float(c3s[j]), float(M[i, j])]
    return am(Z), [am(Zf[k]) for k in range(8)]


res = dict(per_h={})
gc = -1.0+(np.arange(100)+.5)*2.5/100                      # whole chart
gb2, gb3 = np.linspace(*box[0], 30), np.linspace(*box[1], 30)
for h in SWEEP:
    tk = WTask(Suite(100, 64, fixed_h=h), hs=(h,))
    allc, famc = grid_opt(tk, gc, gc); allb, famb = grid_opt(tk, gb2, gb3)
    res['per_h'][str(h)] = dict(chart=allc, chart_family=famc, box=allb, box_family=famb)
    print(f'h {h:5}: balanced opt chart (c2 {allc[0]:.3f}, c3 {allc[1]:.3f}) ratio {allc[2]:.3f} | box ({allb[0]:.3f}, {allb[1]:.3f}) {allb[2]:.3f}')
    print('        per-family chart opt: ' + '  '.join(f'{FAMS[k][:4]} ({famc[k][0]:.2f},{famc[k][1]:.2f}) {famc[k][2]:.2f}' for k in range(8)), flush=True)
json.dump(res, open(OUT/'rk_adaptive_hdep.json', 'w'))

tr = WTask(Suite(100, 384, hs=WIDE)); va = WTask(Suite(200, 192, hs=WIDE)); te = WTask(Suite(300, 128, hs=WIDE))
from rk_adaptive_wideh import box_optimum
init = box_optimum(box, tr)
methods = {'RK4': fixed(RK4A, RK4B)}
m = Adaptive(box, init, mode='const'); train(m, tr, va); methods['constant (wide h)'] = m
for s in (0, 1, 2):
    m = Adaptive(box, init, feats='logh', seed=s); train(m, tr, va); methods[f'h-only (wide h) s{s}'] = m
    m = Adaptive(box, init, feats='raw', seed=s); m.load_state_dict(torch.load(OUT/f'rk_adaptive_wideh_raw_seed{s}.pt'))
    methods[f'state raw (wide h) s{s}'] = m
res['models'] = {}
with torch.no_grad():
    for k, st in methods.items():
        res['models'][k] = dict(test=te.balanced(st).item(), family=te.family_ratios(st))
        print(f'{k:26s} test(wide h) {res["models"][k]["test"]:.3f}  ' +
              ' '.join(f'{f[:4]} {v:.2f}' for f, v in res['models'][k]['family'].items()), flush=True)
    # what the h-only model chose
    hh = T(np.array(SWEEP)); c2, c3 = methods['h-only (wide h) s0'].coeffs(None, torch.zeros(len(hh), 2), hh, torch.zeros(len(hh), 2))
    res['h_only_choice'] = dict(h=list(SWEEP), c2=c2.tolist(), c3=c3.tolist())
    print('h-only choice', [(h, round(a, 3), round(b, 3)) for h, a, b in zip(SWEEP, c2.tolist(), c3.tolist())])
res['sweep'] = h_sweep(methods)
print(' '*26+''.join(f'{h:>11}' for h in SWEEP))
for k in methods:
    print(f'{k:26s}'+''.join(f'{res["sweep"][str(h)][k]["ratio"]:7.3f}[{res["sweep"][str(h)][k]["blown"]:1d}] ' for h in SWEEP))
json.dump(res, open(OUT/'rk_adaptive_hdep.json', 'w'))

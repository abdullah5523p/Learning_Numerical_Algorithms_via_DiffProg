"""Classify every singular line of Kutta's (c2, c3) chart as a wall or removable, and take directional
limits at the special points.

Approach each line from both sides at distance delta = 1e-1 ... 1e-5 (several base points along the line) and
track: largest tableau coefficient, largest stage displacement max_i |Y_i - y| / h on the training problems, and
per-family trajectory error relative to RK4 (rk_order4.Objective, the notebook-04 problems).
  removable: the loss converges as delta -> 0 (two stages merge; diverging coefficients multiply a difference)
  wall:      the loss diverges (a stage is evaluated ever farther from y)
Points (1/2, 1/2), (1, 1/2), (1/2, 0): limits along rays at angle phi; a phi-dependent limit tableau that
satisfies the order-4 conditions is a one-parameter family obtained as directional limits.
Usage: python rk_walls.py
"""
import json, math
import numpy as np
import torch
import rk
from rk_order4 import kutta, Objective

torch.set_default_dtype(torch.float64)
DELTAS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]

# line -> (point on line as function of s, unit normal); s ranges over base points
LINES = {
    'c2 = c3':   (lambda s: (s, s), (1/math.sqrt(2), -1/math.sqrt(2)), [0.2, 0.3, 0.7]),
    'c3 = 0':    (lambda s: (s, 0.), (0., 1.), [0.2, 0.3, 0.7]),
    'c2 = 0':    (lambda s: (0., s), (1., 0.), [0.3, 0.6, 0.8]),
    'c2 = 1/2':  (lambda s: (.5, s), (1., 0.), [0.2, 0.7, 0.9]),
    'c2 = 1':    (lambda s: (1., s), (1., 0.), [0.2, 0.3, 0.7, 0.9]),
    'c3 = 1':    (lambda s: (s, 1.), (0., 1.), [0.2, 0.3, 0.7, 0.9]),
    'D = 0':     (None, None, [0.1, 0.25, 0.9]),      # c3 = (4 c2 - 3)/(6 c2 - 4)
}


def point(line, s, delta, side):
    if line == 'D = 0':
        c2 = s; c3 = (4*c2-3)/(6*c2-4)
        g = np.array([6*c3-4, 6*c2-4]); n = g/np.linalg.norm(g)   # gradient of D
        return c2+side*delta*n[0], c3+side*delta*n[1]
    p, n, _ = LINES[line]; c2, c3 = p(s)
    return c2+side*delta*n[0], c3+side*delta*n[1]


def stage_displacement(A, data):
    """max_i |Y_i - y| / h over samples (stage points relative to the step)."""
    c = A.sum(-1); ks = []; out = 0.
    for i in range(4):
        d = sum(A[i, j]*ks[j] for j in range(i)) if i else torch.zeros_like(data.y0)
        out = max(out, d.norm(dim=-1).max().item())
        ks.append(data.rhs(data.t0+c[i]*data.h, data.y0+data.h[:, None]*d))
    return out


def probe(obj, data):
    res = {}
    for line, (_, _, bases) in LINES.items():
        rows = []
        for s in bases:
            for side in (+1, -1):
                for d in DELTAS:
                    c2, c3 = point(line, s, d, side)
                    A, b = kutta(torch.tensor([c2]), torch.tensor([c3])); A, b = A[0], b[0]
                    with torch.no_grad(): o = obj(A, b)
                    rows.append(dict(s=s, side=side, delta=d, c2=c2, c3=c3,
                                     coef=max(A.abs().max().item(), b.abs().max().item()),
                                     disp=stage_displacement(A, data), fam=o['family'].tolist()))
        # verdict per (s, side): log ratio change over the last decade, and growth exponent of worst family
        verdicts = []
        for s in bases:
            for side in (+1, -1):
                r = [x for x in rows if x['s'] == s and x['side'] == side]
                f4, f5 = np.array(r[-2]['fam']), np.array(r[-1]['fam'])
                growth = np.log10(f5.max()/f4.max())          # ~2 for a 1/delta^2 wall, ~0 if removable
                verdicts.append(dict(s=s, side=side, growth=growth, worst=f5.max(), coef=r[-1]['coef'],
                                     disp=r[-1]['disp'], disp4=r[-2]['disp']))
        res[line] = dict(rows=rows, verdicts=verdicts)
        print(f'\n{line}')
        for v in verdicts:
            print(f"  s={v['s']:.2f} side={v['side']:+d}  coef@1e-5={v['coef']:.1e}  disp 1e-4->1e-5: "
                  f"{v['disp4']:.3g}->{v['disp']:.3g}  worst-family ratio {v['worst']:.3g}  "
                  f"log10 growth/decade {v['growth']:+.2f}", flush=True)
    return res


def directional(obj, delta=1e-6, n=12):
    out = {}
    for name, (p2, p3) in {'(1/2,1/2)': (.5, .5), '(1,1/2)': (1., .5), '(1/2,0)': (.5, 0.)}.items():
        rows = []
        for phi in np.linspace(0, 2*math.pi, n, endpoint=False)+0.1:
            c2, c3 = p2+delta*math.cos(phi), p3+delta*math.sin(phi)
            A, b = kutta(torch.tensor([c2]), torch.tensor([c3])); A, b = A[0], b[0]
            res = rk.order_residuals(A, b).abs().max().item()
            with torch.no_grad(): o = obj(A, b)
            rows.append(dict(phi=phi, A=A.tolist(), b=b.tolist(), coef=A.abs().max().item(),
                             order4_residual=res, worst=o['family'].max().item(), fam=o['family'].tolist()))
        # does the limit depend on direction? spread of b across directions
        B = np.array([r['b'] for r in rows]); Am = np.array([r['A'] for r in rows])
        out[name] = dict(rows=rows, b_spread=float(np.ptp(B, 0).max()), A_spread=float(np.ptp(Am, 0).max()))
        print(f'\n{name}: b spread across directions {np.ptp(B, 0).max():.3g}, '
              f'max |A| {max(r["coef"] for r in rows):.3g}, max order-4 residual {max(r["order4_residual"] for r in rows):.1e}, '
              f'worst-family ratio range {min(r["worst"] for r in rows):.3g}..{max(r["worst"] for r in rows):.3g}')
        for r in rows[::3]:
            print('   phi=%.2f b=%s a32=%.4f a42=%.4f a43=%.4f' % (r['phi'], np.round(r['b'], 4), r['A'][2][1], r['A'][3][1], r['A'][3][2]))
    return out


if __name__ == '__main__':
    data = rk.Problems(100); obj = Objective(data)
    res = dict(lines=probe(obj, data), points=directional(obj))
    json.dump(res, open('results/rk_walls.json', 'w'))

"""Demo 1 (Discover): training race, per-order projected loss vs conventional loss, 4-stage RK from a random start.
Logs the max order-condition residual per order (1..4) at every trust-region iteration, then animates both runs.
Same data, solver and initialization as rk_identifiability.py design4 (seed below).

Usage: python demo_discover.py   -> demo/discover.gif, demo/discover.png, demo/discover_log.json
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.func import jacfwd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import rk, bseries as B
from rk_natural_recovery import pack, unpack
from rk_identifiability import projected_residual, conventional_residual

torch.set_default_dtype(torch.float64)
OUT = Path('demo'); OUT.mkdir(exist_ok=True)
COL = ['#257de0', '#f47230', '#00b894', '#f2a600']     # validated categorical slots 1-4 (direct-labelled)
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
SEED, NFEV = 0, 800


def per_order(z):
    r = B.residuals(*unpack(z, 4), B.up_to(4)).detach().numpy(); ts = B.up_to(4)
    return [float(abs(r[[B.order(t) == q for t in ts]]).max()) for q in range(1, 5)]


def run(res, z0):
    jac = jacfwd(res); cache = {}; log = []
    def ev(x):
        if cache.get('x') is None or not np.array_equal(x, cache['x']):
            z = rk.tensor(x); cache.update(x=x.copy(), r=res(z).detach().numpy(), j=jac(z).detach().numpy())
            log.append(per_order(z))
        return cache
    least_squares(lambda x: ev(x)['r'], z0, jac=lambda x: ev(x)['j'], x_scale='jac', max_nfev=NFEV,
                  ftol=1e-15, xtol=1e-15, gtol=1e-15)
    return np.array(log)


def main():
    data = rk.Problems(100, n=8)
    hs = [-.2, -.15, -.1, -.05, .05, .1, .15, .2]
    targets = [data.exact(h)-data.y0 for h in hs]
    z0 = pack(*rk.Tableau(4, 'free', SEED)()).detach().numpy()
    logs = {'Conventional loss': run(conventional_residual(data, hs, targets, 4), z0),
            'Per-order projected loss': run(projected_residual(data, hs, targets, 4, 4), z0)}
    json.dump({k: v.tolist() for k, v in logs.items()}, open(OUT/'discover_log.json', 'w'))
    for k, v in logs.items(): print(k, 'evaluations', len(v), 'final per-order residuals', np.array2string(v[-1], precision=1))

    n = max(len(v) for v in logs.values())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    fig.patch.set_facecolor('white')
    lines = {}
    for ax, (name, v) in zip(axes, logs.items()):
        ax.set_yscale('log'); ax.set_xlim(0, n*1.12); ax.set_ylim(1e-12, 10)
        ax.set_title(name, color=INK, fontsize=13, loc='left')
        ax.set_xlabel('solver iteration', color=MUTED)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.axhline(1e-6, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(n*1.11, 1.6e-6, 'recovery threshold', color=MUTED, fontsize=9, ha='right')
        lines[name] = [(ax.plot([], [], color=COL[q], lw=2)[0], ax.text(0, 0, '', color=INK, fontsize=9, va='center'))
                       for q in range(4)]
    axes[0].set_ylabel('largest order-condition residual', color=MUTED)
    fig.suptitle('Discovering RK4-type methods from data: same data, same solver, same start', color=INK, fontsize=14,
                 x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def frame(i):
        for name, v in logs.items():
            k = min(i+1, len(v))
            ends = []
            for q, (ln, lab) in enumerate(lines[name]):
                y = np.maximum(v[:k, q], 1e-12)
                ln.set_data(np.arange(k), y); ends.append(max(y[-1], 3e-12))
            # spread labels at least a factor 3 apart (log space), bottom-up
            order_ = np.argsort(ends); pos = {}; prev = None
            for q in order_:
                ly = ends[q] if prev is None else max(ends[q], prev*3); pos[q] = ly; prev = ly
            for q, (ln, lab) in enumerate(lines[name]):
                lab.set_position((k+8, pos[q])); lab.set_text(f'order {q+1}')
        return []

    frames = list(range(0, n, max(1, n//120)))+[n-1]*15
    FuncAnimation(fig, frame, frames=frames, interval=60).save(OUT/'discover.gif', writer=PillowWriter(fps=15), dpi=90)
    frame(n-1); fig.savefig(OUT/'discover.png', dpi=150)


if __name__ == '__main__':
    main()

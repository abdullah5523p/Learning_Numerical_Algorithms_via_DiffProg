"""Two summary figures for the presentation (data from results/*.json, numbers as in the paper / reports).

  demo/heldout.png      held-out-family error vs RK4 (32-step rollouts, leave-one-family-out)
  demo/positioning.png  f-evaluations to reach final-time error 1e-6, geometric mean over the 5 harder families
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rk_vs_dopri import evals_at

OUT = Path('demo'); R = Path('results')
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
BLUE, GRAY = '#257de0', '#b5b5b5'


def style(ax):
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID); ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)


def bars(ax, labels, vals, hi, fmt):
    y = np.arange(len(labels))[::-1]
    for yi, v, lab, h in zip(y, vals, labels, hi):
        ax.barh(yi, v, height=0.62, color=BLUE if h else GRAY, edgecolor='white', linewidth=2)
        ax.text(v, yi, ' '+fmt(v), va='center', ha='left', color=INK, fontsize=10, fontweight='bold' if h else 'normal')
    ax.set_yticks(y); ax.set_yticklabels(labels, color=INK, fontsize=10.5)


def heldout():
    rows = [('exact selector (true derivatives, reference)', 0.201, False),
            ('free selector, learned prior', 0.462, True),
            ('free selector, no learning', 0.546, False),
            ('constant tableau (fit on all 8 families)', 0.602, False),
            ('Ralston (1962)', 0.634, False),
            ('network, history features', 0.745, False),
            ('network, scale-free features', 0.852, False)]
    fig, ax = plt.subplots(figsize=(9, 4.2)); style(ax)
    bars(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], lambda v: f'{v:.2f}')
    ax.axvline(1, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(1.0, 6.55, 'RK4 = 1', color=MUTED, fontsize=9, ha='center')
    ax.set_xlim(0, 1.08); ax.set_xlabel('error (MSE) relative to RK4 on held-out families — lower is better', color=MUTED)
    ax.set_title('Transfer to unseen ODE families', loc='left', color=INK, fontsize=13)
    fig.tight_layout(); fig.savefig(OUT/'heldout.png', dpi=170)


def positioning():
    hard = ['vanderpol', 'lotka', 'pendulum', 'duffing', 'brusselator']
    a = json.load(open(R/'rk_vs_dopri.json')); b = json.load(open(R/'rk_adaptive_h.json'))
    def g(d, m): return float(np.exp(np.mean([np.log(evals_at(d[f][m], 1e-6)) for f in hard])))
    rows = [('RK4, fixed step', g(a, 'RK4'), False),
            ('Ralston, fixed step', g(a, 'Ralston'), False),
            ('free selector, fixed step', g(a, 'free selector (learned prior, held out)'), True),
            ('RK4 + step doubling (adaptive)', g(b, 'RK4 doubling'), False),
            ('Merson 4(3) (adaptive)', g(b, 'Merson 4(3)'), False),
            ('Fehlberg 4(5) (adaptive)', g(b, 'RKF4(5)'), False),
            ('free selector + step control', g(b, 'free selector + step control'), True),
            ('Dormand–Prince 5(4) (adaptive, order 5)', g(b, 'Dormand-Prince 5(4)'), False)]
    for r in rows: print(f'{r[0]:42s} {r[1]:.0f}')
    fig, ax = plt.subplots(figsize=(9, 4.4)); style(ax)
    bars(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], lambda v: f'{v:.0f}')
    ax.set_xlim(0, max(r[1] for r in rows)*1.15)
    ax.set_xlabel('f-evaluations to reach error 1e-6 (geometric mean, 5 families) — lower is better', color=MUTED)
    ax.set_title('Against classical solvers', loc='left', color=INK, fontsize=13)
    fig.tight_layout(); fig.savefig(OUT/'positioning.png', dpi=170)


if __name__ == '__main__':
    heldout(); positioning()

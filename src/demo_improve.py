"""Demo 2 (Improve): the free history selector choosing the Kutta tableau (c2, c3) at every step along a
van der Pol trajectory it has never seen (prior learned on the other 7 families). Compares the running
global error with RK4 and Ralston (same h, 4 f-evaluations per step for all three). 24 instances are run; the
animated one is the instance with the median selector/RK4 error ratio (chosen automatically, not hand-picked),
and the 24-instance geometric means are printed on the figure.

Usage: python demo_improve.py   -> demo/improve.gif, demo/improve.png, demo/improve_log.json
"""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter
from rk_adaptive import Suite, chart, fixed, RK4A, RK4B
from rk_history_selector import HistBayes, LearnedPrior

torch.set_default_dtype(torch.float64)
OUT = Path('demo'); OUT.mkdir(exist_ok=True)
COL = {'RK4': '#257de0', 'Ralston': '#f47230', 'free selector': '#00b894'}
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
FAM, H, STEPS, SEED, NINST = 3, 0.05, 200, 42, 24      # van der Pol


@torch.no_grad()
def main():
    prior = LearnedPrior([j for j in range(8) if j != FAM])
    d = Suite(SEED, NINST, [FAM], fixed_h=H)
    ys, cs = {}, []
    for name, m in (('RK4', fixed(RK4A, RK4B)), ('Ralston', chart(0.4, 0.45573725)),
                    ('free selector', HistBayes(W=4, p=6, prior=prior)), ('reference', None)):
        y = d.y0; traj = [y.numpy()]
        for n in range(STEPS):
            t = d.t0+n*d.h
            if m is None: y = d.reference(t, y, d.h, nsub=256)
            else:
                y, c = m(d.rhs, t, y, d.h)
                if name == 'free selector': cs.append(c.numpy())
            traj.append(y.numpy())
        ys[name] = np.array(traj)                                   # (STEPS+1, NINST, 2)
    rms = {k: np.sqrt((np.square(ys[k]-ys['reference']).sum(-1)).mean(0)) for k in COL}
    rf, rr = rms['free selector']/rms['RK4'], rms['Ralston']/rms['RK4']
    gf, gr = float(np.exp(np.log(rf).mean())), float(np.exp(np.log(rr).mean()))
    i0 = int(np.argsort(rf)[NINST//2])
    print(f'{NINST} instances, RMS error vs RK4: selector {gf:.2f}, Ralston {gr:.2f}; animated instance {i0} '
          f'(selector {rf[i0]:.2f}, Ralston {rr[i0]:.2f})')
    cs = np.array(cs)[:, i0]
    ys = {k: v[:, i0] for k, v in ys.items()}
    err = {k: np.linalg.norm(ys[k]-ys['reference'], axis=1) for k in COL}
    json.dump(dict(c=cs.tolist(), err={k: v.tolist() for k, v in err.items()}, ref=ys['reference'].tolist(),
                   geo_selector=gf, geo_ralston=gr, instance=i0), open(OUT/'improve_log.json', 'w'))
    ref = ys['reference']; tt = np.arange(STEPS+1)*H

    fig = plt.figure(figsize=(12, 4.6)); fig.patch.set_facecolor('white')
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.32)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    for ax in (a1, a2, a3):
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    # panel 1: phase plane
    a1.plot(ref[:, 0], ref[:, 1], color=GRID, lw=2)
    trail1, = a1.plot([], [], color=INK, lw=1.5); dot1, = a1.plot([], [], 'o', color=INK, ms=8)
    a1.set_title('van der Pol (unseen family)', loc='left', color=INK, fontsize=12)
    a1.set_xlabel('$x$', color=MUTED); a1.set_ylabel('$\\dot x$', color=MUTED)
    # panel 2: the chosen tableau in the box
    a2.add_patch(Rectangle((0.08, 0.47), 0.34, 0.25, fill=False, ec=MUTED, lw=1, ls=(0, (4, 3))))
    a2.plot([0.4], [0.45573725], 's', color=COL['Ralston'], ms=9, mec='white', mew=2)
    a2.text(0.405, 0.44, 'Ralston', color=INK, fontsize=9, va='top')
    a2.text(0.085, 0.725, 'safe box', color=MUTED, fontsize=9, va='bottom')
    a2.set_xlim(0.05, 0.52); a2.set_ylim(0.40, 0.76)
    trail2, = a2.plot([], [], color=COL['free selector'], lw=1, alpha=0.5)
    dot2, = a2.plot([], [], 'o', color=COL['free selector'], ms=10, mec='white', mew=2)
    a2.set_title('Tableau chosen this step', loc='left', color=INK, fontsize=12)
    a2.set_xlabel('$c_2$', color=MUTED); a2.set_ylabel('$c_3$', color=MUTED)
    # panel 3: running global error
    a3.set_yscale('log'); a3.set_xlim(0, tt[-1]*1.2)
    lo = min(v[5:].min() for v in err.values()); hi = max(v.max() for v in err.values())
    a3.set_ylim(lo/3, hi*3)
    el = {k: a3.plot([], [], color=COL[k], lw=2)[0] for k in COL}
    lab = {k: a3.text(0, 0, '', color=INK, fontsize=9, va='center') for k in COL}
    a3.set_title('Global error (same cost per step)', loc='left', color=INK, fontsize=12)
    a3.set_xlabel('time', color=MUTED)
    fig.suptitle('Improving RK4: choose the order-4 tableau every step from free history information',
                 color=INK, fontsize=14, x=0.01, ha='left')
    fig.text(0.01, 0.885, f'Over {NINST} trajectories: RMS error {gf:.2f}× RK4 (Ralston {gr:.2f}×). Shown: the median trajectory.',
             color=MUTED, fontsize=10, ha='left')
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.06, right=0.97)

    def frame(i):
        k = i+1
        trail1.set_data(ref[:k+1, 0], ref[:k+1, 1]); dot1.set_data([ref[k, 0]], [ref[k, 1]])
        j = min(i, len(cs)-1); s0 = max(0, j-12)
        trail2.set_data(cs[s0:j+1, 0], cs[s0:j+1, 1]); dot2.set_data([cs[j, 0]], [cs[j, 1]])
        ends = {}
        for n_, ln in el.items():
            ln.set_data(tt[1:k+1], np.maximum(err[n_][1:k+1], 1e-300)); ends[n_] = max(err[n_][k], lo/3)
        prev = None
        for n_ in sorted(ends, key=ends.get):
            y = ends[n_] if prev is None else max(ends[n_], prev*1.35); prev = y
            lab[n_].set_position((tt[k]+0.2, y)); lab[n_].set_text(n_)
        return []

    frames = list(range(0, STEPS))+[STEPS-1]*20
    FuncAnimation(fig, frame, frames=frames, interval=70).save(OUT/'improve.gif', writer=PillowWriter(fps=14), dpi=85)
    frame(STEPS-1); fig.savefig(OUT/'improve.png', dpi=150)


if __name__ == '__main__':
    main()

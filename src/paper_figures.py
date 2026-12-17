"""Figures for the identifiability framing (paper/figures/paper_fig*.png|pdf). Usage: python src/paper_figures.py [1 2 3 4 5 6]"""
import json, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']   # fixed categorical order
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 2, 'lines.markersize': 6, 'savefig.dpi': 200})
R = lambda f: json.load(open(f'results/{f}.json'))


def save(fig, n):
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(f'paper/figures/paper_fig{n}.{ext}', bbox_inches='tight')
    plt.close(fig); print('wrote paper/figures/paper_fig%d' % n)


def fig1():
    """(a) linear trap: share of RK4 loss per family on notebook-02 data; (b) balanced loss map with walls."""
    import rk
    from rk_order4 import Objective
    ref = Objective(rk.Problems(100)).ref.numpy(); share = ref/ref.sum()
    names = ['rotation\n(linear)', 'logistic', 'triangular', 'forced\n(linear in y)']
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ax[0].barh(range(4), share*100, color=C[0], height=.6)
    for i, s in enumerate(share): ax[0].text(s*100+1, i, f'{s*100:.1f}%', va='center', color=INK)
    ax[0].set_yticks(range(4), names); ax[0].invert_yaxis(); ax[0].set_xlim(0, 115)
    ax[0].set_xlabel('share of the notebook-02 training loss (RK4)'); ax[0].grid(axis='y', visible=False)
    ax[0].set_title('(a) the loss is almost all linear rotation,\nwhere every order-4 method is identical', loc='left', fontsize=9)
    m = R('rk_order4_map'); g = np.array(m['grid']); Z = np.log10(np.array(m['Z_bal'], dtype=float))
    im = ax[1].pcolormesh(g, g, np.clip(Z, -0.5, 3).T, cmap='Blues_r', shading='nearest', rasterized=True)
    cb = fig.colorbar(im, ax=ax[1], pad=.02); cb.set_label('log10 balanced loss / RK4', color=INK)
    x = np.linspace(-.5, 1.5, 400)
    wall = dict(color=C[7], lw=2); rem = dict(color=INK2, lw=1.2, ls='--')
    ax[1].axvline(.5, **wall, label='wall (loss diverges)')
    xd = x[np.abs(6*x-4) > .05]; yd = (4*xd-3)/(6*xd-4)
    for sgn in (xd < 2/3, xd > 2/3): ax[1].plot(xd[sgn], yd[sgn], **wall)
    ax[1].plot(x, x, **rem, label='removable (stages merge)')
    for v in (0, 1): ax[1].axvline(v, **rem); ax[1].axhline(v, **rem)
    for (p2, p3), lab in [((.5, .5), 'RK4 family'), ((1, .5), 'Kutta (1,½)'), ((.5, 0), 'Kutta (½,0)')]:
        ax[1].plot(p2, p3, 'o', color='white', mec=INK, ms=7, zorder=5)
        ax[1].annotate(lab, (p2, p3), (6, 6), textcoords='offset points', color=INK, fontsize=8)
    ax[1].plot(.4, (14-3*5**.5)/16, 'D', color=C[3], mec=INK, ms=6, zorder=5, label='Ralston (1962)')
    ax[1].set_xlim(-.5, 1.5); ax[1].set_ylim(-.5, 1.5); ax[1].set_xlabel('$c_2$'); ax[1].set_ylabel('$c_3$')
    ax[1].legend(loc='lower left', fontsize=7.5, facecolor='white', frameon=True, framealpha=.9)
    ax[1].set_title('(b) Kutta chart: only $c_2=1/2$ and $D=0$ are walls;\nspecial families appear as directional limits', loc='left', fontsize=9)
    save(fig, 1)


def fig2():
    """Rank of the data map vs convergence order of the fitted method (notebook 05, engineered data)."""
    rec = R('rk_recovery')['records']; groups = defaultdict(list)
    for r in rec:
        if r['stages'] != 4: continue
        lab = f"N={r['n']}" + (', linear' if r['linear'] else '') + ('' if r['h'] == 1 else f", h={r['h']}" + ('' if r['balanced'] else ' unscaled'))
        groups[lab].append(r)
    fig, ax = plt.subplots(figsize=(6.2, 3.6)); rng = np.random.default_rng(0)
    for k, (lab, rs) in enumerate(groups.items()):
        rank = rs[0]['feature_rank']; sl = [r['convergence']['slope'] for r in rs]
        ok = [max(abs(x) for x in r['residuals'][:8]) < 1e-8 for r in rs]
        xs = rank+rng.uniform(-.25, .25, len(rs))+(k-3)*.06
        ax.scatter(xs, sl, s=34, color=C[k % 8], edgecolor='white', lw=.8, label=f'{lab} ({sum(ok)}/{len(rs)} recovered)', zorder=3)
    ax.set_xticks([4, 6, 8], ['4/8\n(orders 1–2)', '6/8\n(orders 1–3)', '8/8\n(full)'])
    ax.set_xlabel('rank of the data-to-residual map (fully constrained order levels)')
    ax.set_ylabel('convergence slope of fitted method'); ax.set_ylim(0, 4.6)
    for y in (2, 3, 4): ax.axhline(y, color=INK2, lw=.6, ls=':')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_title('Rank-deficient data give exactly the constrained order; full rank is needed but not sufficient',
                 loc='left', fontsize=9)
    save(fig, 2)


def fig3():
    """Predicted vs actual data-minimizer residual; random inits overlaid."""
    d = R('rk_identifiability_bias'); fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for k, (name, v) in enumerate(d.items()):
        s = int(name.split()[0]); col = C[0] if s == 2 else C[1]
        ax.scatter(v['pred_max'], v['warm_max'], s=46, color=col, edgecolor='white', zorder=4,
                   label=('data minimizer, %d stages' % s) if name.endswith('positive_raw') else None)
        for r in v['random_init']:
            ax.scatter(v['pred_max'], r, s=30, facecolor='none', edgecolor=col, lw=1, zorder=3,
                       label=('random inits (notebook 06), %d stages' % s) if name.endswith('positive_raw') and r == v['random_init'][0] else None)
    lim = [1e-6, 0.5]; ax.plot(lim, lim, color=INK2, lw=1, ls='--', label='prediction = actual')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel(r'predicted residual $\|G_p^+G_{>p}r_{>p}\|_\infty$'); ax.set_ylabel('achieved max order residual')
    ax.legend(fontsize=7.5, loc='lower right')
    ax.annotate('optimizer failures\n(information present)', (3e-6, 2.5e-3), color=INK, fontsize=8)
    ax.set_title('The bias formula predicts what the data allow;\npoints above the diagonal are optimizer failures',
                 loc='left', fontsize=9)
    save(fig, 3)


def fig4():
    """Order barrier: best achievable residual vs h for each order (single step size, float64)."""
    d = R('rk_identifiability_window')['nb06 all four']; h = np.array([r['h'] for r in d])
    E = np.array([r['per_order'] for r in d]); fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for q in range(4):
        ax.plot(h, E[:, q], color=C[q], label=f'order {q+1}')
        i = E[:, q].argmin(); ax.plot(h[i], E[i, q], 'o', color=C[q], mec='white')
        ax.axhline(1e-16**((4-q)/5), color=C[q], lw=.8, ls=':')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-15, 1)
    ax.set_xlabel('step size h (single step size in the data)'); ax.set_ylabel('error of identified residuals')
    ax.legend(fontsize=8, loc='lower right', title='dotted: $\\varepsilon^{(5-q)/5}$', title_fontsize=7.5)
    ax.set_title('The order barrier: bias ~ $h^{5-q}$ vs rounding ~ $\\varepsilon/h^q$;\n'
                 'order 4 cannot be pinned below ~1e-4 from one step size', loc='left', fontsize=9)
    save(fig, 4)


def fig5():
    """(a) recovery from random inits per loss; (b) convergence of recovered 6-stage tableaux vs Cash-Karp."""
    import rk
    from rk_adaptive import Suite
    d4, d6 = R('rk_identifiability_design4'), R('rk_identifiability_design6')
    labels = {'projected (per order)': 'projected loss\n(designed data)', 'conventional |h|^-s': 'conventional\n|h|$^{-s}$, signed h',
              'conventional, positive h only': 'conventional,\npositive h', 'direct order conditions (oracle)': 'solve order\nconditions directly'}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(labels)); w = .36
    for k, (dd, thr, lab) in enumerate([(d4, 1e-6, '4 stages → order 4'), (d6, 1e-5, '6 stages → order 5')]):
        vals = [sum(r['max_res'] < thr for r in dd[n]) if n in dd else np.nan for n in labels]
        ax[0].bar(x+(k-.5)*w, vals, w*.94, color=C[k], label=lab)
        for xi, v in zip(x, vals):
            ax[0].text(xi+(k-.5)*w, (0 if np.isnan(v) else v)+.2, 'n/a' if np.isnan(v) else f'{v}', ha='center', fontsize=8, color=INK)
    ax[0].set_xticks(x, labels.values(), fontsize=7.5); ax[0].set_ylim(0, 11.5); ax[0].set_ylabel('recovered out of 10 random inits')
    ax[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 0.92)); ax[0].grid(axis='x', visible=False)
    ax[0].set_title('(a) same data, same optimizer and budget; only the loss differs', loc='left', fontsize=9)
    A = torch.zeros(6, 6); A[1, 0] = 1/5; A[2, :2] = torch.tensor([3/40, 9/40]); A[3, :3] = torch.tensor([3/10, -9/10, 6/5])
    A[4, :4] = torch.tensor([-11/54, 5/2, -70/27, 35/27]); A[5, :5] = torch.tensor([1631/55296, 175/512, 575/13824, 44275/110592, 253/4096])
    b = torch.tensor([37/378, 0, 250/621, 125/594, 0, 512/1771])
    dat = Suite(300, 4, range(8), fixed_h=0.1); ref = dat.reference(dat.t0, dat.y0, torch.ones_like(dat.t0), nsub=4096)
    ns = np.array([10, 20, 40, 80, 160, 320])
    def errs(A, b):
        out = []
        for n in ns:
            hh = torch.full_like(dat.t0, 1/n); y = dat.y0
            for k in range(n): y = rk.step(dat.rhs, dat.t0+k*hh, y, hh, A, b)
            out.append((y-ref).abs().max().item())
        return np.array(out)
    for k, r in enumerate(d6['projected (per order)']):
        ax[1].loglog(1/ns, errs(torch.tensor(r['A']), torch.tensor(r['b'])), color=C[0], lw=1, alpha=.55,
                     label='learned from data (10 inits)' if k == 0 else None)
    ax[1].loglog(1/ns, errs(A, b), color=C[1], lw=2, label='Cash–Karp 5th order')
    ax[1].loglog(1/ns, 3e-1*(1/ns)**5, color=INK2, lw=1, ls='--', label='slope 5')
    ax[1].set_xlabel('step size h'); ax[1].set_ylabel('max global error at T = 1')
    ax[1].legend(fontsize=8, loc='upper left')
    ax[1].set_title('(b) recovered 6-stage tableaux are order 5\n(test set includes the held-out Brusselator)', loc='left', fontsize=9)
    save(fig, 5)


def fig6():
    """State-dependent order-4 tableaux: in-distribution vs held-out (geometric mean of MSE / MSE_RK4, wide h).
    In-distribution: results/rk_adaptive_ralston.json. Held-out: leave-one-family-out geo means from
    results/rk_adaptive_{features,imitate,derivs}_lofo_*.json and rk_adaptive_ralston.json (aggregated earlier)."""
    ind = {k: v['geo'] for k, v in R('rk_adaptive_ralston')['methods'].items()}
    rows = [  # name, in-distribution, held-out (None = not run)
        ('greedy oracle (reference)', 0.17, 0.17), ('leading-error selector (exact derivatives)', ind['leading-error selector'], 0.25),
        ('network, cheap state features', np.mean([ind[f'adaptive raw (log loss) s{s}'] for s in range(3)]), 1.08),
        ('network, history features', None, 0.92), ('network, imitating the oracle', None, 0.85),
        ('network, exact derivative features', None, 0.70), ('best learned constant', ind['best constant, box (log loss)'], 0.84),
        ('Ralston 1962 (no training)', ind['Ralston min-error-bound'], ind['Ralston min-error-bound']),
        ('3/8 rule', ind['3/8 rule'], ind['3/8 rule'])]
    fig, ax = plt.subplots(figsize=(7.4, 3.8)); y = np.arange(len(rows))[::-1]
    for yi, (n, a, h) in zip(y, rows):
        if a is not None and h is not None: ax.plot([a, h], [yi, yi], color=GRID, lw=3, zorder=1)
        if a is not None: ax.plot(a, yi, 'o', color=C[0], mec='white', ms=8, zorder=3)
        if h is not None: ax.plot(h, yi, 's', color=C[1], mec='white', ms=7, zorder=3)
    ax.plot([], [], 'o', color=C[0], label='in-distribution'); ax.plot([], [], 's', color=C[1], label='held-out family (LOFO)')
    ax.axvline(1, color=INK2, lw=1, ls='--'); ax.text(1.02, y[0], 'RK4', color=INK2, fontsize=8, va='center')
    ax.axvline(ind['Ralston min-error-bound'], color=C[3], lw=1, ls=':')
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xscale('log'); ax.set_xlim(.12, 1.4)
    ax.set_xticks([.15, .25, .5, .75, 1], ['0.15', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel('geometric mean of MSE / MSE(RK4)   (step savings for order 4: 1 − ratio$^{1/8}$)')
    sec = ax.secondary_xaxis('top', functions=(lambda r: 1-np.clip(r, 1e-9, None)**.125, lambda s: (1-s)**8))
    sec.set_xticks([.2, .15, .1, .05, 0], ['20%', '15%', '10%', '5%', '0%']); sec.set_xlabel('steps saved', color=INK2)
    ax.legend(fontsize=8, loc='lower left'); ax.grid(axis='y', visible=False)
    ax.set_title('Large headroom exists (oracle, selector), but learned networks do not transfer;\nRalston 1962 beats every cheap-feature model on held-out families',
                 loc='left', fontsize=9)
    save(fig, 6)


if __name__ == '__main__':
    for n in (sys.argv[1:] or '123456'):
        globals()[f'fig{n}']()

"""Work-precision comparison: free history selector (learned prior, leave-one-family-out) vs fixed-step RK4 / Ralston
vs adaptive Dormand-Prince 5(4) (scipy RK45) and DOP853.

Each instance of each family is integrated from t0 over [t0, t0+TEND]; error = |y(T) - y_ref(T)| (2-norm), with
y_ref from DOP853 at rtol 1e-13. Cost = number of f evaluations (fixed-step 4-stage methods: 4 per step).
Per family we report the geometric mean over instances of the error and the mean number of evaluations.

Usage: python rk_vs_dopri.py            (writes results/rk_vs_dopri.json)
"""
import json
import numpy as np
import torch
from scipy.integrate import solve_ivp
from rk_adaptive import Suite, FAMS, OUT, chart, fixed, RK4A, RK4B
from rk_history_selector import HistBayes, LearnedPrior

torch.set_default_dtype(torch.float64)
TEND, N_INST, SEED = 5.0, 16, 777
NSTEPS = (10, 20, 40, 80, 160, 320, 640)
TOLS = tuple(10.0**-k for k in range(3, 12))


def instance_fun(d, i):
    s = d.subset(torch.arange(len(d.kind)) == i)
    def f(t, y):
        return s.rhs(torch.tensor([t]), torch.tensor(y)[None])[0].numpy()
    return f


def reference(d):
    out = []
    for i in range(len(d.kind)):
        t0 = d.t0[i].item()
        r = solve_ivp(instance_fun(d, i), (t0, t0+TEND), d.y0[i].numpy(), method='DOP853', rtol=1e-13, atol=1e-15)
        out.append(r.y[:, -1])
    return np.array(out)


def gmean(e):
    e = np.where(np.isfinite(e), e, 1e3); return float(np.exp(np.log(np.maximum(e, 1e-300)).mean()))


@torch.no_grad()
def fixed_curve(d, yref, make):
    pts = []
    for n in NSTEPS:
        m = make(); h = torch.full_like(d.t0, TEND/n); y = d.y0
        if hasattr(m, 'reset'): m.reset()
        for j in range(n): y, _ = m(d.rhs, d.t0+j*h, y, h)
        e = np.linalg.norm(y.numpy()-yref, axis=1)
        pts.append((4*n, gmean(e)))
    return pts


def adaptive_curve(d, yref, method):
    pts = []
    for tol in TOLS:
        e, nf = [], []
        for i in range(len(d.kind)):
            t0 = d.t0[i].item()
            r = solve_ivp(instance_fun(d, i), (t0, t0+TEND), d.y0[i].numpy(), method=method, rtol=tol, atol=tol)
            e.append(np.linalg.norm(r.y[:, -1]-yref[i])); nf.append(r.nfev)
        pts.append((float(np.mean(nf)), gmean(np.array(e))))
    return pts


def evals_at(pts, target):
    """Interpolate (log-log) the number of evaluations needed to reach error `target`; None if out of range."""
    pts = sorted(pts); x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts])
    for k in range(len(pts)-1):
        lo, hi = sorted((y[k], y[k+1]))
        if lo <= np.log(target) <= hi and y[k] != y[k+1]:
            w = (np.log(target)-y[k])/(y[k+1]-y[k]); return float(np.exp(x[k]+w*(x[k+1]-x[k])))
    return None


def main():
    out = {}
    for k in range(8):
        keep = [j for j in range(8) if j != k]
        prior = LearnedPrior(keep)
        d = Suite(SEED, N_INST, [k], fixed_h=0.1)
        yref = reference(d)
        curves = {
            'RK4': fixed_curve(d, yref, lambda: fixed(RK4A, RK4B)),
            'Ralston': fixed_curve(d, yref, lambda: chart(0.4, 0.45573725)),
            'free selector (learned prior, held out)': fixed_curve(d, yref, lambda: HistBayes(W=4, p=6, prior=prior)),
            'Dormand-Prince 5(4)': adaptive_curve(d, yref, 'RK45'),
            'DOP853': adaptive_curve(d, yref, 'DOP853'),
        }
        out[FAMS[k]] = curves
        line = []
        for tgt in (1e-4, 1e-6, 1e-8):
            ev = {nm: evals_at(c, tgt) for nm, c in curves.items()}
            line.append(f"err {tgt:.0e}: " + ', '.join(f"{nm.split(' ')[0]} {v:.0f}" if v else f"{nm.split(' ')[0]} -" for nm, v in ev.items()))
        print(FAMS[k], '\n   ' + '\n   '.join(line), flush=True)
        json.dump(out, open(OUT/'rk_vs_dopri.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

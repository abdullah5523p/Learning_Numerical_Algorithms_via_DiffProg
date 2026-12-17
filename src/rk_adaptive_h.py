"""Order-4 adaptive-step comparison (work-precision), same problems as rk_vs_dopri.py.

Methods (all advance with an order-4 solution, same controller: RMS error norm with atol = rtol = tol,
accept if err <= 1, factor = clip(0.9 err^(-1/(q+1)), 0.2, 10), no growth right after a rejection):
  RKF4(5)          Fehlberg, advance with the order-4 solution, error = difference to order 5   (6 evals/attempt)
  Merson 4(3)      5 stages, standard Merson estimate (order-3 embedded, q = 3)               (5 evals/attempt)
  RK4 doubling     one full + two half RK4 steps, err = (y_half - y_full)/15, advance y_half  (11 evals/attempt)
  free selector    the free history selector (learned prior, held out) choosing the tableau AND the step size from
                   its posterior predicted local error, a priori (h shrunk before the step until predicted err <= 1);
                   no embedded estimate, no rejected steps, 4 evals/step.
Reference: Dormand-Prince 5(4) (scipy RK45, advances with order 5).

Usage: python rk_adaptive_h.py check    (calibration of predicted vs actual local error)
       python rk_adaptive_h.py          (full run, writes results/rk_adaptive_h.json)
"""
import json
import sys
import numpy as np
import torch
from scipy.integrate import solve_ivp
from rk_adaptive import Suite, FAMS, OUT
from rk_order4 import kutta
from rk_history_selector import HistBayes, LearnedPrior
from rk_vs_dopri import reference, instance_fun, gmean, evals_at, TEND, SEED

torch.set_default_dtype(torch.float64)
N_INST = 8
TOLS = tuple(10.0**-k for k in range(4, 11))


def rms(x): return float(np.sqrt(np.mean(np.square(x))))


def initial_step(f, t0, y0, f0, q, tol):
    sc = tol+np.abs(y0)*tol
    d0, d1 = rms(y0/sc), rms(f0/sc)
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01*d0/d1
    f1 = f(t0+h0, y0+h0*f0)
    d2 = rms((f1-f0)/sc)/h0
    h1 = max(1e-6, h0*1e-3) if max(d1, d2) <= 1e-15 else (0.01/max(d1, d2))**(1/(q+1))
    return min(100*h0, h1)


# ------------------------------------------------------------------ classical embedded / doubling methods
FEHL_A = [[], [1/4], [3/32, 9/32], [1932/2197, -7200/2197, 7296/2197], [439/216, -8, 3680/513, -845/4104],
          [-8/27, 2, -3544/2565, 1859/4104, -11/40]]
FEHL_C = [0, 1/4, 3/8, 12/13, 1, 1/2]
FEHL_B4 = np.array([25/216, 0, 1408/2565, 2197/4104, -1/5, 0])
FEHL_B5 = np.array([16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55])
MER_A = [[], [1/3], [1/6, 1/6], [1/8, 0, 3/8], [1/2, 0, -3/2, 2]]
MER_C = [0, 1/3, 1/3, 1/2, 1]
MER_B = np.array([1/6, 0, 0, 2/3, 1/6])
MER_E = np.array([2, 0, -9, 8, -1])/30
RK4_A = [[], [1/2], [0, 1/2], [0, 0, 1]]; RK4_C = [0, 1/2, 1/2, 1]; RK4_B = np.array([1/6, 1/3, 1/3, 1/6])


def stages(f, t, y, h, A, C, k1):
    K = [k1]
    for i in range(1, len(C)):
        K.append(f(t+C[i]*h, y+h*sum(a*K[j] for j, a in enumerate(A[i]))))
    return np.array(K)


def embedded(name):
    """Returns step(f, t, y, h, k1) -> (y_new, err_vector, n_new_evals), and q (estimator order)."""
    if name == 'RKF4(5)':
        def st(f, t, y, h, k1):
            K = stages(f, t, y, h, FEHL_A, FEHL_C, k1); return y+h*FEHL_B4@K, h*(FEHL_B5-FEHL_B4)@K, 5
        return st, 4
    if name == 'Merson 4(3)':
        def st(f, t, y, h, k1):
            K = stages(f, t, y, h, MER_A, MER_C, k1); return y+h*MER_B@K, h*MER_E@K, 4
        return st, 3
    if name == 'RK4 doubling':
        def st(f, t, y, h, k1):
            yf = y+h*RK4_B@stages(f, t, y, h, RK4_A, RK4_C, k1)
            ym = y+h/2*RK4_B@stages(f, t, y, h/2, RK4_A, RK4_C, k1)
            yh = ym+h/2*RK4_B@stages(f, t+h/2, ym, h/2, RK4_A, RK4_C, f(t+h/2, ym))
            return yh, (yh-yf)/15, 10
        return st, 4
    raise ValueError(name)


def run_embedded(f, t0, y0, tol, name):
    st, q = embedded(name)
    t, y, tend = t0, y0.copy(), t0+TEND
    k1 = f(t, y); nf = 1
    h = initial_step(f, t, y, k1, q, tol); nf += 1
    rejected = False
    while t < tend-1e-14*max(1, abs(tend)):
        h = min(h, tend-t)
        yn, e, n = st(f, t, y, h, k1); nf += n
        err = rms(e/(tol+tol*np.maximum(np.abs(y), np.abs(yn))))
        if err <= 1:
            t, y = t+h, yn; k1 = f(t, y); nf += 1
            fac = 10.0 if err == 0 else min(10.0, max(0.2, 0.9*err**(-1/(q+1))))
            if rejected: fac = min(1.0, fac)
            h *= fac; rejected = False
        else:
            h *= max(0.2, 0.9*err**(-1/(q+1))); rejected = True
        if h < 1e-12: return y, nf, False
    return y, nf, True


# ------------------------------------------------------------------ free selector with a priori step-size control
class FreeAdaptiveH:
    def __init__(self, prior, W=4):
        self.sel = HistBayes(W=W, p=6, prior=prior); self.W = W

    def run(self, rhs1, t0, y0, tol, log=None):
        """rhs1: torch rhs for a batch of 1. Returns y(T), nfev, ok."""
        sel, W = self.sel, self.W
        f = lambda t, y: rhs1(torch.tensor([t]), y[None])[0]
        t, y, tend = t0, torch.tensor(y0), t0+TEND
        k1 = f(t, y); nf = 1
        h = initial_step(lambda tt, yy: f(tt, torch.tensor(yy)).numpy(), t, y.numpy(), k1.numpy(), 4, tol); nf += 1
        hist = []                                           # (A, b, K (4, d), h_j), most recent first
        c0 = sel.init
        while t < tend-1e-14*max(1, abs(tend)):
            h = min(h, tend-t); err = None
            if len(hist) >= W:
                for it in range(4):
                    tabs = [((A*(hj/h))[None], (b*(hj/h))[None]) for A, b, _, hj in hist[:W]]
                    V = torch.cat([k1[None, None]]+[K[None] for _, _, K, _ in hist[:W]], 1)
                    V = torch.cat([torch.ones(V.shape[:-1]+(1,)), V], -1); fn = V[:, 0].norm(dim=-1)
                    G5, cov, w = sel.posterior(V, tabs, torch.tensor([h]), fn)
                    G5 = G5[0, :, 1:]; cov = cov[0]; d = G5.shape[-1]
                    m = sel.E@G5                                          # (G, d)
                    var = torch.einsum('gk,kl,gl->g', sel.E, cov, sel.E)  # (G,)
                    L = m.pow(2).sum(-1)+d*var
                    L = torch.where(torch.isfinite(L), L, torch.full_like(L, float('inf')))
                    gi = int(L.argmin())
                    if not torch.isfinite(L[gi]): err = None; break
                    sc = tol+tol*y.abs()
                    err = float((((h**5*m[gi])**2+h**10*var[gi])/sc**2).mean().sqrt())
                    if err <= 1 or h < 1e-12: break
                    h = h*max(0.2, 0.9*err**(-1/5))
                c = sel.grid[gi] if err is not None else c0
            else:
                c = c0
            A, b = kutta(c[None, 0], c[None, 1]); A, b = A[0], b[0]
            K = [k1]
            for i in range(1, 4):
                K.append(f(t+float(A[i].sum())*h, y+h*sum(A[i, j]*K[j] for j in range(i))))
            nf += 3
            K = torch.stack(K); yn = y+h*(b@K)
            if log is not None: log.append((t, h, y.clone(), yn.clone(), err, A, b))
            hist.insert(0, (A, b, K, h)); hist = hist[:W]
            t, y = t+h, yn; k1 = f(t, y); nf += 1
            if not torch.isfinite(y).all(): return y.numpy(), nf, False
            if err is None: fac = 1.0 if len(hist) < W else 2.0
            else: fac = 5.0 if err == 0 else min(5.0, max(0.2, 0.9*err**(-1/5)))
            h *= fac
        return y.numpy(), nf, True


def check():
    """Calibration: predicted local error (posterior) vs actual local error of the same step."""
    out = {}
    for k in range(8):
        prior = LearnedPrior([j for j in range(8) if j != k])
        d = Suite(SEED, 4, [k], fixed_h=0.1); ratios = []
        for i in range(4):
            s = d.subset(torch.arange(len(d.kind)) == i); log = []
            FreeAdaptiveH(prior).run(s.rhs, d.t0[i].item(), d.y0[i].numpy(), 1e-7, log=log)
            for (t, h, y, yn, err, A, b) in log:
                if err is None: continue
                ye = s.reference(torch.tensor([t]), y[None], torch.tensor([h]), nsub=64)[0]
                sc = 1e-7+1e-7*y.abs()
                act = float((((yn-ye)/sc)**2).mean().sqrt())
                ratios.append(act/max(err, 1e-300))
        r = np.array(ratios)
        out[FAMS[k]] = dict(median=float(np.median(r)), q90=float(np.quantile(r, .9)), frac_over_1=float((r > 1).mean()))
        print(f'{FAMS[k]:12s} actual/predicted local error: median {np.median(r):.2f}, 90% {np.quantile(r, .9):.2f}, '
              f'max {r.max():.1f}', flush=True)
    return out


def family(k):
    torch.set_num_threads(1)
    prior = LearnedPrior([j for j in range(8) if j != k])
    d = Suite(SEED, N_INST, [k], fixed_h=0.1)
    yref = reference(d)
    curves = {}
    for name in ('RKF4(5)', 'Merson 4(3)', 'RK4 doubling', 'free selector + step control', 'Dormand-Prince 5(4)'):
        pts = []
        for tol in TOLS:
            e, nf = [], []
            for i in range(len(d.kind)):
                t0, y0 = d.t0[i].item(), d.y0[i].numpy()
                if name == 'Dormand-Prince 5(4)':
                    r = solve_ivp(instance_fun(d, i), (t0, t0+TEND), y0, method='RK45', rtol=tol, atol=tol)
                    yT, n = r.y[:, -1], r.nfev
                elif name.startswith('free'):
                    s = d.subset(torch.arange(len(d.kind)) == i)
                    yT, n, _ = FreeAdaptiveH(prior).run(s.rhs, t0, y0, tol)
                else:
                    yT, n, _ = run_embedded(instance_fun(d, i), t0, y0, tol, name)
                e.append(np.linalg.norm(yT-yref[i])); nf.append(n)
            pts.append((float(np.mean(nf)), gmean(np.array(e))))
        curves[name] = pts
    return FAMS[k], curves


def main():
    from multiprocessing import Pool
    with Pool(8) as p:
        res = dict(p.map(family, range(8)))
    out = {f: res[f] for f in FAMS}
    json.dump(out, open(OUT/'rk_adaptive_h.json', 'w'), indent=1)
    for f, curves in out.items():
        print(f)
        for tgt in (1e-4, 1e-6, 1e-8):
            ev = {nm: evals_at(c, tgt) for nm, c in curves.items()}
            print(f'   err {tgt:.0e}: ' + ', '.join(f"{nm}: {v:.0f}" if v else f"{nm}: -" for nm, v in ev.items()))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        json.dump(check(), open(OUT/'rk_adaptive_h_check.json', 'w'), indent=1)
    else:
        main()

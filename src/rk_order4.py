"""The full family of explicit 4-stage, order-4 RK methods, and learning inside it.

Kutta (1901): every explicit 4-stage order-4 method has c4 = 1. For generic (c2, c3) the
tableau is a rational function of (c2, c3):
    b      solves sum_i b_i c_i^k = 1/(k+1), k = 0..3, with c = (0, c2, c3, 1)
    a32  = c3 (c3 - c2) / (2 c2 (1 - 2 c2))
    a42  = (1 - c2)(c2 + c3 - 1 - (2 c3 - 1)^2) / (2 c2 (c3 - c2) D)
    a43  = (1 - 2 c2)(1 - c2)(1 - c3) / (c3 (c3 - c2) D),   D = 6 c2 c3 - 4 (c2 + c3) + 3
    a21 = c2, a31 = c3 - a32, a41 = 1 - a42 - a43.
Singular set: c2 in {0, 1/2, 1}, c3 in {0, 1}, c2 = c3, D = 0. Classical RK4 (c2 = c3 = 1/2)
lies on a singular line: it belongs to a separate one-parameter branch (notebook 02's
`hard` family), not to this generic chart.

Part 1: map the training loss over the (c2, c3) plane and optimize within the family.
Part 2: a state-dependent tableau, (c2, c3) = g_theta(features of the current step), restricted
to a pole-free box. Every step is then an exact order-4 method with bounded coefficients, so the
scheme keeps global order 4 for any feature map that depends only on the start of the step.
"""
import json, math, time
from pathlib import Path
import numpy as np
import torch
import rk

DTYPE = torch.float64
torch.set_default_dtype(DTYPE)
QUAD = torch.tensor([1, 1/2, 1/3, 1/4])


def kutta(c2, c3):
    """Batched (c2, c3) of shape (B,) -> A (B,4,4), b (B,4)."""
    D = 6*c2*c3-4*(c2+c3)+3
    a32 = c3*(c3-c2)/(2*c2*(1-2*c2))
    a42 = (1-c2)*(c2+c3-1-(2*c3-1)**2)/(2*c2*(c3-c2)*D)
    a43 = (1-2*c2)*(1-c2)*(1-c3)/(c3*(c3-c2)*D)
    z, o = torch.zeros_like(c2), torch.ones_like(c2)
    c = torch.stack([z, c2, c3, o], -1)                               # (B,4)
    V = torch.stack([c**k for k in range(4)], -2)                    # (B,4,4): V[k,i] = c_i^k
    b = torch.linalg.solve(V, QUAD.expand(c2.shape+(4,)))
    A = torch.stack([torch.stack([z, z, z, z], -1), torch.stack([c2, z, z, z], -1),
                     torch.stack([c3-a32, a32, z, z], -1), torch.stack([1-a42-a43, a42, a43, z], -1)], -2)
    return A, b


def batched_step(rhs, t, y, h, A, b):
    """One explicit RK step with a separate tableau per problem: A (B,s,s), b (B,s)."""
    c = A.sum(-1)
    ks = []
    for i in range(b.shape[-1]):
        yi = y if i == 0 else y+h[:, None]*sum(A[:, i, j, None]*ks[j] for j in range(i))
        ks.append(rhs(t+c[:, i]*h, yi))
    return y+h[:, None]*sum(b[:, i, None]*ks[i] for i in range(len(ks)))


# ------------------------------------------------------------------ part 1: the map
FAMILIES = ['rotation', 'logistic', 'triangular', 'forced']


def family_mse(A, b, data, steps=4):
    """Per-family trajectory MSE (4-vector). Batched tableau A (B,4,4) or a single (4,4)."""
    if A.dim() == 2:
        A, b = A.expand(len(data.y0), 4, 4), b.expand(len(data.y0), 4)
    y = data.y0; e = 0
    for n in range(steps):
        y = batched_step(data.rhs, data.t0+n*data.h, y, data.h, A, b)
        e = e+((y-data.exact((n+1)*data.h))**2).mean(-1)
    e = e/steps
    return torch.stack([e[data.kind == k].mean() for k in range(4)])


class Objective:
    """raw: plain mean MSE / RK4 (notebook 02's loss, dominated 98% by the rotation family, on which
    every order-4 method is identical). balanced: mean over families of MSE_k / MSE_k(RK4)."""
    def __init__(self, data):
        self.data = data
        self.ref = family_mse(*rk.baseline('RK4'), data).detach()
    def __call__(self, A, b):
        f = family_mse(A, b, self.data)
        return dict(raw=f.mean()/self.ref.mean(), balanced=(f/self.ref).mean(), family=f/self.ref)


def landscape(obj, lo=-0.5, hi=1.5, n=240):
    g = lo+(np.arange(n)+0.5)*(hi-lo)/n          # cell centres: never exactly on c = 0, 1/2, 1
    Zr, Zb = np.full((n, n), np.nan), np.full((n, n), np.nan)
    with torch.no_grad():
        for i, c2 in enumerate(g):
            for j, c3 in enumerate(g):
                try:
                    A, b = kutta(torch.tensor([c2]), torch.tensor([c3]))
                    o = obj(A[0], b[0])
                    Zr[i, j], Zb[i, j] = o['raw'].item(), o['balanced'].item()
                except RuntimeError:
                    pass
    for Z in (Zr, Zb):
        Z[~np.isfinite(Z)] = np.nan
    return g, Zr, Zb


def local_minima(g, Z, k=8):
    """Grid points lower than all 8 neighbours (finite), best k."""
    L = np.log10(Z); out = []
    for i in range(1, len(g)-1):
        for j in range(1, len(g)-1):
            w = L[i-1:i+2, j-1:j+2]
            if np.isfinite(w).all() and L[i, j] == w.min():
                out.append((L[i, j], g[i], g[j]))
    return sorted(out)[:k]


def refine(c2, c3, obj, key):
    p = torch.tensor([c2, c3], requires_grad=True)
    opt = torch.optim.LBFGS([p], lr=1, max_iter=200, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-13, tolerance_change=1e-16)
    def closure():
        opt.zero_grad(); A, b = kutta(p[:1], p[1:]); L = obj(A[0], b[0])[key]; L.backward(); return L
    opt.step(closure)
    with torch.no_grad():
        A, b = kutta(p[:1].detach(), p[1:].detach()); o = obj(A[0], b[0])
    return dict(start=[c2, c3], c2=p[0].item(), c3=p[1].item(), raw=o['raw'].item(), balanced=o['balanced'].item(),
                family=o['family'].tolist())


def per_h_rmse(A, b, seed=300, n=64):
    return {h: rk.evaluate(A, b, seed=seed, n=n, fixed_h=h)['rmse'] for h in [0.05, 0.1, 0.2]}


def full_eval(A, b, test_obj):
    o = test_obj(A, b)
    return dict(test=rk.evaluate(A, b)['rmse'], shift=rk.evaluate(A, b, shifted=True)['rmse'],
                pendulum=rk.pendulum_test(A, b)['rmse'], slope=rk.convergence(A, b)['slope'],
                per_h=per_h_rmse(A, b), residual=rk.order_residuals(A, b).abs().max().item(),
                test_balanced=o['balanced'].item(), test_family=o['family'].tolist(),
                A=A.tolist(), b=b.tolist())


def part1():
    train, valid, test = rk.Problems(100), rk.Problems(200), rk.Problems(300, 64)
    tr, va, te = Objective(train), Objective(valid), Objective(test)
    t0 = time.time()
    g, Zr, Zb = landscape(tr)
    res = dict(grid=g.tolist(), Z_raw=np.nan_to_num(Zr, nan=-1).tolist(), Z_bal=np.nan_to_num(Zb, nan=-1).tolist())
    evals = {}
    for key, Z in [('raw', Zr), ('balanced', Zb)]:
        ref = [refine(c2, c3, tr, key) for _, c2, c3 in local_minima(g, Z)]
        best = min(ref, key=lambda r: r[key])
        A, b = kutta(torch.tensor([best['c2']]), torch.tensor([best['c3']]))
        best['valid'] = va(A[0], b[0])[key].item()
        res['minima_'+key] = ref; res['best_'+key] = best
        evals[f'best order-4 ({key} loss)'] = full_eval(A[0], b[0], te)
    for name in ['RK4', '3/8']:
        evals[name] = full_eval(*rk.baseline(name), te)
    q = 0.25   # notebook 02's hard optimum: q = 1/4 boundary of the c2 = c3 = 1/2 branch
    Aq = torch.tensor([[0, 0, 0, 0], [.5, 0, 0, 0], [.5-q, q, 0, 0], [0, 1-1/(2*q), 1/(2*q), 0]])
    bq = torch.tensor([1/6, 2/3-1/(6*q), 1/(6*q), 1/6])
    evals['RK4 branch q=1/4 (nb 02 hard)'] = full_eval(Aq, bq, te)
    res['eval'] = evals; res['seconds'] = time.time()-t0
    return res


if __name__ == '__main__':
    r = part1()
    Path('results').mkdir(exist_ok=True)
    json.dump(r, open('results/rk_order4_map.json', 'w'))
    print('seconds', round(r['seconds'], 1))
    for key in ['raw', 'balanced']:
        print(key, 'minima:')
        for m in r['minima_'+key]:
            print(f"   c2 {m['c2']:.4f} c3 {m['c3']:.4f}  raw {m['raw']:.4f} balanced {m['balanced']:.4f} family {np.round(m['family'], 3)}")
        print('   best valid', r['best_'+key]['valid'])
    for k, v in r['eval'].items():
        print(f"{k:32s} test {v['test']:.3e} bal {v['test_balanced']:.3f} fam {np.round(v['test_family'], 3)} shift {v['shift']:.3e} "
              f"pend {v['pendulum']:.3e} slope {v['slope']:.2f} res {v['residual']:.0e}")


# ------------------------------------------------------------------ part 2: state-dependent tableau
BOX = dict(c2=(0.05, 0.45), c3=(-1.5, -0.05))   # one pole-free cell of the (c2, c3) chart


class AdaptiveTableau(torch.nn.Module):
    """(c2, c3) = box(MLP(features)); features use only the start of the step: y, h, h*k1.
    Bounded coefficients in a pole-free cell => every step is an exact order-4 method."""
    def __init__(self, init=(0.406, -0.094), width=32, seed=0, use_state=True):
        super().__init__()
        torch.manual_seed(seed)
        self.use_state = use_state
        self.net = torch.nn.Sequential(torch.nn.Linear(5, width), torch.nn.Tanh(),
                                       torch.nn.Linear(width, width), torch.nn.Tanh(), torch.nn.Linear(width, 2))
        torch.nn.init.zeros_(self.net[-1].weight)
        u = [(init[0]-BOX['c2'][0])/(BOX['c2'][1]-BOX['c2'][0]), (init[1]-BOX['c3'][0])/(BOX['c3'][1]-BOX['c3'][0])]
        u = [min(max(x, 0.02), 0.98) for x in u]       # start inside the box even if init lies outside it
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.logit(torch.tensor(u)))

    def coeffs(self, t, y, h, k1):
        x = torch.cat([y, torch.log(h)[:, None], h[:, None]*k1], -1)
        if not self.use_state:          # constant tableau: the MLP sees zeros, only the output bias matters
            x = torch.zeros_like(x)
        s = torch.sigmoid(self.net(x))
        c2 = BOX['c2'][0]+(BOX['c2'][1]-BOX['c2'][0])*s[:, 0]
        c3 = BOX['c3'][0]+(BOX['c3'][1]-BOX['c3'][0])*s[:, 1]
        return c2, c3

    def step(self, rhs, t, y, h):
        c2, c3 = self.coeffs(t, y, h, rhs(t, y))
        A, b = kutta(c2, c3)
        return batched_step(rhs, t, y, h, A, b), (c2, c3)


def model_family_mse(model, data, steps=4):
    y = data.y0; e = 0
    for n in range(steps):
        y, _ = model.step(data.rhs, data.t0+n*data.h, y, data.h)
        e = e+((y-data.exact((n+1)*data.h))**2).mean(-1)
    e = e/steps
    return torch.stack([e[data.kind == k].mean() for k in range(4)]), e


def train_adaptive(seed, iters=400, lr=3e-3, log=print, n_train=32, n_valid=32, use_state=True):
    train, valid = rk.Problems(100, n_train), rk.Problems(200, n_valid)
    rtr = family_mse(*rk.baseline('RK4'), train).detach(); rva = family_mse(*rk.baseline('RK4'), valid).detach()
    model = AdaptiveTableau(seed=seed, use_state=use_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = (float('inf'), None); hist = []
    for it in range(iters+1):
        if it % 20 == 0:
            with torch.no_grad():
                v = (model_family_mse(model, valid)[0]/rva).mean().item()
            hist.append(dict(it=it, valid=v))
            if v < best[0]: best = (v, {k: x.clone() for k, x in model.state_dict().items()})
        if it == iters: break
        L = (model_family_mse(model, train)[0]/rtr).mean()
        opt.zero_grad(); L.backward(); opt.step()
        if it % 100 == 0: log(f'seed {seed} it {it} train balanced {L.item():.4f}')
    model.load_state_dict(best[1])
    return model, hist


@torch.no_grad()
def eval_model(model):
    test = rk.Problems(300, 64)
    ref = family_mse(*rk.baseline('RK4'), test)
    fam, e = model_family_mse(model, test)
    out = dict(test=e.mean().sqrt().item(), test_balanced=(fam/ref).mean().item(), test_family=(fam/ref).tolist())
    sh = rk.Problems(300, 64, shifted=True)
    out['shift'] = model_family_mse(model, sh)[1].mean().sqrt().item()
    # convergence at fixed T = 1 (same instances as rk.convergence)
    ns = [5, 10, 20, 40, 80, 160, 320]; errs = []
    for n in ns:
        d = rk.Problems(300, 24, fixed_h=1/n); errs.append(model_family_mse(model, d, steps=n)[1].mean().sqrt().item())
    out['conv'] = errs
    out['slope'] = float(np.polyfit(np.log(1/np.array(ns[-3:])), np.log(errs[-3:]), 1)[0])
    # pendulum (same setup as rk.pendulum_test)
    from scipy.integrate import solve_ivp
    y0 = torch.tensor([[.4, 0.], [1., .2], [1.8, -.2]])
    rhs = lambda t, y: torch.stack([y[..., 1], -torch.sin(y[..., 0])-.1*y[..., 1]], -1)
    times = np.linspace(0, 10, 101)
    ref_p = torch.tensor(np.stack([solve_ivp(lambda t, y: [y[1], -np.sin(y[0])-.1*y[1]], [0, 10], s, method='DOP853',
                                             rtol=1e-12, atol=1e-14, t_eval=times).y.T for s in y0.numpy()], 1))
    y = y0; pred = [y]; cs = []
    for i in range(100):
        y, c = model.step(rhs, torch.full((3,), times[i]), y, torch.full((3,), 0.1)); pred.append(y); cs.append(torch.stack(c, -1))
    out['pendulum'] = ((torch.stack(pred)-ref_p)**2).mean().sqrt().item()
    # chosen (c2, c3) on the test set, first step, per family
    c2, c3 = model.coeffs(test.t0, test.y0, test.h, test.rhs(test.t0, test.y0))
    out['chosen'] = {FAMILIES[k]: dict(c2=[c2[test.kind == k].min().item(), c2[test.kind == k].max().item()],
                                       c3=[c3[test.kind == k].min().item(), c3[test.kind == k].max().item()]) for k in range(4)}
    out['chosen_pendulum'] = dict(c2=[torch.stack(cs)[..., 0].min().item(), torch.stack(cs)[..., 0].max().item()],
                                  c3=[torch.stack(cs)[..., 1].min().item(), torch.stack(cs)[..., 1].max().item()])
    return out


def part2(variants, seeds=(0, 1, 2), log=print):
    """variants: {name: dict(box=(c3_lo, c3_hi), n_train, n_valid)}; each gets a trained constant
    tableau (same pipeline, use_state=False) and state-dependent tableaux for each seed."""
    res = {}
    for name, v in variants.items():
        BOX['c3'] = v['box']
        out = {}
        m, hist = train_adaptive(0, n_train=v['n_train'], n_valid=v['n_valid'], use_state=False, log=lambda *_: None)
        out['constant'] = eval_model(m); out['constant']['hist'] = hist
        log(f"[{name}] constant: test bal {out['constant']['test_balanced']:.3f} fam {np.round(out['constant']['test_family'], 3)} "
            f"pend {out['constant']['pendulum']:.3e} chosen {out['constant']['chosen']['logistic']}")
        for s in seeds:
            m, hist = train_adaptive(s, n_train=v['n_train'], n_valid=v['n_valid'], log=lambda *_: None)
            r = eval_model(m); r['hist'] = hist; out[f'adaptive seed {s}'] = r
            log(f"[{name}] seed {s}: test bal {r['test_balanced']:.3f} fam {np.round(r['test_family'], 3)} "
                f"pend {r['pendulum']:.3e} slope {r['slope']:.2f} shift {r['shift']:.3e}")
        res[name] = dict(config=v, runs=out)
    BOX['c3'] = (-1.5, -0.05)
    return res

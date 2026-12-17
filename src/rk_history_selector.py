"""Free elementary differentials from the stage values of the last 4 steps, and a selector that uses them.

rk_history_info.py shows: k1 at the current point plus the 16 stage derivatives of the previous 4 steps are 17
B-series vectors whose coefficient matrix C (17 x 17 trees up to order 5) is invertible IF the 4 past steps used
different tableaux (a constant tableau gives rank-deficient history: only 4 of 9 order-5 directions). Then
    V = C diag(h^{|tau|-1}) G + O(h^5),    G_tau = F_tau / sigma(tau),
so G = diag(h^{1-|tau|}) C^{-1} V estimates every elementary differential up to order 5 at zero extra f-evaluations.
The history selector plugs the order-5 estimates into the leading-error formula and picks the box tableau
minimising |LTE|, subject to an excitation rule that keeps the history informative.

Usage: python rk_history_selector.py accuracy | eval [nsteps]
"""
import json, sys, time
import numpy as np
import torch
from bseries import up_to, order, sigma, gamma, phi, elementary_differentials as ed_exact
from rk_history_info import TS, IDX, O5, f_tree
from rk_order4 import kutta, batched_step
from rk_adaptive import Suite, FAMS, OUT, RK4A, RK4B, fixed, chart
from rk_adaptive_wideh import WTask, WIDE
from rk_adaptive_features import BOX, with_reset, GreedyOracle

torch.set_default_dtype(torch.float64)
T = torch.tensor
ORD = T([order(t) for t in TS], dtype=torch.float64)
SIG = T([sigma(t) for t in TS], dtype=torch.float64)
GAM = T([gamma(t) for t in TS], dtype=torch.float64)
O5i = T(O5)


# ---------------------------------------------------------------- tree-system coefficients, batched
def tree_step(z, A, b):
    """z (B,17), A (B,4,4), b (B,4); h = 1. Returns z1, stages list of (B,17)."""
    ks = []
    for i in range(4):
        zi = z+sum(A[:, i, j, None]*ks[j] for j in range(i)) if i else z
        ks.append(f_tree(zi))
    return z+sum(b[:, i, None]*ks[i] for i in range(4)), ks


def coeff_matrix(tabs):
    """tabs: list of 4 (A, b), most recent first. Returns C (B, 17, 17): rows = [k1(n), k1..k4(n-1), ..., (n-4)]."""
    B = tabs[0][0].shape[0]
    z = torch.zeros(B, len(TS)); rows = [f_tree(z)]
    for A, b in tabs:
        z1 = z; z0 = z1.clone()
        for _ in range(12):
            zz, _ = tree_step(z0, A, b); z0 = z0-(zz-z1)
        z = z0; _, ks = tree_step(z, A, b); rows += ks
    return torch.stack(rows, 1)


def estimate_G(C, V, h):
    """V (B,17,d) stage vectors in the same row order; returns G (B,17,d) = F_tau/sigma estimates."""
    X = torch.linalg.solve(C, V)                                  # coefficient-space vectors h^{|tau|-1} G
    return X/h[:, None, None]**(ORD[None, :, None]-1)


def err_coeffs_bs(c2, c3):
    """(N, 9) coefficients of G_tau (=F/sigma) in the leading LTE: Phi_tau - 1/gamma, trees in O5 order."""
    A, b = kutta(c2, c3)
    out = []
    for i in O5:
        t = TS[i]
        out.append(torch.stack([phi(t, A[n], b[n]) for n in range(len(c2))])-1/gamma(t))
    return torch.stack(out, -1)


def grid(box, n=12):
    g2, g3 = np.linspace(*box[0], n), np.linspace(*box[1], n)
    return T([(a, b) for a in g2 for b in g3])


# ---------------------------------------------------------------- run a step and keep its stages
def step_keep(rhs, t, y, h, A, b):
    c = A.sum(-1); ks = []
    for i in range(4):
        yi = y if i == 0 else y+h[:, None]*sum(A[:, i, j, None]*ks[j] for j in range(i))
        ks.append(rhs(t+c[:, i]*h, yi))
    return y+h[:, None]*sum(b[:, i, None]*ks[i] for i in range(4)), torch.stack(ks, 1)


def autonomise(rhs):
    """The B-series is for the autonomised system z = (t, y), f~ = (1, f). Stage vectors get a leading 1."""
    return lambda K: torch.cat([torch.ones(K.shape[:-1]+(1,)), K], -1)


# ---------------------------------------------------------------- order-6 tree system and the windowed estimator
from bseries import up_to as _up
TS6 = _up(6); I6 = {t: i for i, t in enumerate(TS6)}
ORD6 = T([order(t) for t in TS6], dtype=torch.float64)
# order-5 trees in TS6 order must match O5 order in TS (both come from up_to): check
assert [t for t in TS6 if order(t) == 5] == [TS[i] for i in O5]


def f6(z):
    out = []
    for t in TS6:
        v = torch.ones(z.shape[:-1])
        for c in t: v = v*z[..., I6[c]]
        out.append(v)
    return torch.stack(out, -1)


def tree_step6(z, A, b):
    ks = []
    for i in range(4):
        zi = z+sum(A[:, i, j, None]*ks[j] for j in range(i)) if i else z
        ks.append(f6(zi))
    return z+sum(b[:, i, None]*ks[i] for i in range(4)), ks


def rows6(tabs):
    """tabs: list of (A (B,4,4), b (B,4)), most recent first -> (B, 1+4W, 37) coefficient rows."""
    B = tabs[0][0].shape[0]; z = torch.zeros(B, len(TS6)); R = [f6(z)]
    for A, b in tabs:
        z1 = z; z0 = z1.clone()
        for _ in range(14):
            zz, _ = tree_step6(z0, A, b); z0 = z0-(zz-z1)
        z = z0; _, ks = tree_step6(z, A, b); R += ks
    return torch.stack(R, 1)


def needed_basis(box=BOX, n=15):
    """Orthonormal basis (5, 9) of span{e(c) : c in box} (coefficients of G = F/sigma)."""
    g = grid(box, n); E = err_coeffs_bs(g[:, 0], g[:, 1])
    _, s, vt = torch.linalg.svd(E, full_matrices=False)
    r = int((s > 1e-9*s[0]).sum()); return vt[:r]


def functional_weights(R, Ub, h, eps=1e-15):
    """Per instance: weights w_j (K) with sum_k w_jk c_k(tau) = 0 for |tau|<=4, = Ub_j for |tau|=5, minimising
    h^2 |o6^T w|^2 + (eps/h^4)^2 |w|^2 (order-6 contamination + round-off). Returns (B, r, K)."""
    B, K, _ = R.shape; lo, o5, o6 = R[..., ORD6 <= 4], R[..., ORD6 == 5], R[..., ORD6 == 6]
    M = torch.cat([lo, o5], -1).transpose(1, 2)                           # (B, 17, K)
    Q = h[:, None, None]**2*o6@o6.transpose(1, 2)+((eps/h**4)**2)[:, None, None]*torch.eye(K)
    Z = torch.zeros(B, 17, 17)-1e-14*torch.eye(17)
    KKT = torch.cat([torch.cat([Q, M.transpose(1, 2)], -1), torch.cat([M, Z], -1)], 1)
    rhs = torch.cat([torch.zeros(B, K, len(Ub)), torch.cat([torch.zeros(len(Ub), 8), Ub], -1).T.expand(B, 17, len(Ub))], 1)
    sol = torch.linalg.solve(KKT, rhs)
    return sol[:, :K].transpose(1, 2)


def estimate_functionals(V, tabs, Ub, h):
    """V (B, K, d+1) autonomised stage vectors [k1(n), stages of previous steps]; returns (B, r, d+1) = Ub @ G5."""
    W = functional_weights(rows6(tabs), Ub, h)
    return torch.einsum('brk,bkd->brd', W, V)/h[:, None, None]**4


# ---------------------------------------------------------------- accuracy test
@torch.no_grad()
def accuracy(Ws=(4, 6, 8, 12), hs=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3)):
    """From each start: W steps with random box tableaux, then estimate Ub G5 at y_W; compare to exact AD,
    and measure the selection regret |LTE(chosen)| / min |LTE| using the exact elementary differentials."""
    rng = np.random.default_rng(0); res = {}
    Ub = needed_basis(); G9 = grid(BOX); E = err_coeffs_bs(G9[:, 0], G9[:, 1]); alpha = E@Ub.T    # (144, r)
    ic = ((G9-T([0.2996, 0.5553]))**2).sum(-1).argmin()
    for W in Ws:
        for h in hs:
            d = Suite(11, 64, range(8), fixed_h=h); B = len(d.kind); y = d.y0; t = d.t0; hist = []
            for n in range(W):
                c2 = T(rng.uniform(*BOX[0], B)); c3 = T(rng.uniform(*BOX[1], B)); A, b = kutta(c2, c3)
                y1, K = step_keep(d.rhs, t, y, d.h, A, b); hist.insert(0, (A, b, K)); y, t = y1, t+d.h
            ok = torch.isfinite(y).all(-1)
            V = torch.cat([d.rhs(t, y)[:, None]]+[K for _, _, K in hist], 1)
            V = torch.cat([torch.ones(V.shape[:-1]+(1,)), V], -1)
            est = estimate_functionals(V, [(A, b) for A, b, _ in hist], Ub, d.h)[..., 1:]
            Gx = (ed_exact(d.rhs, t, y, TS)/SIG[None, :, None])[:, O5i]
            ex = torch.einsum('rk,bkd->brd', Ub, Gx)
            rel = (est-ex).flatten(1).norm(dim=-1)/ex.flatten(1).norm(dim=-1)
            Lx = torch.einsum('gr,brd->bgd', alpha, ex).norm(dim=-1); Le = torch.einsum('gr,brd->bgd', alpha, est).norm(dim=-1)
            reg = Lx.gather(1, Le.argmin(1, keepdim=True))[:, 0]/Lx.min(1).values
            cst = Lx[:, ic]/Lx.min(1).values
            m = ok & torch.isfinite(rel) & torch.isfinite(reg)
            g = lambda x: torch.exp(torch.log(x[m]).mean()).item()
            res[f'W{W} h{h}'] = dict(rel_median=rel[m].median().item(), regret_geo=g(reg), const_geo=g(cst), n=int(m.sum()))
            print(f"W={W:2d} h={h}: estimate rel err median {rel[m].median():.2e}; |LTE| regret geo {g(reg):.3f} "
                  f"(constant tableau {g(cst):.3f})", flush=True)
    json.dump(res, open(OUT/'rk_history_accuracy.json', 'w'), indent=1)


# ---------------------------------------------------------------- rollout steppers
class Refresh:
    """Exact-derivative leading-error selector, recomputed every K steps (K = None: once at the start)."""
    def __init__(self, K, box=BOX, n=12):
        self.K = K; g = grid(box, n); self.grid = g; self.E = err_coeffs_bs(g[:, 0], g[:, 1])       # (G, 9)
        self.reset()

    def reset(self): self.n = 0; self.c = None; self.evals = 0

    @torch.no_grad()
    def choose(self, rhs, t, y):
        Gx = (ed_exact(rhs, t, y, TS)/SIG[None, :, None])[:, O5i]
        L = torch.einsum('gk,bkd->bgd', self.E, Gx).norm(dim=-1)
        L = torch.where(torch.isfinite(L), L, torch.full_like(L, float('inf')))
        return self.grid[L.argmin(-1)]

    @torch.no_grad()
    def __call__(self, rhs, t, y, h):
        if self.c is None or (self.K is not None and self.n % self.K == 0):
            c = self.choose(rhs, t, y); self.evals += 1
            self.c = c if self.c is None else torch.where(torch.isfinite(y).all(-1, keepdim=True), c, self.c)
        self.n += 1
        A, b = kutta(self.c[:, 0], self.c[:, 1])
        return batched_step(rhs, t, y, h, A, b), self.c


def geo(task, stepper):
    with torch.no_grad():
        r = task.group_mse(task.per_instance(stepper))/task.ref
    fam = torch.tensor([g//len(task.hs) for g in task.groups]); hid = torch.tensor([g % len(task.hs) for g in task.groups])
    ok = torch.isfinite(r) & (r > 0)
    G = lambda m: torch.exp(torch.log(r[m & ok]).mean()).item()
    return dict(geo=G(torch.ones_like(ok)), family={FAMS[k]: G(fam == k) for k in sorted(set(fam.tolist()))},
                per_h={str(task.hs[i]): G(hid == i) for i in sorted(set(hid.tolist()))}, nonfinite=int((~ok).sum()))


def long_task(seed=300, n=48, steps=32, fams=range(8)):
    return with_reset(WTask)(Suite(seed, n, fams, hs=WIDE), hs=WIDE, steps=steps)


def evaluate(steps=32):
    task = long_task(steps=steps); out = {}
    print(f'{len(task.data.kind)} instances, {steps} steps', flush=True)
    methods = {'RK4': fixed(RK4A, RK4B), 'Ralston': chart(0.4, 0.45573725), 'best constant (box)': chart(0.2996, 0.5553)}
    for K in (1, 2, 4, 8, 16, None): methods[f'selector, refresh every {K}' if K else 'selector, once at start'] = Refresh(K)
    methods['greedy oracle'] = GreedyOracle(BOX, task.data)
    for name, m in methods.items():
        t0 = time.time(); r = geo(task, m); out[name] = r
        print(f"{name:32s} geo {r['geo']:.3f}  per-h " + ' '.join(f'{v:.2f}' for v in r['per_h'].values())
              + f"  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(OUT/f'rk_history_refresh_{steps}.json', 'w'), indent=1)


# ---------------------------------------------------------------- free selector: Bayesian estimate from history
class TreeSys:
    """Tree system up to order p, batched; rows(tabs) -> (B, 1+4W, ntrees) B-series coefficients of the history."""
    def __init__(self, p=7):
        self.ts = _up(p); self.idx = {t: i for i, t in enumerate(self.ts)}
        self.ord = T([order(t) for t in self.ts], dtype=torch.float64)
        self.kids = [[self.idx[c] for c in t] for t in self.ts]; self.p = p

    def f(self, z):
        cols = []
        for ks in self.kids:
            v = torch.ones(z.shape[:-1])
            for c in ks: v = v*z[..., c]
            cols.append(v)
        return torch.stack(cols, -1)

    def step(self, z, A, b):
        ks = []
        for i in range(4):
            zi = z+sum(A[:, i, j, None]*ks[j] for j in range(i)) if i else z
            ks.append(self.f(zi))
        return z+sum(b[:, i, None]*ks[i] for i in range(4)), ks

    def rows(self, tabs):
        B = tabs[0][0].shape[0]; z = torch.zeros(B, len(self.ts)); R = [self.f(z)]
        for A, b in tabs:
            z1 = z; z0 = z1.clone()
            for _ in range(self.p+2):
                zz, _ = self.step(z0, A, b); z0 = z0-(zz-z1)
            z = z0; _, ks = self.step(z, A, b); R += ks
        return torch.stack(R, 1)


class HistBayes:
    """Free leading-error selector. Per step: posterior over elementary differentials up to order p from the
    stage values of the last W steps, prior N(0, (|f| w^{|tau|-1})^2) for orders >= 5 (flat below), w = local
    frequency estimated from the data; choose the box tableau minimising E|LTE(c)|^2 under the posterior.
    Falls back to `init` for the first W steps."""
    def __init__(self, W=4, p=7, box=BOX, n=12, init=(0.2996, 0.5553), prior=None, omega_mult=1.0, explore=0.0, thompson=False, seed=0, kappa=0.0):
        self.W, self.ts = W, TreeSys(p); g = grid(box, n); self.grid = g
        self.E = err_coeffs_bs(g[:, 0], g[:, 1])                    # (G, 9)
        assert prior is None or p == 6
        self.init = T(init); self.prior = prior; self.om = omega_mult; self.explore = explore
        self.kappa = kappa; self.thompson = thompson; self.gen = torch.Generator().manual_seed(seed)
        self.reset()

    def reset(self): self.n = 0; self.hist = []; self.gen.manual_seed(0)

    @torch.no_grad()
    def posterior(self, V, tabs, h, fnorm, c2=None):
        """(c2 given: V's second row is k2 = f(y + c2 h k1) of the current step.) Eliminate orders <= 4 exactly (null space of their coefficient rows), then a Gaussian posterior for
        orders 5..p: prior std |f| w^{|tau|-1}, noise = round-off eps |V| / h^4. Returns order-5 mean, cov, w."""
        R = self.ts.rows(tabs); o = self.ts.ord
        if c2 is not None:
            z = torch.zeros(R.shape[0], R.shape[2]); r2 = self.ts.f(z+c2[:, None]*self.ts.f(z))
            R = torch.cat([R[:, :1], r2[:, None], R[:, 1:]], 1)
        B, K, N = R.shape
        lo, hi = o <= 4, o >= 5
        good = torch.isfinite(V).all(-1).all(-1) & torch.isfinite(R).all(-1).all(-1) & (fnorm > 0)
        V = torch.where(good[:, None, None], V, torch.ones_like(V)); fnorm = torch.where(good, fnorm, torch.ones_like(fnorm))
        R = torch.where(good[:, None, None], R, self.ts.rows([(RK4A.expand(B, 4, 4)*0+torch.eye(4).roll(-1, 0)*0.5, RK4B.expand(B, 4))]*len(tabs)) if False else R)
        Rlo = R[..., lo]
        # frequency w from a plain least-squares fit of the low orders (well determined)
        Xlo = Rlo*h[:, None, None]**(o[lo]-1)
        blo = torch.linalg.lstsq(Xlo, V).solution                       # (B, 8, d)
        g2 = blo[:, (o[lo] == 2)].flatten(1).norm(dim=-1)/fnorm
        g3 = blo[:, (o[lo] == 3)].flatten(1).norm(dim=-1)/fnorm
        g4 = blo[:, (o[lo] == 4)].flatten(1).norm(dim=-1)/fnorm
        w = self.om*torch.stack([g2, g3.sqrt(), g4**(1/3)], -1).max(-1).values.clamp_min(1e-3)
        # null space of Rlo^T
        U_, S_, _ = torch.linalg.svd(Rlo, full_matrices=True)            # U_: (B, K, K)
        Nb = U_[:, :, lo.sum():]                                         # (B, K, K-8)
        Vt = Nb.transpose(1, 2)@V/h[:, None, None]**4                    # (B, K-8, d)
        Ahi = Nb.transpose(1, 2)@(R[..., hi]*h[:, None, None]**(o[hi]-5))  # (B, K-8, Nhi)
        oh = o[hi]
        scale = fnorm[:, None]*w[:, None]**(oh[None]-1)                    # (B, Nhi)
        L = self.prior.L if self.prior is not None else torch.eye(len(oh))
        SL = scale[:, :, None]*L[None]                                     # (B, Nhi, Nhi): beta = SL z, z ~ N(0, I)
        AS = Ahi@SL
        noise2 = (1e-15*V.flatten(1).norm(dim=-1)/h**4)**2
        noise2 = noise2+(self.kappa*fnorm*w**4*(h*w)**2)**2          # unmodelled order >= 7 truncation
        Km = AS@AS.transpose(1, 2)+noise2[:, None, None]*torch.eye(AS.shape[1])
        Km = Km+1e-12*torch.diagonal(Km, dim1=1, dim2=2).mean(-1).clamp_min(1e-300)[:, None, None]*torch.eye(AS.shape[1])
        Km = torch.where(good[:, None, None], Km, torch.eye(AS.shape[1]).expand_as(Km))
        mu = torch.zeros(B, len(oh), V.shape[-1])
        if self.prior is not None and getattr(self.prior, 'conditional', False):
            # normalised low-order estimates of the trees the prior conditions on (all trees of those orders)
            olo = o[lo]; sel = torch.cat([torch.nonzero(olo == q)[:, 0] for q in self.prior.cond_orders.unique().tolist()])
            sel = torch.cat([torch.nonzero(olo == q)[:, 0] for q in sorted(set(self.prior.cond_orders.tolist()))])
            gl = blo[:, sel]/(fnorm[:, None, None]*w[:, None, None]**(olo[sel][None, :, None]-1))
            mu = scale[..., None]*torch.einsum('hl,bld->bhd', self.prior.Mcond, gl)
            Vt = Vt-Ahi@mu
        Z = torch.linalg.solve(Km, Vt); mean = mu+SL@(AS.transpose(1, 2)@Z)
        Y = torch.linalg.solve(Km, AS)
        cov = SL@(torch.eye(len(oh))-AS.transpose(1, 2)@Y)@SL.transpose(1, 2)
        m5 = oh == 5
        return mean[:, m5], cov[:, m5][:, :, m5], w

    @torch.no_grad()
    def __call__(self, rhs, t, y, h):
        B = len(y); k1 = rhs(t, y)
        if self.n >= self.W:
            V = torch.cat([k1[:, None]]+[K for _, _, K in self.hist[:self.W]], 1)
            V = torch.cat([torch.ones(V.shape[:-1]+(1,)), V], -1)
            fn = V[:, 0].norm(dim=-1)
            G5, cov, w = self.posterior(V, [(A, b) for A, b, _ in self.hist[:self.W]], h, fn)
            G5 = G5[..., 1:]; dd = G5.shape[-1]
            if self.thompson:                                       # sample from the posterior, act greedily on the sample
                ev, Q = torch.linalg.eigh(0.5*(cov+cov.transpose(1, 2))); Lc = Q*ev.clamp_min(0).sqrt()[:, None, :]
                G5s = G5+Lc@torch.randn(G5.shape, generator=self.gen)
                L = torch.einsum('gk,bkd->bgd', self.E, G5s).pow(2).sum(-1)
            else:
                L = torch.einsum('gk,bkd->bgd', self.E, G5).pow(2).sum(-1)+dd*torch.einsum('gk,bkl,gl->bg', self.E, cov, self.E)
            L = torch.where(torch.isfinite(L), L, torch.full_like(L, float('inf')))
            c = self.grid[L.argmin(-1)]
            bad = ~torch.isfinite(L).any(-1); c[bad] = self.init
        else:
            c = self.init.expand(B, 2).clone()
        A, b = kutta(c[:, 0], c[:, 1])
        y1, K = step_keep(rhs, t, y, h, A, b)
        self.hist.insert(0, (A, b, K)); self.hist = self.hist[:self.W]; self.n += 1
        return y1, c


class Diag(HistBayes):
    """HistBayes that also records estimate error and selection regret against exact derivatives."""
    def reset(self): super().reset(); self.log = []

    @torch.no_grad()
    def __call__(self, rhs, t, y, h):
        if self.n >= self.W:
            V = torch.cat([rhs(t, y)[:, None]]+[K for _, _, K in self.hist[:self.W]], 1)
            V = torch.cat([torch.ones(V.shape[:-1]+(1,)), V], -1); fn = V[:, 0].norm(dim=-1)
            G5, cov, w = self.posterior(V, [(A, b) for A, b, _ in self.hist[:self.W]], h, fn); G5 = G5[..., 1:]
            Gx = (ed_exact(rhs, t, y, TS)/SIG[None, :, None])[:, O5i]
            Lx = torch.einsum('gk,bkd->bgd', self.E, Gx).norm(dim=-1)
            Le = torch.einsum('gk,bkd->bgd', self.E, G5).pow(2).sum(-1)+G5.shape[-1]*torch.einsum('gk,bkl,gl->bg', self.E, cov, self.E)
            reg = Lx.gather(1, Le.argmin(1, keepdim=True))[:, 0]/Lx.min(1).values
            rel = (torch.einsum('gk,bkd->bgd', self.E, G5-Gx).norm(dim=-1)/Lx.max(1, keepdim=True).values).mean(-1)
            wx = (Gx.flatten(1).norm(dim=-1)/fn)**0.25
            self.log.append((h.clone(), reg, rel, w, wx))
        return super().__call__(rhs, t, y, h)


def diagnose(steps=16):
    task = long_task(steps=steps, n=24)
    for W, p in ((4, 6), (5, 7)):
        m = Diag(W=W, p=p); geo(task, m)
        h = torch.cat([x[0] for x in m.log]); reg = torch.cat([x[1] for x in m.log]); rel = torch.cat([x[2] for x in m.log])
        w = torch.cat([x[3] for x in m.log]); wx = torch.cat([x[4] for x in m.log])
        for hv in WIDE:
            k = (h-hv).abs() < 1e-9
            print(f'W={W} p={p} h={hv}: LTE-estimate rel err median {rel[k].median():.2e}, regret geo '
                  f'{torch.exp(torch.log(reg[k]).mean()):.3f}, omega est/true-ish median {(w[k]/wx[k]).median():.2f}')


class LearnedPrior:
    """Prior covariance of normalised elementary differentials G_tau / (|f| w^{|tau|-1}), orders 5..p (p = 6),
    pooled over components and states of the training families. Low capacity: one (29 x 29) matrix."""
    def __init__(self, fams, seeds=(501, 502, 503), n=96, steps=6, shrink=0.1, conditional=False, cond_orders=(2, 3, 4)):
        self.conditional = conditional
        lo_min = min(cond_orders) if conditional else 5
        ts = [t for t in _up(6) if (order(t) >= 5 or (conditional and order(t) in cond_orders))]
        ol = T([order(t) for t in ts], dtype=torch.float64); self.ol = ol
        lo_ts = [t for t in _up(4)]; olo = T([order(t) for t in lo_ts], dtype=torch.float64)
        Gs = []
        for sd in seeds:
            d = Suite(sd, n, fams, hs=WIDE); y, t = d.y0, d.t0
            for k in range(steps):                         # states along trajectories
                ok = torch.isfinite(y).all(-1)
                if ok.all():
                    f = d.rhs(t, y); fn = torch.cat([torch.ones_like(t)[:, None], f], -1).norm(dim=-1)
                    Glo = ed_exact(d.rhs, t, y, lo_ts)/T([sigma(x) for x in lo_ts])[None, :, None]
                    g = lambda m: Glo[:, olo == m].flatten(1).norm(dim=-1)/fn
                    w = torch.stack([g(2), g(3).sqrt(), g(4)**(1/3)], -1).max(-1).values.clamp_min(1e-3)
                    G = ed_exact(d.rhs, t, y, ts)/T([sigma(x) for x in ts])[None, :, None]
                    Gn = G/(fn[:, None, None]*w[:, None, None]**(ol[None, :, None]-1))
                    Gs.append(Gn[torch.isfinite(Gn).all(-1).all(-1)])
                y, _ = chart(0.2996, 0.5553)(d.rhs, t, y, d.h); t = t+d.h
        G = torch.cat(Gs)                                   # (M, 29, d)
        S = torch.einsum('mkd,mld->kl', G, G)/(G.shape[0]*G.shape[2])
        S = (1-shrink)*S+shrink*torch.diag(torch.diagonal(S))
        self.Sigma = S
        if conditional:
            l, hh = ol < 5, ol >= 5
            Sll, Shl, Shh = S[l][:, l], S[hh][:, l], S[hh][:, hh]
            self.Mcond = Shl@torch.linalg.inv(Sll)                         # E[hi | lo] = Mcond lo (normalised)
            Sc = Shh-self.Mcond@Shl.T; self.cond_mask = l; self.cond_orders = ol[l]
            self.L = torch.linalg.cholesky(Sc+1e-10*torch.eye(len(Sc))*torch.diagonal(Sc).mean())
        else:
            self.L = torch.linalg.cholesky(S+1e-10*torch.eye(len(S))*torch.diagonal(S).mean())


def lofo_free(steps=32, folds=range(8)):
    out = {}
    for k in folds:
        t0 = time.time(); keep = [j for j in range(8) if j != k]
        task = long_task(seed=300, n=64, steps=steps, fams=[k])
        prior = LearnedPrior(keep)
        methods = {'Ralston': chart(0.4, 0.45573725), 'best constant (box)': chart(0.2996, 0.5553),
                   'selector exact, every step': Refresh(1),
                   'free, isotropic prior': HistBayes(W=4, p=6),
                   'free, learned prior (held-out family)': HistBayes(W=4, p=6, prior=prior)}
        r = {name: geo(task, m) for name, m in methods.items()}
        out[FAMS[k]] = r
        print(FAMS[k], f'({time.time()-t0:.0f}s) ', '  '.join(f'{n}: {v["geo"]:.3f}' for n, v in r.items()), flush=True)
        json.dump(out, open(OUT/f'rk_history_lofo_{steps}.json', 'w'), indent=1)
    names = list(next(iter(out.values())).keys())
    print('geometric mean over held-out families:')
    for n in names:
        print(f'  {n:40s} {np.exp(np.mean([np.log(out[f][n]["geo"]) for f in out])):.3f}')


def lofo_variants(steps=32, folds=range(8)):
    out = {}; full = LearnedPrior(list(range(8)))
    for k in folds:
        t0 = time.time(); keep = [j for j in range(8) if j != k]
        task = long_task(seed=300, n=64, steps=steps, fams=[k]); prior = LearnedPrior(keep)
        methods = {'learned prior W4': HistBayes(W=4, p=6, prior=prior),
                   'learned prior W5': HistBayes(W=5, p=6, prior=prior),
                   'learned prior W4 + Thompson': HistBayes(W=4, p=6, prior=prior, thompson=True),
                   'learned prior W5 + Thompson': HistBayes(W=5, p=6, prior=prior, thompson=True),
                   'prior fit on all 8 (not held out)': HistBayes(W=4, p=6, prior=full)}
        r = {name: geo(task, m) for name, m in methods.items()}; out[FAMS[k]] = r
        print(FAMS[k], f'({time.time()-t0:.0f}s) ', '  '.join(f'{n}: {v["geo"]:.3f}' for n, v in r.items()), flush=True)
        json.dump(out, open(OUT/f'rk_history_lofo_variants_{steps}.json', 'w'), indent=1)
    print('geometric mean over held-out families:')
    for n in next(iter(out.values())):
        print(f'  {n:40s} {np.exp(np.mean([np.log(out[f][n]["geo"]) for f in out])):.3f}')


def tune(steps=32, seed=310):
    task = long_task(seed=seed, n=48, steps=steps); full = LearnedPrior(list(range(8)), seeds=(601, 602, 603))
    for kappa in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0):
        r = geo(task, HistBayes(W=4, p=6, prior=full, kappa=kappa))
        print(f"kappa={kappa:5}: geo {r['geo']:.3f}  per-h " + ' '.join(f'{v:.2f}' for v in r['per_h'].values()), flush=True)
    for kappa in (0.0, 3.0):
        r = geo(task, HistBayes(W=5, p=6, prior=full, kappa=kappa))
        print(f"W=5 kappa={kappa:5}: geo {r['geo']:.3f}  per-h " + ' '.join(f'{v:.2f}' for v in r['per_h'].values()), flush=True)
    r = geo(task, Refresh(1)); print(f"exact selector: geo {r['geo']:.3f}  per-h " + ' '.join(f'{v:.2f}' for v in r['per_h'].values()))


def lofo_networks(steps=32, folds=range(8), seeds=(0, 1)):
    """Baselines in the same protocol: the earlier networks (trained as before on 4-step log-loss rollouts of the
    7 training families) evaluated on the 32-step held-out task."""
    from rk_adaptive import Adaptive, train, box_optimum
    from rk_adaptive_features import HistAdaptive, RLog
    out = {}
    for k in folds:
        t0 = time.time(); keep = [j for j in range(8) if j != k]
        tr, va = RLog(Suite(100, 384, keep, hs=WIDE)), RLog(Suite(200, 192, keep, hs=WIDE))
        task = long_task(seed=300, n=64, steps=steps, fams=[k]); init = box_optimum(BOX, tr)
        r = {'constant (fit on 7 families)': geo(task, chart(*init))}
        for s in seeds:
            for name, mk in (('network, scale-free features', lambda: Adaptive(BOX, init, feats='scalefree', seed=s)),
                             ('network, history features', lambda: HistAdaptive(BOX, init, seed=s))):
                m = mk(); train(m, tr, va); r[f'{name} s{s}'] = geo(task, m)
        out[FAMS[k]] = r
        print(FAMS[k], f'({time.time()-t0:.0f}s) ', '  '.join(f'{n}: {v["geo"]:.3f}' for n, v in r.items()), flush=True)
        json.dump(out, open(OUT/f'rk_history_lofo_networks_{steps}.json', 'w'), indent=1)
    print('geometric mean over held-out families:')
    for n in next(iter(out.values())):
        print(f'  {n:40s} {np.exp(np.mean([np.log(out[f][n]["geo"]) for f in out])):.3f}')


@torch.no_grad()
def convergence(ns=(20, 40, 80, 160, 320)):
    full = LearnedPrior(list(range(8)), seeds=(601, 602, 603)); out = {}
    for k in range(8):
        d = Suite(900, 16, [k], fixed_h=1.0)
        yref = d.reference(d.t0, d.y0, torch.ones_like(d.t0), nsub=8192)
        errs = {}
        for name, mk in (('free', lambda: HistBayes(W=4, p=6, prior=full)), ('exact', lambda: Refresh(1)),
                         ('const', lambda: chart(0.2996, 0.5553))):
            e = []
            for n in ns:
                m = mk(); y = d.y0; h = torch.full_like(d.t0, 1/n)
                if hasattr(m, 'reset'): m.reset()
                for i in range(n): y, _ = m(d.rhs, d.t0+i*h, y, h)
                e.append((y-yref).norm(dim=-1).max().item())
            errs[name] = e
        sl = {nm: float(np.polyfit(np.log(1/np.array(ns[-3:])), np.log(np.array(v[-3:])), 1)[0]) for nm, v in errs.items()}
        out[FAMS[k]] = dict(errs=errs, slope=sl)
        print(FAMS[k], {nm: round(v, 2) for nm, v in sl.items()}, ' errors at h=1/320:', {nm: f'{v[-1]:.1e}' for nm, v in errs.items()}, flush=True)
    json.dump(out, open(OUT/'rk_history_convergence.json', 'w'), indent=1)


def seeds_main(seeds=(301, 302, 303), steps=32):
    out = {}
    for sd in seeds:
        res = {}
        for k in range(8):
            keep = [j for j in range(8) if j != k]; task = long_task(seed=sd, n=48, steps=steps, fams=[k])
            prior = LearnedPrior(keep)
            ms = {'Ralston': chart(0.4, 0.45573725), 'best constant (box)': chart(0.2996, 0.5553), 'exact selector': Refresh(1),
                  'free, isotropic': HistBayes(W=4, p=6), 'free, learned prior': HistBayes(W=4, p=6, prior=prior)}
            res[FAMS[k]] = {n: geo(task, m)['geo'] for n, m in ms.items()}
        out[sd] = {n: float(np.exp(np.mean([np.log(res[f][n]) for f in res]))) for n in next(iter(res.values()))}
        out[f'{sd} families'] = res
        print(sd, {n: round(v, 3) for n, v in out[sd].items()}, flush=True)
    json.dump(out, open(OUT/'rk_history_seeds.json', 'w'), indent=1)


class HistBayesSeq(HistBayes):
    """Choose c2 from the history, evaluate k2 (needed anyway), add it as data, then choose c3."""
    @torch.no_grad()
    def __call__(self, rhs, t, y, h):
        if self.n < self.W: return super().__call__(rhs, t, y, h)
        B = len(y); k1 = rhs(t, y); n2 = len(set(self.grid[:, 0].tolist()))
        V = torch.cat([k1[:, None]]+[K for _, _, K in self.hist[:self.W]], 1)
        V = torch.cat([torch.ones(V.shape[:-1]+(1,)), V], -1); fn = V[:, 0].norm(dim=-1)
        tabs = [(A, b) for A, b, _ in self.hist[:self.W]]
        def objective(G5, cov):
            G5 = G5[..., 1:]
            L = torch.einsum('gk,bkd->bgd', self.E, G5).pow(2).sum(-1)+G5.shape[-1]*torch.einsum('gk,bkl,gl->bg', self.E, cov, self.E)
            return torch.where(torch.isfinite(L), L, torch.full_like(L, float('inf')))
        G5, cov, _ = self.posterior(V, tabs, h, fn); L = objective(G5, cov).view(B, n2, -1)
        i2 = L.min(-1).values.argmin(-1); c2 = self.grid.view(n2, -1, 2)[i2, 0, 0]
        k2 = rhs(t+c2*h, y+(c2*h)[:, None]*k1)
        V2 = torch.cat([V[:, :1], torch.cat([torch.ones(B, 1), k2], -1)[:, None], V[:, 1:]], 1)
        G5, cov, _ = self.posterior(V2, tabs, h, fn, c2=c2); L = objective(G5, cov).view(B, n2, -1)
        i3 = L[torch.arange(B), i2].argmin(-1); c = self.grid.view(n2, -1, 2)[i2, i3]
        A, b = kutta(c[:, 0], c[:, 1]); y1, K = step_keep(rhs, t, y, h, A, b)
        self.hist.insert(0, (A, b, K)); self.hist = self.hist[:self.W]; self.n += 1
        return y1, c


def lofo_seq(steps=32, folds=range(8)):
    out = {}
    for k in folds:
        keep = [j for j in range(8) if j != k]; task = long_task(seed=300, n=64, steps=steps, fams=[k]); prior = LearnedPrior(keep)
        r = {'learned prior W4': geo(task, HistBayes(W=4, p=6, prior=prior)),
             'learned prior W4, c3 after k2': geo(task, HistBayesSeq(W=4, p=6, prior=prior)),
             'isotropic W4, c3 after k2': geo(task, HistBayesSeq(W=4, p=6))}
        out[FAMS[k]] = r; print(FAMS[k], '  '.join(f'{n}: {v["geo"]:.3f}' for n, v in r.items()), flush=True)
    json.dump(out, open(OUT/f'rk_history_lofo_seq_{steps}.json', 'w'), indent=1)
    for n in next(iter(out.values())):
        print(f'  {n:40s} {np.exp(np.mean([np.log(out[f][n]["geo"]) for f in out])):.3f}')


def lofo_cond(steps=32, folds=range(8)):
    out = {}
    for k in folds:
        keep = [j for j in range(8) if j != k]; task = long_task(seed=300, n=64, steps=steps, fams=[k])
        r = {'learned prior W4': geo(task, HistBayes(W=4, p=6, prior=LearnedPrior(keep))),
             'conditional prior (orders 2-4)': geo(task, HistBayes(W=4, p=6, prior=LearnedPrior(keep, conditional=True))),
             'conditional prior (orders 2-3)': geo(task, HistBayes(W=4, p=6, prior=LearnedPrior(keep, conditional=True, cond_orders=(2, 3))))}
        out[FAMS[k]] = r; print(FAMS[k], '  '.join(f'{n}: {v["geo"]:.3f}' for n, v in r.items()), flush=True)
    json.dump(out, open(OUT/f'rk_history_lofo_cond_{steps}.json', 'w'), indent=1)
    for n in next(iter(out.values())):
        print(f'  {n:40s} {np.exp(np.mean([np.log(out[f][n]["geo"]) for f in out])):.3f}')


def evaluate_free(steps=32):
    task = long_task(steps=steps); out = {}
    print(f'{len(task.data.kind)} instances, {steps} steps', flush=True)
    methods = {'best constant (box)': chart(0.2996, 0.5553), 'selector exact, every step': Refresh(1)}
    for W in (4, 5, 6):
        for p in (6, 7):
            methods[f'free W={W} p={p}'] = HistBayes(W=W, p=p)
    for name, m in methods.items():
        t0 = time.time(); r = geo(task, m); out[name] = r
        print(f"{name:32s} geo {r['geo']:.3f}  per-h " + ' '.join(f'{v:.2f}' for v in r['per_h'].values())
              + f"  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(OUT/f'rk_history_free_{steps}.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'accuracy': accuracy()
    if sys.argv[1] == 'lofo': lofo_free()
    if sys.argv[1] == 'variants': lofo_variants()
    if sys.argv[1] == 'tune': tune()
    if sys.argv[1] == 'networks': lofo_networks()
    if sys.argv[1] == 'conv': convergence()
    if sys.argv[1] == 'seq': lofo_seq()
    if sys.argv[1] == 'cond': lofo_cond()
    if sys.argv[1] == 'seeds': seeds_main()
    if sys.argv[1] == 'diag': diagnose()
    if sys.argv[1] == 'free': evaluate_free(int(sys.argv[2]) if len(sys.argv) > 2 else 32)
    if sys.argv[1] == 'refresh': evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 32)

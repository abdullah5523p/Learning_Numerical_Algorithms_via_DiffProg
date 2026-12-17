"""Which order-5 information is available for free from past stage values?

Any quantity an explicit RK integrator computes (stage derivatives k_i of past steps, past solution points) is a
B-series around the current point y_n, with universal coefficients: k = sum_tau h^{|tau|-1} c(tau) F_tau / sigma(tau).
We read those coefficients off the *tree system*
    z_tau' = prod_{children c of tau} z_c       (z_leaf' = 1),  started so that the current point is z = 0,
whose solution components are exactly the B-series coefficients (z_tau = h^{|tau|} a(tau)); with h = 1 the
components ARE the coefficients. A combination sum_k w_k v_k equals h^4 sum_{|tau|=5} u_tau F_tau/sigma + O(h^5)
iff it cancels every tree of order <= 4; the reachable u form the subspace U. The selector needs
LTE(c) = sum e_tau(c) F_tau/sigma for c in the box, i.e. the span E of {e(c)}; it is free iff E is inside U.

Usage: python rk_history_info.py
"""
import numpy as np
import torch
from bseries import up_to, order, phi, gamma, sigma

torch.set_default_dtype(torch.float64)
TS = up_to(5)                                 # 17 trees
IDX = {t: i for i, t in enumerate(TS)}
LOW = [i for i, t in enumerate(TS) if order(t) <= 4]
O5 = [i for i, t in enumerate(TS) if order(t) == 5]


def f_tree(z):
    """Tree system right-hand side, z: (..., 17)."""
    out = []
    for t in TS:
        v = torch.ones(z.shape[:-1])
        for c in t: v = v*z[..., IDX[c]]
        out.append(v)
    return torch.stack(out, -1)


def step(z, A, b, h=1.0):
    ks = []
    for i in range(len(b)):
        zi = z+h*sum(A[i, j]*ks[j] for j in range(i)) if i else z
        ks.append(f_tree(zi))
    return z+h*sum(b[i]*ks[i] for i in range(len(b))), ks


def inverse_step(z1, A, b, h=1.0):
    """z0 with step(z0) = z1; exact after a few sweeps (the map is triangular in tree order)."""
    z0 = z1.clone()
    for _ in range(12):
        zz, _ = step(z0, A, b, h); z0 = z0-(zz-z1)
    return z0


def history_vectors(tabs, h=1.0):
    """Coefficient vectors (rows over 17 trees) of: k1 at the current point, and all stages of the previous
    len(tabs) steps (tabs[0] = most recent), expressed around the current point z = 0."""
    rows = {'k1(n)': f_tree(torch.zeros(len(TS)))}
    z = torch.zeros(len(TS))
    for j, (A, b) in enumerate(tabs):
        z = inverse_step(z, A, b, h)               # y_{n-j-1}
        _, ks = step(z, A, b, h)
        for i, k in enumerate(ks): rows[f'k{i+1}(n-{j+1})'] = k
    return rows


def reachable(rows, names):
    C = torch.stack([rows[n] for n in names])      # (K, 17)
    Cl, C5 = C[:, LOW].numpy(), C[:, O5].numpy()
    # null space of Cl^T (w with Cl^T w = 0)
    u, s, vt = np.linalg.svd(Cl.T)
    r = (s > 1e-10*s[0]).sum(); N = vt[r:].T            # (K, K-r)
    U = C5.T@N                                          # (9, K-r)
    if U.size == 0: return np.zeros((9, 0)), 0
    su = np.linalg.svd(U, compute_uv=False)
    return U, int((su > 1e-9*max(su[0], 1e-300)).sum())


def err_span(box=((0.08, 0.42), (0.47, 0.72)), n=15):
    from rk_order4 import kutta
    g = [(a, c) for a in np.linspace(*box[0], n) for c in np.linspace(*box[1], n)]
    E = []
    for c2, c3 in g:
        A, b = kutta(torch.tensor([c2]), torch.tensor([c3])); A, b = A[0], b[0]
        E.append([(phi(TS[i], A, b)-1/gamma(TS[i])).item() for i in O5])   # coefficient of F/sigma
    E = np.array(E); s = np.linalg.svd(E, compute_uv=False)
    return E, s


if __name__ == '__main__':
    from rk_order4 import kutta
    # sanity: exact flow z_tau(1) = 1/gamma, RK4 step = Phi
    RK4A = torch.tensor([[0, 0, 0, 0], [.5, 0, 0, 0], [0, .5, 0, 0], [0, 0, 1, 0.]]); RK4B = torch.tensor([1/6, 1/3, 1/3, 1/6])
    z1, _ = step(torch.zeros(len(TS)), RK4A, RK4B)
    print('max |RK4 step - Phi| on tree system:', max(abs(z1[i].item()-phi(t, RK4A, RK4B).item()) for i, t in enumerate(TS)))
    E, s = err_span()
    print('span of leading-error vectors e(c) over the box: singular values', np.round(s/s[0], 6))
    dimE = int((s > 1e-9*s[0]).sum()); print('dim E =', dimE)
    A0, b0 = kutta(torch.tensor([0.2996]), torch.tensor([0.5553])); A0, b0 = A0[0], b0[0]
    for m in range(1, 7):
        rows = history_vectors([(A0, b0)]*m)
        names = list(rows)
        U, dimU = reachable(rows, names)
        # is E inside U?  project E rows onto span(U)
        if dimU:
            Q, _ = np.linalg.qr(U); Q = Q[:, :dimU]
            resid = np.linalg.norm(E.T-Q@(Q.T@E.T))/np.linalg.norm(E)
        else: resid = 1.0
        print(f'{m} previous steps: {len(names)} vectors, dim U (order-5 functionals obtainable) = {dimU}/9, '
              f'fraction of E outside U = {resid:.3f}')

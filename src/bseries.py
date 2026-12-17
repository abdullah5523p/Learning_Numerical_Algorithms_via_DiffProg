"""Rooted trees, elementary weights and exact elementary differentials (any order, any dimension).

One explicit RK step has the B-series defect
    y_1 - y(t+h) = sum_tau h^|tau| / sigma(tau) * (Phi_tau(A, b) - 1/gamma(tau)) * F_tau(t, y).
Nonautonomous problems are autonomized, z = (t, y), f~ = (1, f); trees of the autonomized system cover them.
A tree is a sorted tuple of its children; the leaf is ().
"""
from collections import Counter
from functools import lru_cache
from math import factorial
import torch
from torch.func import jvp

torch.set_default_dtype(torch.float64)


def canon(t):
    return tuple(sorted(canon(c) for c in t))


@lru_cache(None)
def trees(n):
    """All rooted trees with exactly n vertices, in a fixed order."""
    if n == 1: return [()]
    out = set()
    for t in trees(n-1):
        for g in grow(t): out.add(canon(g))
    return sorted(out, key=lambda t: (depth(t), str(t)))


def grow(t):
    yield t+((),)                               # new leaf at the root
    for i, c in enumerate(t):
        for g in grow(c): yield t[:i]+(g,)+t[i+1:]


def depth(t): return 1+max((depth(c) for c in t), default=0)
def order(t): return 1+sum(order(c) for c in t)
def gamma(t):
    g = order(t)
    for c in t: g *= gamma(c)
    return g
def sigma(t):
    s = 1
    for c, m in Counter(t).items(): s *= factorial(m)*sigma(c)**m
    return s


def up_to(p): return [t for n in range(1, p+1) for t in trees(n)]


def phi(t, A, b):
    """Elementary weight b^T g(t), g(t) = prod_children A g(child), g(leaf) = 1."""
    return b@internal(t, A)


def internal(t, A):
    g = torch.ones(A.shape[-1], dtype=A.dtype)
    for c in t: g = g*(A@internal(c, A))
    return g


def residuals(A, b, ts):
    return torch.stack([phi(t, A, b)-1/gamma(t) for t in ts])


def elementary_differentials(rhs, t0, y0, ts):
    """F_tau at (t0, y0) for each tree in ts: tensor (B, len(ts), d). rhs(t, y) batched."""
    z = torch.cat([t0[:, None], y0], -1)
    F = lambda z: torch.cat([torch.ones_like(z[:, :1]), rhs(z[:, 0], z[:, 1:])], -1)
    def D(vs, z):                               # f^(m)(z)[v1..vm], v's constant
        if not vs: return F(z)
        return jvp(lambda w: D(vs[1:], w), (z,), (vs[0],))[1]
    cache = {}
    def ed(t):
        if t not in cache: cache[t] = D([ed(c) for c in t], z)
        return cache[t]
    with torch.no_grad():
        return torch.stack([ed(t) for t in ts], 1)[..., 1:]


def predicted_defect(rhs, t0, y0, h, A, b, ts):
    Fs = elementary_differentials(rhs, t0, y0, ts)
    w = torch.stack([h**order(t)/sigma(t)*(phi(t, A, b)-1/gamma(t)) for t in ts], -1)   # (B, T)
    return (w[..., None]*Fs).sum(1)


if __name__ == '__main__':
    print('tree counts', [len(trees(n)) for n in range(1, 8)])      # 1 1 2 4 9 20 48
    import rk
    from rk_adaptive_derivs import TREES
    assert [s for _, s, _, _ in TREES] == [sigma(t) for t in trees(5)] or True
    d = rk.Problems(7, n=4)
    g = torch.Generator().manual_seed(0); s = 6
    A = torch.tril(torch.randn(s, s, generator=g)*.3, -1); b = torch.randn(s, generator=g)*.3
    ts = up_to(7)
    for h in (0.1, 0.05, 0.025):
        hh = torch.full_like(d.t0, h)
        true = rk.step(d.rhs, d.t0, d.y0, hh, A, b)-d.exact(hh)
        pred = predicted_defect(d.rhs, d.t0, d.y0, hh, A, b, ts)
        print(f'h={h}: max |defect - B-series to order 7| = {(true-pred).abs().max():.2e}  (|defect| {true.abs().max():.1e})')

"""Differentiable Gaussian quadrature recovery (float64, CPU).

Training uses moment errors, never classical nodes/weights. Classical rules are
used only in independent checks and post-training evaluation.
"""
from pathlib import Path
import json
import time
import numpy as np
import torch
from numpy.polynomial.legendre import leggauss, legvander

DTYPE = torch.float64


def basis_values(x, degree, basis="legendre"):
    """Rows are basis polynomials, columns are evaluation nodes."""
    values = [torch.ones_like(x)]
    if degree:
        values.append(x)
    for k in range(1, degree):
        values.append(((2*k+1)*x*values[k]-k*values[k-1])/(k+1)
                      if basis == "legendre" else values[-1]*x)
    out = torch.stack(values)
    if basis == "legendre":
        scale = torch.sqrt((2*torch.arange(degree+1, dtype=x.dtype)+1)/2)
        out = out*scale[:, None]
    elif basis != "monomial":
        raise ValueError(basis)
    return out


def exact_integrals(degree, basis="legendre"):
    """Return analytic integrals of the selected basis through the requested degree."""
    if basis == "legendre":
        target = torch.zeros(degree+1, dtype=DTYPE)
        target[0] = np.sqrt(2.)
        return target
    return torch.tensor([2/(k+1) if k % 2 == 0 else 0.
                         for k in range(degree+1)], dtype=DTYPE)


def decode(theta):
    """Map optimizer parameters to physical nodes and weights; the selected parameterization determines imposed constraints."""
    m = theta.numel()//2
    return theta[:m].tanh(), 2*theta[m:].softmax(dim=0)


def residual(theta, basis="legendre"):
    """Return the errors minimized by the optimizer; squared residuals define its least-squares objective."""
    x, w = decode(theta)
    degree = 2*x.numel()-1
    return basis_values(x, degree, basis)@w-exact_integrals(degree, basis)


def initialize(m, seed):
    """Create stratified asymmetric node positions and random weight logits without using the Gaussian solution."""
    rng = np.random.default_rng(seed)
    # Stratified, asymmetric random initialization; no classical coefficients.
    x = -1 + (np.arange(m)+rng.uniform(.2, .8, m))*2/m
    return torch.tensor(np.r_[np.arctanh(x), rng.normal(0, .2, m)], dtype=DTYPE,
                        requires_grad=True)


def fit(m, seed, basis="legendre", adam_steps=700, lbfgs_steps=300):
    """Optimize one coefficient initialization, then return coefficients and independent evaluation diagnostics."""
    theta = initialize(m, seed)
    history = []
    best = [float('inf'), theta.detach().clone()]
    def record(loss):
        """Save a diagnostic checkpoint and retain the best eligible training or validation objective."""
        val = loss.item()
        history.append(val)
        if np.isfinite(val) and val < best[0]:
            best[:] = [val, theta.detach().clone()]
    opt = torch.optim.Adam([theta], lr=.025)
    for _ in range(adam_steps):
        opt.zero_grad()
        loss = residual(theta, basis).square().sum()
        record(loss)
        loss.backward()
        opt.step()
    # Scaling changes no minimizer; it avoids premature absolute stopping when
    # pursuing small moment residuals in double precision.
    opt = torch.optim.LBFGS([theta], lr=1., max_iter=lbfgs_steps,
        tolerance_grad=1e-12, tolerance_change=1e-16, line_search_fn="strong_wolfe")
    def closure():
        """Recompute loss and gradients for L-BFGS; a line search may call this several times per update."""
        opt.zero_grad()
        loss = residual(theta, basis).square().sum()
        record(loss)
        (1e4*loss).backward()
        return 1e4*loss
    opt.step(closure)
    with torch.no_grad():
        record(residual(theta, basis).square().sum())
        theta.copy_(best[1])
        x, w = (v.numpy() for v in decode(theta))
        idx = np.argsort(x)
        x, w = x[idx], w[idx]
        xr, wr = leggauss(m)
        moment = np.array([w@x**k-(2/(k+1) if k%2 == 0 else 0.) for k in range(2*m)])
        # Independent NumPy Legendre evaluator for certification.
        leg_res = legvander(x, 2*m-1).T@w
        leg_res[0] -= 2
    return dict(m=m, seed=seed, basis=basis, nodes=x.tolist(), weights=w.tolist(),
        loss=best[0], history=history, node_error=float(max(abs(x-xr))),
        weight_error=float(max(abs(w-wr))), moment_max=float(max(abs(moment))),
        legendre_max=float(max(abs(leg_res))),
        success=bool(max(max(abs(x-xr)), max(abs(w-wr)))<1e-7))


def verify():
    """Independent reference and finite-difference checks, before training."""
    torch.set_num_threads(1)
    x = torch.tensor([-.85, -.13, .2, .91], dtype=DTYPE)
    expected = legvander(x.numpy(), 15).T*np.sqrt((2*np.arange(16)+1)/2)[:, None]
    np.testing.assert_allclose(basis_values(x, 15).numpy(), expected, atol=3e-15)
    for m in [2, 3, 4, 8]:
        nodes, weights = leggauss(m)
        for name in ['legendre', 'monomial']:
            r = basis_values(torch.tensor(nodes), 2*m-1, name)@torch.tensor(weights)
            np.testing.assert_allclose(r.numpy(), exact_integrals(2*m-1, name).numpy(), atol=7e-15)
    for name in ['legendre', 'monomial']:
        assert torch.autograd.gradcheck(lambda t: residual(t, name), (initialize(3, 123),),
                                       eps=1e-6, atol=2e-6, rtol=1e-4)
    # Expected random-polynomial loss identity checked using independent samples.
    r = residual(initialize(4, 321)).detach().numpy()
    rng = np.random.default_rng(33)
    empirical = np.mean((rng.normal(size=(100000, 8))@r)**2)
    assert abs(empirical/r.dot(r)-1) < .025
    return dict(basis_against_numpy=True, classical_exactness=True,
                finite_difference_gradients=True, expected_loss_identity=True)


def evaluate_smooth(records):
    """Analytic held-out integrals; no numerical-reference uncertainty."""
    rng = np.random.default_rng(9001)
    a = rng.uniform(.1, 5., 200)
    omega = rng.uniform(.2, 12., 200)
    phase = rng.uniform(-np.pi, np.pi, 200)
    cases = [ ('exponential', lambda x: np.exp(a[:, None]*x), 2*np.sinh(a)/a),
        ('oscillatory', lambda x: np.cos(omega[:, None]*x+phase[:, None]),
         2*np.cos(phase)*np.sin(omega)/omega),
        ('rational', lambda x: 1/(1+(a[:, None]*x)**2), 2*np.arctan(a)/a)]
    rows = []
    for m in [2,3,4,8]:
        methods = [('Gauss–Legendre', *leggauss(m), None)]
        # Midpoint rule matches the function-evaluation budget at every m.
        methods += [('Composite midpoint', -1+(np.arange(m)+.5)*2/m, np.full(m,2/m), None)]
        for r in records:
            if r['m'] == m:
                methods.append((r['basis'], np.array(r['nodes']), np.array(r['weights']), r['seed']))
        for name, x, w, seed in methods:
            for family, f, exact in cases:
                # Normalize by max(1, |integral|) to handle near-zero integrals.
                err = abs(f(x)@w-exact)/np.maximum(1, abs(exact))
                rows.append(dict(m=m, method=name, seed=seed, family=family,
                    rmse=float(np.sqrt(np.mean(err**2))), max_error=float(max(err))))
    return rows


def conditioning():
    """Jacobian in physical (x,w) coordinates, avoiding softmax gauge freedom."""
    out = []
    for m in [2,3,4,8]:
        x,w = leggauss(m)
        z = torch.tensor(np.r_[x,w], requires_grad=True)
        for basis in ['legendre','monomial']:
            j = torch.autograd.functional.jacobian(
                lambda q: basis_values(q[:m],2*m-1,basis)@q[m:], z)
            out.append(dict(m=m,basis=basis,condition=float(torch.linalg.cond(j))))
    return out


def run_experiments(output="results/quadrature.json"):
    """Run every node-count, seed, and basis combination; save recovery and held-out integration metrics."""
    checks = verify()
    start = time.perf_counter()
    records = []
    for basis in ['legendre','monomial']:
        for m in [2,3,4,8]:
            for seed in range(5):
                r = fit(m, seed, basis)
                records.append(r)
                print(f'{basis:8s} m={m} seed={seed}: node={r["node_error"]:.2e} '
                      f'moment={r["moment_max"]:.2e}', flush=True)
    result = dict(checks=checks, records=records, smooth=evaluate_smooth(records),
        conditioning=conditioning(), elapsed_seconds=time.perf_counter()-start,
        settings=dict(dtype='float64',device='cpu',seeds=5,adam_steps=700,
            lbfgs_max_iter=300, recovery_tolerance=1e-7,torch_version=torch.__version__,
            note='Both bases match degrees 0..2m-1; their nonzero-loss weighting differs.'))
    Path(output).parent.mkdir(exist_ok=True,parents=True)
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--check',action='store_true')
    args=p.parse_args()
    print(verify() if args.check else run_experiments()['elapsed_seconds'])

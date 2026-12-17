"""Finite-data and relaxed-constraint tests of quadrature rediscovery.

All training labels are exact integrals of sampled polynomials. Classical nodes
are used only for evaluation and mathematical checks, never as training labels.
"""
from pathlib import Path
import json, time
import numpy as np
import torch
import quadrature as q


def decode(theta, mode):
    """Map optimizer parameters to physical nodes and weights; the selected parameterization determines imposed constraints."""
    m=theta.numel()//2
    x=theta[:m] if mode=='free' else theta[:m].tanh()
    w=2*theta[m:].softmax(0) if mode=='positive' else theta[m:]
    return x,w


def initial_parameters(m,seed,mode):
    # Identical physical initialization across constraint modes.
    """Represent the same initial physical rule in each constraint mode for a fair comparison."""
    x,w=q.decode(q.initialize(m,seed))
    p=torch.cat([x if mode=='free' else torch.atanh(x),
                 torch.log(w) if mode=='positive' else w])
    return p.detach().clone().requires_grad_(True)


def make_data(m,seed,setting):
    """Rows are independent random polynomial coefficient vectors."""
    rng=np.random.default_rng(17000+seed)
    degree=2*m-2 if setting=='lower_degree' else 2*m-1
    n={'few':m,'square':2*m,'overdetermined':4*m,
       'lower_degree':4*m,'even_only':4*m}[setting]
    coefficients=rng.normal(size=(n,degree+1))
    if setting=='even_only':
        coefficients[:,1::2]=0
    integrals=np.zeros(degree+1);integrals[0]=np.sqrt(2.)
    return torch.tensor(coefficients,dtype=q.DTYPE),torch.tensor(coefficients@integrals,dtype=q.DTYPE)


def predictions(theta,coefficients,mode):
    """Evaluate each sampled polynomial at the learned nodes and sum its values with the learned weights."""
    x,w=decode(theta,mode)
    # Evaluate each sampled polynomial at the current nodes, then integrate it.
    values=coefficients@q.basis_values(x,coefficients.shape[1]-1)
    return values@w


def fit(m,seed,setting,mode,adam_steps=700,lbfgs_steps=400):
    """Optimize one coefficient initialization, then return coefficients and independent evaluation diagnostics."""
    coefficients,targets=make_data(m,seed,setting)
    theta=initial_parameters(m,seed,mode)
    initial_x,initial_w=[v.detach().numpy().tolist() for v in decode(theta,mode)]
    best_loss=float('inf'); best_theta=theta.detach().clone(); history=[]
    def loss_value():
        """Compute the current mean squared error on the fixed training functions."""
        return (predictions(theta,coefficients,mode)-targets).square().mean()
    def record(loss):
        """Save a diagnostic checkpoint and retain the best eligible training or validation objective."""
        nonlocal best_loss,best_theta
        value=float(loss.detach());history.append(value)
        if np.isfinite(value) and value<best_loss:
            best_loss=value;best_theta=theta.detach().clone()
    opt=torch.optim.Adam([theta],lr=.02)
    for _ in range(adam_steps):
        opt.zero_grad();loss=loss_value();record(loss)
        if not torch.isfinite(loss):break
        loss.backward();opt.step()
    # Restore best training objective before local refinement. No test selection.
    with torch.no_grad():theta.copy_(best_theta)
    opt=torch.optim.LBFGS([theta],lr=1,max_iter=lbfgs_steps,line_search_fn='strong_wolfe',
        tolerance_grad=1e-12,tolerance_change=1e-16)
    def closure():
        """Recompute loss and gradients for L-BFGS; a line search may call this several times per update."""
        opt.zero_grad();loss=loss_value();record(loss)
        (loss*1e4).backward();return loss*1e4
    opt.step(closure)
    with torch.no_grad():
        record(loss_value());theta.copy_(best_theta)
        x,w=[v.numpy() for v in decode(theta,mode)];order=np.argsort(x);x,w=x[order],w[order]
        xr,wr=np.polynomial.legendre.leggauss(m)
        coefficient_error=float(max(np.max(abs(x-xr)),np.max(abs(w-wr))))
        monomials=np.array([w@x**k-(2/(k+1) if k%2==0 else 0.) for k in range(2*m)])
        legendre=np.polynomial.legendre.legvander(x,2*m-1).T@w
        legendre[0]-=2
        # Independent held-out Gaussian polynomial draws, all degrees retained.
        rng=np.random.default_rng(90000+m)
        test_coefficients=rng.normal(size=(2000,2*m))
        normalized_residual=legendre*np.sqrt((2*np.arange(2*m)+1)/2)
        test_rmse=float(np.sqrt(np.mean((test_coefficients@normalized_residual)**2)))
    return dict(m=m,seed=seed,setting=setting,mode=mode,samples=coefficients.shape[0],
        degree=coefficients.shape[1]-1,coefficient_matrix_rank=int(torch.linalg.matrix_rank(coefficients)),
        nonconstant_matrix_rank=int(torch.linalg.matrix_rank(coefficients[:,1:])),
        initial_nodes=initial_x,initial_weights=initial_w,nodes=x.tolist(),weights=w.tolist(),
        train_mse=best_loss,history=history,coefficient_error=coefficient_error,
        success=coefficient_error<1e-7,moment_max=float(np.max(abs(monomials))),
        legendre_max=float(np.max(abs(legendre))),test_polynomial_rmse=test_rmse,
        node_in_interval=bool(np.all(abs(x)<1)),positive_weights=bool(np.all(w>0)),
        weight_sum=float(sum(w)))


def information_diagnostics(m,setting,mode):
    """Local training-map rank at the classical rule; diagnostics only."""
    coefficients,_=make_data(m,0,setting)
    x,w=np.polynomial.legendre.leggauss(m)
    z=np.r_[x if mode=='free' else np.arctanh(x),np.log(w) if mode=='positive' else w]
    theta=torch.tensor(z,dtype=q.DTYPE,requires_grad=True)
    jac=torch.autograd.functional.jacobian(lambda p:predictions(p,coefficients,mode),theta)
    return dict(m=m,setting=setting,mode=mode,
        free_parameters=2*m-1 if mode=='positive' else 2*m,
        training_map_rank=int(torch.linalg.matrix_rank(jac)))


def verify():
    """Check the numerical formulas against independent references and finite differences before training."""
    q.verify()
    for mode in ['positive','signed','free']:
        theta=initial_parameters(3,12,mode);coefficients,targets=make_data(3,5,'square')
        assert torch.autograd.gradcheck(lambda z:predictions(z,coefficients,mode),(theta,),atol=2e-6)
        x,w=[v.detach().numpy() for v in decode(theta,mode)]
        # Independent polynomial evaluation through NumPy's Legendre recurrence.
        values=coefficients.numpy()@(np.polynomial.legendre.legvander(x,5).T*np.sqrt((2*np.arange(6)+1)/2)[:,None])
        np.testing.assert_allclose(predictions(theta,coefficients,mode).detach(),values@w,atol=1e-13)
    for setting in ['few','square','overdetermined','lower_degree','even_only']:
        coefficients,targets=make_data(4,1,setting)
        x,w=np.polynomial.legendre.leggauss(4)
        theta=torch.tensor(np.r_[x,w],dtype=q.DTYPE)
        np.testing.assert_allclose(predictions(theta,coefficients,'free'),targets,atol=1e-13)
    return dict(core_checks=True,all_mode_gradients=True,independent_predictions=True,exact_labels=True)


def run(output='results/quadrature_weak.json'):
    """Run this module’s experiment grid and save numerical results as JSON."""
    checks=verify();start=time.perf_counter();records=[];information=[]
    configurations=[(s,'positive') for s in ['few','square','overdetermined','lower_degree','even_only']]
    configurations += [('overdetermined',mode) for mode in ['signed','free']]
    for m in [3,4]:
        for setting,mode in configurations:
            information.append(information_diagnostics(m,setting,mode))
            for seed in range(5):
                r=fit(m,seed,setting,mode);records.append(r)
                print(f'm={m} {setting:15s} {mode:8s} seed={seed}: fit={r["train_mse"]:.1e} coefficient={r["coefficient_error"]:.1e}',flush=True)
    result=dict(checks=checks,records=records,information=information,seconds=time.perf_counter()-start,
        settings=dict(seeds=5,dtype='float64',device='cpu',adam_steps=700,adam_lr=.02,
            lbfgs_max_iter=400,coefficient_recovery_threshold=1e-7,
            torch_version=torch.__version__,selection='Best training objective only; no test selection'))
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');args=p.parse_args()
    print(verify() if args.check else run()['seconds'])

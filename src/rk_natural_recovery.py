"""Unconstrained RK recovery from analytic ODE endpoints at several step sizes.

No order residual appears in training. SciPy least_squares uses exact PyTorch
forward-mode Jacobians. This changes both objective and optimizer from the initial
Adam/L-BFGS study; comparisons within this file keep the optimizer fixed.
"""
from pathlib import Path
import json,time
import numpy as np
import torch
from torch.func import jacfwd,jacrev
from scipy.optimize import least_squares
import rk

SETTINGS={
    'positive_raw':([.05,.1,.2],False),
    'positive_scaled':([.05,.1,.2],True),
    'signed_scaled':([-.2,-.1,-.05,.05,.1,.2],True),
    'small_signed_scaled':([-.05,-.025,-.0125,.0125,.025,.05],True),
    'tiny_signed_scaled':([-.0125,-.00625,-.003125,.003125,.00625,.0125],True),
}


def unpack(z,s):
    """Convert the flat optimizer vector into a strictly lower-triangular A and output weights b."""
    rows,cols=torch.tril_indices(s,s,-1)
    A=torch.zeros((s,s),dtype=rk.DTYPE).index_put((rows,cols),z[:-s])
    return A,z[-s:]


def pack(A,b):
    """Flatten the free entries of A followed by b; upper-triangular entries are structural zeros."""
    rows,cols=torch.tril_indices(len(b),len(b),-1)
    return torch.cat([A[rows,cols],b])


def increment(rhs,t,y,h,A,b):
    """Compute the increment directly to avoid cancellation of y in RK output."""
    ks=[];c=A.sum(1)
    for i in range(len(b)):
        yi=y if i==0 else y+h*sum(A[i,j]*ks[j] for j in range(i))
        ks.append(rhs(t+c[i]*h,yi))
    return h*sum(bi*ki for bi,ki in zip(b,ks))


def residual_function(s,setting,data):
    """Build a differentiable endpoint residual using all step sizes; optional h scaling changes their relative importance."""
    hs,scaled=SETTINGS[setting]
    targets=[data.exact(h)-data.y0 for h in hs]
    def raw(z):
        """Stack endpoint errors across the chosen step sizes before applying a common solver scale."""
        A,b=unpack(z,s)
        pieces=[]
        for h,target in zip(hs,targets):
            error=increment(data.rhs,data.t0,data.y0,h,A,b)-target
            pieces.append((error/(abs(h)**s if scaled else 1.)).flatten())
        return torch.cat(pieces)
    classical=pack(*rk.baseline('Midpoint' if s==2 else 'RK4'))
    # One constant changes solver scale only, never the data objective minimizer.
    scale=raw(classical).square().mean().sqrt().item()
    def residual(z):return raw(z)/(scale*np.sqrt(len(hs)*data.y0.numel()))
    return residual,scale


def fit(s,setting,seed,max_nfev=800):
    """Optimize one coefficient initialization, then return coefficients and independent evaluation diagnostics."""
    data=rk.Problems(100,n=8)
    residual,scale=residual_function(s,setting,data)
    initial=pack(*rk.Tableau(s,'free',seed)()).detach().numpy()
    cache={}
    def evaluate(x):
        """Evaluate on independent test problems, or cache solver residuals and Jacobians at one parameter vector."""
        if 'x' not in cache or not np.array_equal(x,cache['x']):
            z=rk.tensor(x)
            cache.update(x=x.copy(),r=residual(z).detach().numpy(),j=jacfwd(residual)(z).detach().numpy())
        return cache
    solution=least_squares(lambda x:evaluate(x)['r'],initial,jac=lambda x:evaluate(x)['j'],
        x_scale='jac',max_nfev=max_nfev,ftol=1e-13,xtol=1e-13,gtol=1e-13)
    A,b=unpack(rk.tensor(solution.x),s)
    # Diagnostics are calculated only after optimization.
    res=rk.order_residuals(A,b).tolist()
    hs,scaled=SETTINGS[setting]
    mse=np.mean([float((increment(data.rhs,data.t0,data.y0,h,A,b)-(data.exact(h)-data.y0)).square().mean()) for h in hs])
    sv=np.linalg.svd(solution.jac,compute_uv=False)
    return dict(stages=s,setting=setting,seed=seed,A=A.tolist(),b=b.tolist(),residuals=res,
                max_target_residual=max(abs(v) for v in res[:2 if s==2 else 8]),
                endpoint_mse=mse,scaled_residual_norm=float(np.linalg.norm(solution.fun)),
                nfev=solution.nfev,njev=solution.njev,optimality=float(solution.optimality),
                status=solution.status,message=solution.message,normalization=scale,
                jacobian_singular_values=sv.tolist(),test=rk.evaluate(A,b),convergence=rk.convergence(A,b))


def identification():
    """Per-order elementary differential rank of the original ODE distribution.

    Lift time into state to cover the nonautonomous family. Column scalings match
    the usual order residuals but are used strictly for diagnostics, not training.
    """
    data=rk.Problems(100,n=8);features=[]
    for i in range(len(data.y0)):
        a,b,g=data.a[i],data.b[i],data.g[i];kind=int(data.kind[i])
        def f(x):
            """Evaluate one problem’s vector field for an independent reference or derivative diagnostic."""
            t,u,v=x.unbind()
            if kind==0:rhs=torch.stack([-a*u-b*v,b*u-a*v])
            elif kind==1:rhs=torch.stack([a*u*(1-u),b*v*(1-v)])
            elif kind==2:rhs=torch.stack([-a*u,-b*v+g*u*u])
            else:rhs=torch.stack([-a*u+g*torch.sin(b*t),-a*v+g*torch.cos(b*t)])
            return torch.cat([torch.ones(1,dtype=rk.DTYPE),rhs])
        x=torch.cat([data.t0[i:i+1],data.y0[i]])
        v=f(x);J=jacrev(f)(x);H=jacrev(jacrev(f))(x);T=jacrev(jacrev(jacrev(f)))(x)
        u=J@v;Hv=torch.einsum('ijk,j,k->i',H,v,v);Ju=J@u
        tv=torch.einsum('ijkl,j,k,l->i',T,v,v,v)
        hu=torch.einsum('ijk,j,k->i',H,v,u)
        features.append(torch.stack([v,u,Hv/2,Ju,tv/6,hu,J@Hv/2,J@Ju],1))
    F=torch.cat(features).numpy();out=[]
    for start,stop in [(0,1),(1,2),(2,4),(4,8),(0,8)]:
        mat=F[:,start:stop];sv=np.linalg.svd(mat,compute_uv=False)
        out.append(dict(columns=[start,stop],rank=int(np.linalg.matrix_rank(mat)),singular_values=sv.tolist(),condition=float(sv[0]/sv[-1])))
    return out


def verify():
    """Check the numerical formulas against independent references and finite differences before training."""
    d=rk.Problems(33,n=2)
    for s in [2,4]:
        z=pack(*rk.Tableau(s,'free',0)()).detach().requires_grad_()
        fn,_=residual_function(s,'signed_scaled',d)
        assert torch.autograd.gradcheck(fn,(z,),eps=1e-6,atol=1e-4,rtol=1e-4)
        A,b=unpack(z,s)
        np.testing.assert_allclose((increment(d.rhs,d.t0,d.y0,.1,A,b)+d.y0).detach(),rk.step(d.rhs,d.t0,d.y0,rk.tensor(.1),A,b).detach(),atol=2e-16)
    # Signed-step targets must be correct too: reverse an analytic trajectory.
    from scipy.integrate import solve_ivp
    for i in range(8):
        def f(t,y):
            """Evaluate one problem’s vector field for an independent reference or derivative diagnostic."""
            yy=d.y0.clone();yy[i]=rk.tensor(y)
            return d.rhs(rk.tensor(t),yy)[i].numpy()
        ref=solve_ivp(f,[float(d.t0[i]),float(d.t0[i]-.2)],d.y0[i].numpy(),method='DOP853',rtol=3e-13,atol=1e-14)
        np.testing.assert_allclose(ref.y[:,-1],d.exact(-.2)[i],rtol=2e-11,atol=2e-12)
    return dict(autodiff_gradcheck=True,increment_equivalence=True,signed_analytic_references=True)


def run():
    """Run this module’s experiment grid and save numerical results as JSON."""
    torch.set_num_threads(1);checks=verify();start=time.time()
    output=dict(checks=checks,settings=SETTINGS,identification=identification(),runs=[],
                config=dict(train_seed=100,samples_per_family=8,initializations=3,max_nfev=800,
                            optimizer='scipy least_squares with PyTorch jacfwd',dtype='float64',order_penalty=False))
    for s in [2,4]:
        for setting in SETTINGS:
            for seed in range(3):
                r=fit(s,setting,seed);output['runs'].append(r)
                print(s,setting,seed,'residual',r['max_target_residual'],'nfev',r['nfev'],flush=True)
                Path('results/rk_natural_recovery.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    output['seconds']=time.time()-start
    Path('results/rk_natural_recovery.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    return output

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');args=p.parse_args()
    print(verify() if args.check else run()['seconds'])

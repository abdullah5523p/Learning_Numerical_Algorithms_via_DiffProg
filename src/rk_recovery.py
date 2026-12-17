"""Recover RK equations from endpoint data on polynomial-flow ODEs.

No order-condition residual enters optimization. These are deliberately engineered
identifying tasks, not a claim of spontaneous recovery on arbitrary ODE data.
"""
from pathlib import Path
import json,time
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
import rk


class PolynomialFlow:
    """Triangular cubic ODE with an exact degree-four flow from the origin."""
    def __init__(self,seed,n=32,linear=False):
        """Initialize parameters or synthetic problem data reproducibly from the supplied seed."""
        rng=np.random.default_rng(seed)
        coeff=rng.uniform(-1,1,(n,7));coeff[:,0]=rng.uniform(.5,1.5,n)
        if linear:coeff[:,[3,5,6]]=0
        self.coeff=rk.tensor(coeff)
        self.y0=torch.zeros((n,4),dtype=rk.DTYPE)
    def rhs(self,t,y):
        """Evaluate the ODE vector field for the current batch of states."""
        a,b,c,d,e,f,g=self.coeff.unbind(-1)
        x1,x2,x3,x4=y.unbind(-1)
        return torch.stack([a,b*x1,c*x2+d*x1*x1,e*x3+f*x1*x2+g*x1**3],-1)
    def exact(self,h):
        """Evaluate the analytic reference solution; these values provide supervision independently of learned coefficients."""
        a,b,c,d,e,f,g=self.coeff.unbind(-1)
        third=a*b*c/6+d*a*a/3
        fourth=(e*third+f*a*a*b/2+g*a**3)/4
        return torch.stack([a*h,a*b*h*h/2,third*h**3,fourth*h**4],-1)
    def feature_matrix(self,order):
        """Diagnostic only: maps general order residuals to endpoint errors at h=1."""
        a,b,c,d,e,f,g=self.coeff.unbind(-1)
        F=torch.zeros((len(a),4,8),dtype=rk.DTYPE)
        F[:,0,0]=a;F[:,1,1]=a*b
        F[:,2,2]=a*a*d;F[:,2,3]=a*b*c
        F[:,3,4]=a**3*g;F[:,3,5]=a*a*b*f
        F[:,3,6]=a*a*d*e;F[:,3,7]=a*b*c*e
        return F[:,:order,:2 if order==2 else 8].reshape(-1,2 if order==2 else 8)


def unpack(z,stages):
    """Convert the flat optimizer vector into a strictly lower-triangular A and output weights b."""
    rows,cols=torch.tril_indices(stages,stages,-1)
    A=torch.zeros((stages,stages),dtype=rk.DTYPE).index_put((rows,cols),z[:-stages])
    return A,z[-stages:]


def initial(stages,seed):
    """Build a reproducible free-coefficient starting point without classical coefficient labels."""
    m=rk.Tableau(stages,'free',seed)
    return torch.cat([m.a.detach(),m.b.detach()]).numpy()


def fit(stages,seed,n=32,linear=False,h=1.,balanced=True):
    """Optimize one coefficient initialization, then return coefficients and independent evaluation diagnostics."""
    data=PolynomialFlow(100+seed,n,linear)
    target=data.exact(h)[:,:stages]
    scale=target.square().mean(0).sqrt().clamp_min(1e-10) if balanced else torch.ones(stages,dtype=rk.DTYPE)
    def residual(z):
        """Return the errors minimized by the optimizer; squared residuals define its least-squares objective."""
        A,b=unpack(z,stages)
        pred=rk.step(data.rhs,rk.tensor(0),data.y0,rk.tensor(h),A,b)
        return ((pred[:,:stages]-target)/scale).flatten()/np.sqrt(n*stages)
    jac=torch.func.jacfwd(residual)
    def fun(z):return residual(rk.tensor(z)).detach().numpy()
    def derivative(z):return jac(rk.tensor(z)).detach().numpy()
    start=time.time()
    fit=least_squares(fun,initial(stages,seed),jac=derivative,method='trf',x_scale='jac',
                      ftol=1e-13,xtol=1e-13,gtol=1e-13,max_nfev=1000)
    A,b=unpack(rk.tensor(fit.x),stages)
    # Conditions and feature rank are computed only after fitting.
    F=data.feature_matrix(stages).numpy()
    sv=np.linalg.svd(F,compute_uv=False)
    general=PolynomialFlow(900,128)
    err=rk.step(general.rhs,rk.tensor(0),general.y0,rk.tensor(1),A,b)[:,:stages]-general.exact(1)[:,:stages]
    return {'stages':stages,'seed':seed,'n':n,'linear':linear,'h':h,'balanced':balanced,
            'A':A.tolist(),'b':b.tolist(),'training_loss':float(2*fit.cost),
            'general_probe_rmse':err.square().mean().sqrt().item(),
            'residuals':rk.order_residuals(A,b).tolist(),'feature_rank':int(np.linalg.matrix_rank(F)),
            'feature_singular_values':sv.tolist(),'nfev':fit.nfev,'status':int(fit.status),
            'optimality':float(fit.optimality),'seconds':time.time()-start,
            'test':rk.evaluate(A,b),'convergence':rk.convergence(A,b),'pendulum':rk.pendulum_test(A,b)}


def verify():
    """Check the numerical formulas against independent references and finite differences before training."""
    torch.set_num_threads(1)
    d=PolynomialFlow(71,8)
    for i in range(8):
        def fun(t,y):
            """Adapt the numerical residual or reference vector field to the calling solver’s interface."""
            ys=d.y0.clone();ys[i]=rk.tensor(y)
            return d.rhs(rk.tensor(t),ys)[i].numpy()
        sol=solve_ivp(fun,[0,1],np.zeros(4),method='DOP853',rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(sol.y[:,-1],d.exact(1)[i],atol=2e-13,rtol=2e-12)
    for s in [2,4]:
        A,b=rk.baseline('Midpoint' if s==2 else 'RK4')
        pred=rk.step(d.rhs,rk.tensor(0),d.y0,rk.tensor(1),A,b)
        np.testing.assert_allclose(pred[:,:s],d.exact(1)[:,:s],atol=3e-16)
        z=rk.tensor(initial(s,13)).requires_grad_()
        fun=lambda z:rk.step(d.rhs,rk.tensor(0),d.y0,rk.tensor(.3),*unpack(z,s))[:,:s]
        assert torch.autograd.gradcheck(fun,(z,),atol=1e-7,rtol=1e-4)
        A,b=unpack(z,s)
        defect=(rk.step(d.rhs,rk.tensor(0),d.y0,rk.tensor(1),A,b)[:,:s]-d.exact(1)[:,:s]).flatten()
        np.testing.assert_allclose(defect.detach(),(d.feature_matrix(s)@rk.order_residuals(A,b)[:2 if s==2 else 8]).detach(),atol=3e-16)
    assert np.linalg.matrix_rank(d.feature_matrix(4))==8
    assert np.linalg.matrix_rank(PolynomialFlow(71,8,True).feature_matrix(4))==4
    return {'exact_flow_against_dop853':True,'classical_endpoints':True,'gradient_check':True,'diagnostic_identity':True,'identifying_rank':True}


def run():
    """Run this module’s experiment grid and save numerical results as JSON."""
    checks=verify();start=time.time();records=[]
    settings=[(2,1,False,1.,True),(2,32,False,1.,True),
              (4,1,False,1.,True),(4,2,False,1.,True),(4,4,False,1.,True),
              (4,32,False,1.,True),(4,32,True,1.,True),
              (4,32,False,.05,False),(4,32,False,.05,True)]
    for s,n,linear,h,balanced in settings:
        for seed in range(5):
            r=fit(s,seed,n,linear,h,balanced);records.append(r)
            print(s,n,linear,h,balanced,seed,'rmax',max(abs(x) for x in r['residuals'][:2 if s==2 else 8]),flush=True)
    result={'checks':checks,'records':records,'seconds':time.time()-start,
        'config':{'optimizer':'scipy least_squares trust region with PyTorch jacfwd','max_nfev':1000,
        'supervision':'Endpoint values only; exact polynomial-flow data; no equation penalty or coefficient constraints beyond explicitness and c=A1.',
        'success_threshold':1e-8}}
    Path('results/rk_recovery.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');args=p.parse_args()
    print(verify() if args.check else run()['seconds'])

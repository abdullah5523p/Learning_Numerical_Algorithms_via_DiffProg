import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
"""Independent mathematical checks run before training."""
import unittest
import numpy as np
import torch
from scipy.integrate import solve_ivp
import rk

class RKChecks(unittest.TestCase):
    def test_classical_order(self):
        for name in ['Midpoint','Heun','Ralston','RK4','3/8']:
            A,b=rk.baseline(name)
            n=2 if len(b)==2 else 8
            np.testing.assert_allclose(rk.order_residuals(A,b)[:n],0,atol=2e-16)
    def test_hard_families(self):
        for stages in [2,4]:
            for seed in range(20):
                A,b=rk.Tableau(stages,'hard',seed)()
                np.testing.assert_allclose(rk.order_residuals(A,b).detach()[:2 if stages==2 else 8],0,atol=3e-16)
    def test_consistency_only(self):
        for stages in [2,4]:
            A,b=rk.Tableau(stages,'consistent',3)()
            self.assertLess(abs(float(b.sum().detach())-1),3e-16)
            # Enforcing consistency must not accidentally freeze the weights.
            (b@torch.arange(stages,dtype=rk.DTYPE)).backward()
    def test_analytic_references(self):
        data=rk.Problems(77,n=2)
        for i in range(8):
            def fun(t,y):
                ys=data.y0.clone(); ys[i]=rk.tensor(y)
                return data.rhs(rk.tensor(t),ys)[i].numpy()
            ref=solve_ivp(fun,[float(data.t0[i]),float(data.t0[i])+1],data.y0[i].numpy(),
                          method='DOP853',rtol=3e-13,atol=1e-14)
            np.testing.assert_allclose(ref.y[:,-1],data.exact(1.)[i],rtol=2e-11,atol=2e-12)
        np.testing.assert_allclose(data.exact(0),data.y0,atol=2e-16)
    def test_gradients(self):
        data=rk.Problems(11,n=1)
        for stages in [2,4]:
            A,b=rk.baseline('Midpoint' if stages==2 else 'RK4')
            rows,cols=torch.tril_indices(stages,stages,-1)
            z=torch.cat([A[rows,cols],b]).requires_grad_()
            def loss(z):
                mat=torch.zeros_like(A).index_put((rows,cols),z[:-stages])
                return rk.trajectory_loss(mat,z[-stages:],data,steps=2)
            self.assertTrue(torch.autograd.gradcheck(loss,(z,),eps=1e-6,atol=1e-9,rtol=1e-4))
    def test_fixed_time_convergence(self):
        for name,p in [('Midpoint',2),('RK4',4)]:
            A,b=rk.baseline(name)
            d=rk.Problems(55,n=2)
            errors=[]
            for n in [20,40,80]:
                y=d.y0
                for k in range(n): y=rk.step(d.rhs,d.t0+k/n,y,rk.tensor(1/n),A,b)
                errors.append(float(((y-d.exact(1))**2).mean().sqrt()))
            slope=np.log2(errors[-2]/errors[-1])
            self.assertLess(abs(slope-p),.12)

if __name__=='__main__': unittest.main()

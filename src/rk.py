"""Small explicit RK learning experiments. All numerical work uses CPU float64."""
from pathlib import Path
import json, time
import numpy as np
import torch
from scipy.integrate import solve_ivp

DTYPE = torch.float64

def tensor(x):
    """Convert input data to a CPU float64 tensor while preserving an existing tensor when possible."""
    return torch.as_tensor(x, dtype=DTYPE)


def baseline(name):
    """Return a classical tableau for matched-cost comparisons and independent order checks."""
    if name in ('Midpoint', 'Heun', 'Ralston'):
        a = {'Midpoint': .5, 'Heun': 1., 'Ralston': 2/3}[name]
        return tensor([[0, 0], [a, 0]]), tensor([1-1/(2*a), 1/(2*a)])
    if name == 'RK4':
        return tensor([[0,0,0,0],[.5,0,0,0],[0,.5,0,0],[0,0,1,0]]), tensor([1/6,1/3,1/3,1/6])
    if name == '3/8':
        return tensor([[0,0,0,0],[1/3,0,0,0],[-1/3,1,0,0],[1,-1,1,0]]), tensor([1/8,3/8,3/8,1/8])
    raise ValueError(name)


def order_residuals(A, b):
    """All rooted-tree conditions through order four, assuming c=A@1."""
    c = A.sum(1)
    Ac = A @ c
    return torch.stack([b.sum()-1, b@c-.5, b@(c*c)-1/3, b@Ac-1/6,
                        b@(c**3)-.25, b@(c*Ac)-1/8,
                        b@(A@(c*c))-1/12, b@(A@Ac)-1/24])


def step(rhs, t, y, h, A, b):
    """Apply one explicit RK step. y has shape (batch, state_dimension); h may be scalar or one value per problem."""
    c = A.sum(1)
    ks = []
    for i in range(len(b)):
        yi = y if i == 0 else y + h[..., None] * sum(A[i,j]*ks[j] for j in range(i))
        ks.append(rhs(t+c[i]*h, yi))
    return y + h[..., None]*sum(bi*ki for bi,ki in zip(b,ks))


class Tableau(torch.nn.Module):
    """Store learnable RK coefficients and decode free, consistency-only, or exact-order parameterizations."""
    def __init__(self, stages, mode, seed):
        """Initialize parameters or synthetic problem data reproducibly from the supplied seed."""
        super().__init__()
        self.stages, self.mode = stages, mode
        gen = torch.Generator().manual_seed(seed)
        if mode == 'hard':
            self.theta = torch.nn.Parameter(.5*torch.randn((), generator=gen, dtype=DTYPE))
        else:
            # Perturbed evenly spaced row sums, without order-condition enforcement.
            rows, cols = torch.tril_indices(stages, stages, -1)
            self.register_buffer('rows', rows)
            self.register_buffer('cols', cols)
            self.a = torch.nn.Parameter(torch.full((len(rows),), 1/(stages-1), dtype=DTYPE)
                                        + .15*torch.randn(len(rows), generator=gen, dtype=DTYPE))
            self.b = torch.nn.Parameter(torch.full((stages,), 1/stages, dtype=DTYPE)
                                        + .08*torch.randn(stages, generator=gen, dtype=DTYPE))

    def forward(self):
        """Decode trainable parameters into the numerical method used by the differentiable computation."""
        if self.mode != 'hard':
            A = torch.zeros((self.stages,self.stages), dtype=DTYPE)
            b = self.b-self.b.mean()+1/self.stages if self.mode in ('consistent', 'consistent_soft') else self.b
            return A.index_put((self.rows,self.cols), self.a), b
        z = self.theta*0
        if self.stages == 2:
            a = .25 + .95*torch.sigmoid(self.theta)  # bounded subset of all order-two methods
            return torch.stack([torch.stack([z,z]),torch.stack([a,z])]), torch.stack([1-1/(2*a),1/(2*a)])
        q = .25 + .75*torch.sigmoid(self.theta)
        A = torch.stack([torch.stack([z,z,z,z]),torch.stack([z+.5,z,z,z]),
                         torch.stack([.5-q,q,z,z]),torch.stack([z,1-1/(2*q),1/(2*q),z])])
        b = torch.stack([z+1/6,2/3-1/(6*q),1/(6*q),z+1/6])
        return A,b


class Problems:
    """Four equally represented two-dimensional families, all with analytic solutions.

    0: damped rotation; 1: two logistic components; 2: nonlinear triangular system;
    3: time-dependent forced decay. Each sample has its own parameters/t0/h.
    """
    def __init__(self, seed, n=32, shifted=False, fixed_h=None):
        """Initialize parameters or synthetic problem data reproducibly from the supplied seed."""
        rng = np.random.default_rng(seed)
        self.kind = torch.arange(4).repeat_interleave(n)
        N = 4*n
        self.a = tensor(rng.uniform(.3,1.5,N))
        self.b = tensor(rng.uniform(.5,2,N))
        self.g = tensor(rng.uniform(.2,.8,N))
        if shifted:
            self.a *= 1.8
            self.b *= 1.8
        self.y0 = tensor(rng.uniform(.15,.85,(N,2)))
        self.t0 = tensor(rng.uniform(0,1,N))
        self.h = tensor(rng.choice([.05,.1,.2],N) if fixed_h is None else np.full(N,fixed_h))

    def rhs(self, t, y):
        """Evaluate the ODE vector field for the current batch of states."""
        u,v = y.unbind(-1)
        a,b,g = self.a,self.b,self.g
        options = torch.stack([
            torch.stack([-a*u-b*v,b*u-a*v],-1),
            torch.stack([a*u*(1-u),b*v*(1-v)],-1),
            torch.stack([-a*u,-b*v+g*u*u],-1),
            torch.stack([-a*u+g*torch.sin(b*t),-a*v+g*torch.cos(b*t)],-1)],1)
        return options[torch.arange(len(y)),self.kind]

    def exact(self, dt):
        """Evaluate the analytic reference solution; these values provide supervision independently of learned coefficients."""
        dt = torch.broadcast_to(tensor(dt), self.a.shape)
        a,b,g = self.a,self.b,self.g
        u,v = self.y0.unbind(-1)
        decay = torch.exp(-a*dt)
        ct,st = torch.cos(b*dt),torch.sin(b*dt)
        rot = torch.stack([decay*(u*ct-v*st),decay*(u*st+v*ct)],-1)
        logi = torch.stack([u/(u+(1-u)*torch.exp(-a*dt)),v/(v+(1-v)*torch.exp(-b*dt))],-1)
        # expm1(z)/z evaluated via sinc-like stable series near zero.
        z = (b-2*a)*dt
        safe_z = torch.where(z.abs()<1e-6, torch.ones_like(z), z)
        ratio = torch.where(z.abs()<1e-6, 1+z/2+z*z/6+z**3/24, torch.expm1(z)/safe_z)
        tri = torch.stack([u*decay,torch.exp(-b*dt)*(v+g*u*u*dt*ratio)],-1)
        def particular(t):
            """Evaluate the analytic forced-response term needed to solve the nonautonomous decay equation."""
            return torch.stack([g*(a*torch.sin(b*t)-b*torch.cos(b*t))/(a*a+b*b),
                                g*(a*torch.cos(b*t)+b*torch.sin(b*t))/(a*a+b*b)],-1)
        forced = decay[:,None]*(self.y0-particular(self.t0))+particular(self.t0+dt)
        options = torch.stack([rot,logi,tri,forced],1)
        return options[torch.arange(len(u)),self.kind]


def trajectory_loss(A,b,data,steps=4):
    """Average squared coordinate errors over a short rollout; gradients pass through every numerical step."""
    y = data.y0
    errs = []
    for n in range(steps):
        y = step(data.rhs, data.t0+n*data.h, y, data.h, A,b)
        errs.append(((y-data.exact((n+1)*data.h))**2).mean())
    return torch.stack(errs).mean()


def fit(stages,mode,seed,train,valid,adam_steps=250,lbfgs_steps=100,
        penalty_weight=1e4,steps=4):
    """Optimize one coefficient initialization, then return coefficients and independent evaluation diagnostics."""
    model = Tableau(stages,mode,seed)
    # Fixed baseline normalization improves optimizer scaling and preserves minimizers.
    refA,refb = baseline('Midpoint' if stages==2 else 'RK4')
    scale = trajectory_loss(refA,refb,train,steps).item()
    count = 2 if stages == 2 else 8
    history = []
    best = (float('inf'),None)
    def objective():
        """Combine the baseline-scaled trajectory error with an order penalty only in explicitly soft-constrained modes."""
        A,b=model()
        data_loss=trajectory_loss(A,b,train,steps)/scale
        penalty = penalty_weight*order_residuals(A,b)[:count].square().sum() if mode in ('soft','consistent_soft') else 0
        return data_loss+penalty
    def record():
        """Save a diagnostic checkpoint and retain the best eligible training or validation objective."""
        nonlocal best
        with torch.no_grad():
            A,b=model()
            val=trajectory_loss(A,b,valid,steps).item()
            # Soft/hard model selection uses its full stated objective, on validation data.
            score=val/scale+(penalty_weight*order_residuals(A,b)[:count].square().sum().item() if mode in ('soft','consistent_soft') else 0)
            history.append({'train':trajectory_loss(A,b,train,steps).item(),'valid':val,
                            'residual':order_residuals(A,b)[:count].abs().max().item()})
            if np.isfinite(score) and score<best[0]:
                best=(score,{k:v.detach().clone() for k,v in model.state_dict().items()})
    record()
    opt=torch.optim.Adam(model.parameters(),lr=.015 if stages==2 else .006)
    for i in range(adam_steps):
        opt.zero_grad(); loss=objective(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),100.)
        opt.step()
        if (i+1)%10==0: record()
    model.load_state_dict(best[1])
    opt=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=lbfgs_steps,line_search_fn='strong_wolfe',
                          tolerance_grad=1e-11,tolerance_change=1e-14)
    def closure():
        """Recompute loss and gradients for L-BFGS; a line search may call this several times per update."""
        opt.zero_grad(); loss=objective(); loss.backward(); return loss
    opt.step(closure); record()
    model.load_state_dict(best[1])
    A,b=model()
    return {'stages':stages,'mode':mode,'seed':seed,'A':A.detach().tolist(),'b':b.detach().tolist(),
            'history':history,'residuals':order_residuals(A,b).detach().tolist(),
            'train_mse':trajectory_loss(A,b,train,steps).item(),'validation_mse':trajectory_loss(A,b,valid,steps).item(),
            'penalty_weight':penalty_weight,'rollout_steps':steps}


@torch.no_grad()
def evaluate(A,b,seed=300,n=64,shifted=False,steps=4,fixed_h=None):
    """Evaluate on independent test problems, or cache solver residuals and Jacobians at one parameter vector."""
    d=Problems(seed,n,shifted,fixed_h)
    y=d.y0
    errors=[]
    for k in range(steps):
        y=step(d.rhs,d.t0+k*d.h,y,d.h,A,b)
        errors.append((y-d.exact((k+1)*d.h)).square().mean(-1))
    e=torch.stack(errors).mean(0)
    return {'rmse':e.mean().sqrt().item(),'family_rmse':[e[d.kind==i].mean().sqrt().item() for i in range(4)],
            'nonfinite':int((~torch.isfinite(e)).sum())}


@torch.no_grad()
def convergence(A,b):
    # Fixed T=1, all four families, identical test instances across h and methods.
    """Measure error under step refinement at fixed final time; report an empirical slope on the smallest steps."""
    ns=[5,10,20,40,80,160,320]
    errors=[evaluate(A,b,n=24,steps=n,fixed_h=1/n)['rmse'] for n in ns]
    slope=float(np.polyfit(np.log(1/np.array(ns[-3:])),np.log(errors[-3:]),1)[0])
    return {'h':(1/np.array(ns)).tolist(),'rmse':errors,'slope':slope}


@torch.no_grad()
def pendulum_test(A,b):
    # Truly held-out nonlinear coupled family with an independent DOP853 reference.
    """Test transfer to an unseen coupled nonlinear ODE over a longer horizon using a tightened DOP853 reference."""
    y0=tensor([[.4,0.],[1.,.2],[1.8,-.2]])
    def rhs(t,y): return torch.stack([y[...,1],-torch.sin(y[...,0])-.1*y[...,1]],-1)
    times=np.linspace(0,10,101)
    refs=[]; checks=[]
    for start in y0.numpy():
        fun=lambda t,y: np.array([y[1],-np.sin(y[0])-.1*y[1]])
        ref=solve_ivp(fun,[0,10],start,method='DOP853',rtol=1e-12,atol=1e-14,t_eval=times)
        tight=solve_ivp(fun,[0,10],start,method='DOP853',rtol=3e-14,atol=1e-15,t_eval=times)
        refs.append(ref.y.T); checks.append(np.max(np.abs(ref.y-tight.y)))
    ref=tensor(np.stack(refs,1)); y=y0; pred=[y]
    for i in range(100):
        y=step(rhs,tensor(times[i]),y,tensor(.1),A,b);pred.append(y)
    pred=torch.stack(pred)
    return {'rmse':((pred-ref)**2).mean().sqrt().item(),'reference_check':max(checks),
            'nonfinite':int((~torch.isfinite(pred)).sum())}


def run(seeds=range(5)):
    """Run this module’s experiment grid and save numerical results as JSON."""
    torch.set_num_threads(1)
    train,valid=Problems(100),Problems(200)
    result={'config':{'dtype':'float64','train_seed':100,'validation_seed':200,'test_seed':300,
                     'samples_per_family':32,'steps':4,'h':[.05,.1,.2],'soft_penalty':1e4,
                     'adam_steps':250,'lbfgs_max_iter':100},'runs':[],'baselines':[]}
    start=time.time()
    for stages in [2,4]:
        for mode in ['free','consistent','soft','hard']:
            for seed in seeds:
                r=fit(stages,mode,seed,train,valid)
                A,b=tensor(r['A']),tensor(r['b'])
                r.update(test=evaluate(A,b),shift=evaluate(A,b,shifted=True),
                         convergence=convergence(A,b),pendulum=pendulum_test(A,b))
                result['runs'].append(r)
                print(f"s={stages} {mode} seed={seed}: test={r['test']['rmse']:.3g} slope={r['convergence']['slope']:.2f}",flush=True)
                Path('results').mkdir(exist_ok=True)
                Path('results/rk.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for name in ['Midpoint','Heun','Ralston','RK4','3/8']:
        A,b=baseline(name)
        result['baselines'].append({'name':name,'stages':len(b),'A':A.tolist(),'b':b.tolist(),
            'test':evaluate(A,b),'shift':evaluate(A,b,shifted=True),'convergence':convergence(A,b),
            'pendulum':pendulum_test(A,b),'residuals':order_residuals(A,b).tolist()})
    result['seconds']=time.time()-start
    Path('results/rk.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=='__main__':
    run()

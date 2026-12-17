"""Publication-sized plots of saved RK experiments; no training on import."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

COLORS = {'free': '#D55E00', 'soft': '#0072B2', 'hard': '#009E73', 'consistent': '#A855A0'}
LABELS = {'free': 'Performance only', 'soft': 'Soft order penalty', 'hard': 'Exact order family', 'consistent': 'Consistency only'}
BASE_COLORS = ['#71717A', '#A855A0', '#B08B35']


def style():
    """Set a consistent plotting style without changing numerical calculations."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 13, 'axes.labelsize': 11, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2,
        'figure.dpi': 120, 'savefig.dpi': 180, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42})


def save(fig, name, output='figures'):
    """Write the current result or figure to disk so notebooks can inspect it without retraining."""
    path = Path(output); path.mkdir(exist_ok=True, parents=True)
    fig.savefig(path / (name+'.png'), bbox_inches='tight', facecolor='white')
    fig.savefig(path / (name+'.pdf'), bbox_inches='tight', facecolor='white')
    return fig


def groups(data, stages):
    """Group saved learned runs by training mode within a fixed stage count."""
    return {mode: [r for r in data['runs'] if r['stages']==stages and r['mode']==mode]
            for mode in COLORS if any(r['stages']==stages and r['mode']==mode for r in data['runs'])}


def accuracy(data, output='figures'):
    """Plot matched-stage accuracy across held-out parameters, shifted rates, and the unseen pendulum."""
    fig, axs = plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for row,s in enumerate([2,4]):
        gs=groups(data,s)
        base=[r for r in data['baselines'] if r['stages']==s]
        for col,(key,title) in enumerate([('test','Held-out parameters'),('shift','Faster dynamics'),
                                         ('pendulum','Unseen pendulum, T = 10')]):
            ax=axs[row,col]
            names=[]
            for i,(mode,runs) in enumerate(gs.items()):
                ys=np.array([r[key]['rmse'] for r in runs])
                ax.scatter(i+np.linspace(-.11,.11,len(ys)),ys,s=30,color=COLORS[mode],zorder=3)
                ax.plot([i-.2,i+.2],[np.median(ys)]*2,color=COLORS[mode],lw=3)
                names.append({'free':'Free','soft':'Soft','hard':'Hard','consistent':'Σb = 1'}[mode])
            for j,r in enumerate(base):
                ax.scatter(len(gs)+j,r[key]['rmse'],marker='D',s=45,color=BASE_COLORS[j],zorder=3)
                names.append(r['name'])
            ax.set_xticks(range(len(names)),names,rotation=30,ha='right')
            ax.set_yscale('log'); ax.set_title(f'{s} stages · {title}')
            if col==0: ax.set_ylabel('Trajectory RMSE ↓')
    fig.suptitle('Learned RK performance at a fixed evaluation budget',fontsize=17)
    fig.supxlabel('Dots: five initialization seeds; horizontal marks: median; diamonds: classical methods',fontsize=10)
    return save(fig,'rk_accuracy',output)


def convergence(data, output='figures'):
    """Measure error under step refinement at fixed final time; report an empirical slope on the smallest steps."""
    fig,axs=plt.subplots(1,2,figsize=(13,5.4),layout='constrained')
    for ax,s in zip(axs,[2,4]):
        for mode,runs in groups(data,s).items():
            h=np.array(runs[0]['convergence']['h'])
            y=np.array([r['convergence']['rmse'] for r in runs])
            for yy in y: ax.loglog(h,yy,color=COLORS[mode],alpha=.2,lw=1)
            ax.loglog(h,np.median(y,axis=0),'o-',color=COLORS[mode],lw=2,label=LABELS[mode],ms=4)
        for j,r in enumerate([r for r in data['baselines'] if r['stages']==s]):
            ax.loglog(r['convergence']['h'],r['convergence']['rmse'],'--',color=BASE_COLORS[j],label=r['name'],lw=1.6)
        ax.set_title(f'{s} stages · fixed final time T = 1')
        ax.set_xlabel('Step size h'); ax.set_ylabel('Trajectory RMSE ↓'); ax.legend(fontsize=9)
        ax.invert_xaxis()
    fig.suptitle('Does accuracy improve when the step size shrinks?',fontsize=17)
    return save(fig,'rk_convergence',output)


def residuals(data, output='figures'):
    """Plot algebraic condition defects after fitting; these diagnostics are not evidence of exact symbolic order."""
    fig,axs=plt.subplots(1,2,figsize=(14,4.5),layout='constrained')
    for ax,s in zip(axs,[2,4]):
        gs=groups(data,s); count=2 if s==2 else 8
        rows=[np.median(np.abs([r['residuals'][:count] for r in runs]),axis=0) for runs in gs.values()]
        labels=[LABELS[m]+' (median)' for m in gs]
        for r in data['baselines']:
            if r['stages']==s: rows.append(np.abs(r['residuals'][:count])); labels.append(r['name'])
        vals=np.array(rows)
        im=ax.imshow(np.log10(np.maximum(vals,1e-16)),vmin=-16,vmax=0,cmap='viridis',aspect='auto')
        for i in range(len(rows)):
            for j in range(count):
                text='≤1e−16' if vals[i,j]<=1e-16 else f'{vals[i,j]:.0e}'
                ax.text(j,i,text,ha='center',va='center',fontsize=8,color='white' if vals[i,j]<1e-7 else '#17202A')
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.set_xticks(range(count),['1','2','3a','3b','4a','4b','4c','4d'][:count])
        ax.set_xlabel('Order condition');ax.set_title(f'{s} stages · through order {s}')
        ax.grid(False)
    fig.colorbar(im,ax=axs,label='log₁₀ absolute residual (display floor −16)',shrink=.85)
    fig.suptitle('Order conditions: encouraged versus enforced',fontsize=17)
    return save(fig,'rk_order_residuals',output)


def training(data, output='figures'):
    """Plot validation losses at saved checkpoints, including separate initialization seeds."""
    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,s in zip(axs,[2,4]):
        for mode,runs in groups(data,s).items():
            curves=np.array([[p['valid'] for p in r['history']] for r in runs])
            for ys in curves: ax.semilogy(range(len(ys)),ys,color=COLORS[mode],alpha=.2,lw=1)
            ax.semilogy(range(curves.shape[1]),np.median(curves,axis=0),color=COLORS[mode],lw=2,label=LABELS[mode])
        ax.set_title(f'{s} stages');ax.set_xlabel('Saved checkpoint (not optimizer iteration)')
        ax.set_ylabel('Validation trajectory MSE');ax.legend(fontsize=9)
    fig.suptitle('Optimization histories across five initializations',fontsize=17)
    fig.supxlabel('Initial state; every 10 Adam updates; final L-BFGS candidate. The selected checkpoint is restored afterward.',fontsize=10)
    return save(fig,'rk_training',output)


def stability(data, output='figures'):
    """Plot scalar linear stability boundaries; these do not certify nonlinear convergence order."""
    fig,axs=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
    for ax,s in zip(axs,[2,4]):
        x=np.linspace(-4.2,1,400); y=np.linspace(-3.5,3.5,400);z=x[None,:]+1j*y[:,None]
        def amplification(A,b):
            """Evaluate the RK amplification polynomial on the complex scalar test equation."""
            ks=[]
            for i in range(len(b)):
                ks.append(np.ones_like(z)+z*sum(A[i,j]*ks[j] for j in range(i)))
            return 1+z*sum(bi*ki for bi,ki in zip(b,ks))
        for mode,runs in groups(data,s).items():
            # Seed 0 is shown consistently, without selecting on test performance.
            r=next(r for r in runs if r['seed']==0)
            R=amplification(np.array(r['A']),np.array(r['b']))
            ax.contour(x,y,abs(R),levels=[1],colors=[COLORS[mode]],linewidths=1.8)
            ax.plot([],[],color=COLORS[mode],label=LABELS[mode])
        base=next(r for r in data['baselines'] if r['name']==('Midpoint' if s==2 else 'RK4'))
        R=amplification(np.array(base['A']),np.array(base['b']))
        ax.contour(x,y,abs(R),levels=[1],colors=['#303030'],linestyles='--',linewidths=1.2)
        ax.plot([],[],color='#303030',ls='--',label=base['name'])
        ax.axhline(0,color='#777777',lw=.5);ax.axvline(0,color='#777777',lw=.5)
        ax.set_aspect('equal');ax.set_xlabel('Re(hλ)');ax.set_ylabel('Im(hλ)')
        ax.set_title(f'{s} stages · seed 0');ax.legend(fontsize=8,loc='upper left')
    fig.suptitle('Linear absolute-stability boundaries |R(hλ)| = 1',fontsize=17)
    fig.supxlabel('This scalar linear diagnostic does not certify nonlinear order. Hard-family and classical boundaries overlap.',fontsize=10)
    return save(fig,'rk_stability',output)


def make_all(data, output='figures'):
    """Generate and export the main RK diagnostic figure collection."""
    style()
    return [f(data,output) for f in [accuracy,convergence,residuals,training,stability]]


def ablation(data, output='figures'):
    """Plot how changing training step scale changes learned condition defects."""
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    factors=sorted(set(r['step_factor'] for r in data['rows']))
    for ax,j,title in zip(axs,[0,1],['Consistency: |Σb − 1|','Second order: |bᵀc − 1/2|']):
        vals=np.array([[abs(r['residuals'][j]) for r in data['rows'] if r['step_factor']==f] for f in factors])
        for k in range(vals.shape[1]):ax.loglog(factors,vals[:,k],color=COLORS['free'],alpha=.25,lw=1)
        ax.fill_between(factors,vals.min(1),vals.max(1),color=COLORS['free'],alpha=.12)
        ax.loglog(factors,np.median(vals,axis=1),'o-',color=COLORS['free'],lw=2)
        ax.set_xticks(factors,[str(f) for f in factors]);ax.set_xlabel('Training step-size multiplier')
        ax.set_ylabel('Absolute residual ↓');ax.set_title(title)
    fig.suptitle('Smaller training steps encourage approximate order conditions',fontsize=16)
    fig.supxlabel('Two-stage performance-only learning; three seeds. Four rollout steps are fixed, so the training horizon also changes.',fontsize=10)
    return save(fig,'rk_step_size_ablation',output)

"""Plots for the focused RK follow-up experiments."""
import numpy as np
import matplotlib.pyplot as plt
from rk_plots import style,save,COLORS,LABELS


def replication(data,output):
    """Plot dataset-level accuracy effects and uncertainty across independent training-data draws."""
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,s in zip(axs,[2,4]):
        for i,mode in enumerate(['free','consistent','hard']):
            stat=next(r for r in data['inference'] if r['stages']==s and r['mode']==mode)
            rows=[r for r in data['replication'] if r['stages']==s and r['mode']==mode]
            y=100*np.array([1-r['test']['rmse']/stat['baseline_rmse'] for r in rows])
            ax.scatter(i+np.linspace(-.13,.13,len(y)),y,color=COLORS[mode],alpha=.6,s=22)
            lo,hi=np.array(stat['bootstrap_95_ci'])*100
            ax.plot([i,i],[lo,hi],color='black',lw=2)
            ax.scatter(i,100*stat['mean_relative_improvement'],marker='D',color='black',s=28,zorder=4)
        ax.axhline(0,color='gray',ls='--');ax.set_xticks(range(3),['Free','Consistency only','Hard order'])
        ax.set_title(f'{s} stages vs '+('Ralston' if s==2 else 'RK4'))
        ax.set_ylabel('Held-out RMSE reduction (%) ↑')
    fig.suptitle('Does the finite-step advantage survive new training datasets?',fontsize=15)
    fig.supxlabel('10 independent training/validation draws; fixed initialization and held-out test set. Black: mean and bootstrap 95% interval.',fontsize=9)
    return save(fig,'rk_extra_replication',output)


def penalty(data,output):
    """Plot accuracy, higher-order defects, and convergence as the soft penalty weight varies."""
    fig,axs=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    weights=data['config']['penalty_weights']
    for mode,color,label in [('soft','#0072B2','Soft only'),('consistent_soft','#A855A0','Exact consistency + soft')]:
        rows=[r for r in data['penalty'] if r['mode']==mode]
        vals=[]
        for w in weights:
            rr=[r for r in rows if r['penalty_weight']==w]
            vals.append([[r['test']['rmse'],max(abs(x) for x in r['residuals'][1:8]),r['convergence']['slope']] for r in rr])
        vals=np.array(vals)
        for j,ax in enumerate(axs):
            ax.plot(weights,np.median(vals[:,:,j],1),'o-',color=color,label=label)
            ax.fill_between(weights,vals[:,:,j].min(1),vals[:,:,j].max(1),color=color,alpha=.15)
            ax.set_xscale('log');ax.set_xlabel('Penalty weight λ')
            if j<2:ax.set_yscale('log')
    for ax,title in zip(axs,['Held-out RMSE ↓','Max. higher-order residual ↓','Small-step convergence slope']):
        ax.set_title(title)
    axs[2].axhline(1,color='gray',ls=':',label='First order');axs[2].axhline(4,color='gray',ls='--',label='Fourth order')
    axs[0].legend(fontsize=9);axs[2].legend(fontsize=8)
    fig.suptitle('Four-stage penalty sweep: accuracy, equations, and refinement',fontsize=15)
    fig.supxlabel('Medians and full ranges across three independent datasets. A finite-range slope is not a proof of formal order.',fontsize=9)
    return save(fig,'rk_extra_penalty',output)


def horizon(data,output):
    """Plot condition defects when training step size varies at a fixed physical horizon."""
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    hs=sorted(set(r['h'] for r in data['fixed_horizon']))
    for j,ax in enumerate(axs):
        vals=np.array([[abs(r['residuals'][j]) for r in data['fixed_horizon'] if r['h']==h] for h in hs])
        ax.loglog(hs,np.median(vals,1),'o-',color=COLORS['free'])
        ax.fill_between(hs,vals.min(1),vals.max(1),alpha=.2,color=COLORS['free'])
        ax.set_xticks(hs,[str(h) for h in hs]);ax.set_xlabel('Training step size h')
        ax.set_ylabel('Absolute residual ↓');ax.set_title(['Consistency: |Σb − 1|','Second order: |bᵀc − 1/2|'][j])
    fig.suptitle('Smaller steps at a fixed training horizon T = 0.8',fontsize=15)
    fig.supxlabel('Two-stage free learning; 4, 8, or 16 rollout steps. Three independent datasets; same parameter draws at each h.',fontsize=9)
    return save(fig,'rk_extra_fixed_horizon',output)

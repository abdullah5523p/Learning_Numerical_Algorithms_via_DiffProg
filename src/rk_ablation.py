"""Training-step-size ablation: same data and optimizer, three initializations."""
import json
from pathlib import Path
import torch
import rk

def run():
    """Run this module’s experiment grid and save numerical results as JSON."""
    torch.set_num_threads(1)
    rows=[]
    for factor in [.25,.5,1.,2.]:
        train,valid=rk.Problems(100),rk.Problems(200)
        train.h*=factor;valid.h*=factor
        for seed in range(3):
            r=rk.fit(2,'free',seed,train,valid)
            A,b=rk.tensor(r['A']),rk.tensor(r['b'])
            r['step_factor']=factor
            r['test']=rk.evaluate(A,b)
            r['convergence']=rk.convergence(A,b)
            rows.append(r)
            print(f"factor={factor} seed={seed} residuals={r['residuals'][:2]}",flush=True)
    result={'rows':rows,'note':'Only h changes; 4-step training horizon changes with it. Three seeds; s=2 free only.'}
    Path('results/rk_ablation.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
if __name__=='__main__': run()

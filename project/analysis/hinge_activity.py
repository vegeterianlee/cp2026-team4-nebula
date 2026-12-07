"""How active is the top-push term? Samples 96-size batches from val logits: share of malware inside the margin, hinge vs BCE.

Run from project/: python analysis/hinge_activity.py [results_dir]  (default kaggle_out/v4/results)
"""
import sys
import numpy as np
R=sys.argv[1] if len(sys.argv)>1 else 'kaggle_out/v4/results'; rng=np.random.default_rng(0)
for c in ('baseline','rank_l0.1_m1'):
    act=[];hv=[];bce=[]
    for s in range(1,11):
        d=np.load(f'{R}/val_logits/{c}_seed{s}_fold0.npz'); y,z=d['y'],d['logits']
        for _ in range(300):
            i=rng.choice(len(y),96,replace=False); yy,zz=y[i],z[i]
            pos,neg=zz[yy>.5],zz[yy<=.5]
            h=np.maximum(0,1-(pos-neg.max())); act.append((h>0).mean()); hv.append(h.mean())
            bce.append(np.mean(np.logaddexp(0,-zz)*yy+np.logaddexp(0,zz)*(1-yy)))
    print(f'{c:14s} val batches: malware inside margin {np.mean(act)*100:.1f}%  hinge mean {np.mean(hv):.3f} (x0.1 = {0.1*np.mean(hv):.4f})  BCE {np.mean(bce):.4f}')

"""Hypothesis 1: where (which FPR) does the rank loss change TPR? Paired diffs over 30 (seed, fold), val and test.

Run from project/: python analysis/fpr_profile.py [results_dir]  (default kaggle_out/v4/results)
"""
import numpy as np,glob,sys
from scipy import stats
from sklearn.metrics import roc_curve
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))); import eval as ev
R=sys.argv[1] if len(sys.argv)>1 else 'kaggle_out/v4/results'
y,fam=ev.load_test(ev.TEST_NPZ)
F=[1e-3,3e-3,1e-2,3e-2,1e-1]
def tprs(yy,s): f,t,_=roc_curve(yy,s); return [t[f<=x][-1] for x in F]
def paired(name, get):
    print(f'\n== {name}: TPR at FPR, base -> rank, paired diff [95% CI] over 30')
    B=[];Rk=[]
    for s in range(1,11):
        for k in range(3):
            yb,sb=get('baseline',s,k); yr,sr=get('rank_l0.1_m1',s,k)
            B.append(tprs(yb,sb)); Rk.append(tprs(yr,sr))
    B=np.array(B);Rk=np.array(Rk);d=Rk-B
    for i,x in enumerate(F):
        m=d[:,i].mean(); se=d[:,i].std(ddof=1)/np.sqrt(30); h=stats.t.ppf(.975,29)*se
        print(f'  FPR {x:<6g} {B[:,i].mean():.4f} -> {Rk[:,i].mean():.4f}  diff {m:+.4f} [{m-h:+.4f},{m+h:+.4f}]')
def val(c,s,k):
    d=np.load(f'{R}/val_logits/{c}_seed{s}_fold{k}.npz'); return d['y'],d['logits']
def test(c,s,k): return y,np.load(f'{R}/logits/{c}_seed{s}_fold{k}.npy')
paired('VAL (paper split, Jan 2022)',val); paired('TEST (Apr 2022)',test)
# batch-max quantile check: simulate batch of 96 from train benign ratio
p=24668/75298; nb=np.random.binomial(96,p,100000); print('\nbenign per batch mean',nb.mean(),'-> batch max ~ top',round(100/(nb.mean()+1),1),'% of benign')

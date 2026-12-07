"""Hypothesis 3: which test benign samples set TPR@1e-3 (top 8 of 8,003), do they recur, and is their 512-token prefix in train?

Run from project/: python analysis/top_false_positives.py [results_dir]  (default kaggle_out/v4/results)
"""
import numpy as np,hashlib,collections,sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))); import eval as ev
from sklearn.metrics import roc_curve
R=sys.argv[1] if len(sys.argv)>1 else 'kaggle_out/v4/results'
te=np.load('data/processed/testset_bpe50k_len4096.npz'); tr=np.load('data/processed/trainset_bpe50k_len4096.npz')
yt,ft=te['y'],te['family']; Xt=te['X'][:,:512]; Xr=tr['X'][:,:512]; yr=tr['y']
H=lambda X:[hashlib.sha1(r.astype(np.int64).tobytes()).hexdigest() for r in X]
hr=collections.defaultdict(list)
for h,l in zip(H(Xr),yr): hr[h].append(int(l))
ht=H(Xt)
ben=np.where(yt==0)[0]; mal=np.where(yt==1)[0]
print('test benign by folder:',dict(collections.Counter(ft[ben])))
def topfp(s):
    thr=np.sort(s[ben])[::-1][7]  # 8 benign above = FPR 1e-3 of 8003
    return ben[s[ben]>=thr]
cnt={c:collections.Counter() for c in ('baseline','rank_l0.1_m1')}
for c in cnt:
    for sd in range(1,11):
        for k in range(3):
            cnt[c].update(topfp(np.load(f'{R}/logits/{c}_seed{sd}_fold{k}.npy')).tolist())
for c,C in cnt.items():
    print(f'\n{c}: {len(C)} distinct benign ever in top-8, appearances {sum(C.values())}')
    top=C.most_common(15)
    print('  top recurring (idx, runs/30, folder, prefix in train?, train labels):')
    for i,n in top: print(f'   {i:6d} {n:2d}/30 {ft[i]:24s} {"yes" if ht[i] in hr else "no ":3s} {hr.get(ht[i],[])[:5]}')
    allidx=list(C)
    print('  folder share:',dict(collections.Counter(ft[allidx])), ' prefix seen in train:', np.mean([ht[i] in hr for i in allidx]).round(3),
          ' seen-as-malware in train:', np.mean([any(hr.get(ht[i],[])) for i in allidx]).round(3))
# base rates
print('\nall test benign: prefix seen in train', np.mean([ht[i] in hr for i in ben]).round(3), ' seen-as-malware', np.mean([any(hr.get(ht[i],[])) for i in ben]).round(3))
print('all test malware: prefix seen in train', np.mean([ht[i] in hr for i in mal]).round(3))
# missed malware at threshold: are they unseen?
s=np.mean([np.load(f'{R}/logits/baseline_seed{sd}_fold{k}.npy') for sd in range(1,11) for k in range(3)],0)
thr=np.sort(s[ben])[::-1][7]; miss=mal[s[mal]<thr]; hit=mal[s[mal]>=thr]
print('malware (30-run mean score) missed at FPR1e-3:',len(miss),' prefix-seen-in-train missed',np.mean([ht[i] in hr for i in miss]).round(3),' detected',np.mean([ht[i] in hr for i in hit]).round(3))
print('missed by family:',{f:round(np.mean(s[mal][ft[mal]==f]<thr),2) for f in sorted(set(ft[mal]))})

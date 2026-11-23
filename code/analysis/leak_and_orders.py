import sys, json, glob, re, itertools, numpy as np
sys.argv=['x','fastwam_heldout_fixedH','robometer_4b']
src=open('stop_retry.py').read().split("K = list(eps)")[0]; exec(src)
# base task per instance for within-task AUROC
L=json.load(open('/mnt/nas/ishneet/qplan/data/rollouts/fastwam_heldout_fixedH/oracle_labels.json'))
base={(v['task_id'],v['trial']):v['base'] for v in L.values()}
def auroc(keys,score,lab):
    num=den=0
    for b in set(base[k] for k in keys):
        ks=[k for k in keys if base[k]==b]; P=[score[k] for k in ks if lab[k]]; N=[score[k] for k in ks if not lab[k]]
        for p in P:
            for n in N: den+=1; num+= 1 if p>n else (0.5 if p==n else 0)
    return num/den
keys=[k for k in eps if k in base]
once={k:eps[k]['tr'].any() for k in keys}; end={k:eps[k]['tr'][-1] for k in keys}
fixed={k:eps[k]['s'][-1]+eps[k]['g'][-1] for k in keys}
def term_score(e):
    if e['tr'].any():
        fs=int(np.argmax(e['tr']))+1; i=int(np.searchsorted(e['t'],fs)); i=min(i,len(e['t'])-1)   # first prefix at/after first success
    else: i=len(e['t'])-1
    return e['s'][i]+e['g'][i], e['t'][i]
term={k:term_score(eps[k])[0] for k in keys}; tlen={k:term_score(eps[k])[1] for k in keys}
print('Robometer (prog+succ) within-task AUROC, FastWAM held-out, label=success_once:')
print('  emulated success-terminated video: %.3f'%auroc(keys,term,once))
print('  fixed-horizon 700 video          : %.3f'%auroc(keys,fixed,once))
print('  length-only on terminated videos : %.3f'%auroc(keys,{k:-tlen[k] for k in keys},once))
print('  fixed-horizon vs success_at_end   : %.3f'%auroc(keys,fixed,end))
# retry averaged over all 6 attempt orders
inst={}
for (t,k),e in eps.items(): inst.setdefault(t,{})[k]=e
full={t:d for t,d in inst.items() if len(d)==3}
for nm,thr,k_,h in (("succ>0.5",.5,1,"s"),):
    pass
def full_score(e): return e['s'][-1]
for lab in ('end','once'):
    f=(lambda e:e['tr'][-1]) if lab=='end' else (lambda e:e['tr'].any())
    r=[];a=[]
    for perm in itertools.permutations(range(3)):
        res=[];att=[]
        for d in full.values():
            for j,idx in enumerate(perm):
                e=d[idx]
                if full_score(e)>0.5 or j==2: res.append(f(e)); att.append(j+1); break
        r.append(np.mean(res)); a.append(np.mean(att))
    first=np.mean([np.mean([f(d[i]) for i in range(3)]) for d in full.values()])
    print(f'[{lab}] retry (final-prefix succ>0.5) averaged over 6 orders: {np.mean(r):.3f} (range {min(r):.3f}-{max(r):.3f}), attempts {np.mean(a):.2f}; mean single attempt {first:.3f}')

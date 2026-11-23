import sys; sys.argv=['x', sys.argv[1], sys.argv[2] if len(sys.argv)>2 else 'robometer_4b']
src=open('stop_retry.py').read().split("K = list(eps)")[0]; exec(src)
import numpy as np
inst={}
for (t,k),e in eps.items(): inst.setdefault(t,{})[k]=e
full={t:d for t,d in inst.items() if len(d)==3}; ids=sorted(full); A=ids[::2]; B=ids[1::2]
# check-level calibration: at each prefix check, P(env success at t) vs score bins
S=[];G=[];Y=[]
for e in eps.values():
    for i,t in enumerate(e['t']): S.append(e['s'][i]); G.append(e['g'][i]); Y.append(e['tr'][t-1])
S,G,Y=map(np.array,(S,G,Y))
for nm,x in (('succ',S),('prog',G)):
    qs=np.quantile(x,[0,.5,.8,.9,.95,.98,1])
    print(nm,'quantiles',np.round(qs,3))
    for lo,hi in zip(qs[:-1],qs[1:]):
        m=(x>=lo)&(x<=hi); print(f'   [{lo:.3f},{hi:.3f}] P(success now)={Y[m].mean():.3f} n={m.sum()}')
def ev(ids_,thr,k,h):
    o=[]
    for t in ids_:
        e=full[t][0]; st=stop_step(e,thr,k,h); o.append(outcome(e,st))
    return np.mean(o)
grid=[(thr,k,h) for h in ('s','g') for thr in (np.quantile(S if h=='s' else G,q) for q in (.5,.7,.8,.9,.95,.97,.99)) for k in (1,2,3)]
best=max(grid,key=lambda r:ev(A,*r))
print('best rule on half A', best, 'A %.3f'%ev(A,*best), '-> half B %.3f'%ev(B,*best))
print('fixed T=520 on B %.3f, at 700 on B %.3f, best fixed T on A applied to B:'%(np.mean([full[t][0]['tr'][519] for t in B]),np.mean([full[t][0]['tr'][-1] for t in B])))
fx={T:np.mean([full[t][0]['tr'][T-1] for t in A]) for T in range(50,701,10)}; bT=max(fx,key=fx.get)
print('  T=%d: B %.3f ; once on B %.3f'%(bT,np.mean([full[t][0]['tr'][bT-1] for t in B]),np.mean([full[t][0]['tr'].any() for t in B])))

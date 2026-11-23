import json, glob, re, numpy as np
from itertools import combinations
R="/mnt/nas/ishneet/qplan/data/rollouts/fastwam_heldout_fixedH"
tr={}
for f in glob.glob(f"{R}/**/*.npz", recursive=True):
    m=re.search(r"task(\d+)[/_]trial(\d+)",f)
    if m: tr[(int(m.group(1)),int(m.group(2)))]=np.load(f,allow_pickle=True)["success_trace"].astype(bool)
def sc(model,key):
    d={}
    for k in tr:
        try: d[k]=json.load(open(f"{R}/reward_scores/trial{k[1]}/{model}/jobs/full_{k[0]}.json"))["comps"][key]
        except FileNotFoundError: pass
    return d
T=sc("topreward_32b","yn"); Ts=sc("topreward_32b","s_top"); P=sc("robometer_4b","prog_last"); S=sc("robometer_4b","succ_last")
keys=[k for k in tr if k in T]
def rank(d): v=np.array([d[k] for k in keys]); r=v.argsort().argsort()/len(v); return dict(zip(keys,r))
E={k:rank(T)[k]+rank(P)[k] for k in keys}; E3={k:rank(T)[k]+rank(P)[k]+rank(Ts)[k]+rank(S)[k] for k in keys}
inst=sorted({t for (t,j) in keys if all((t,i) in T for i in range(3))})
for lab,fn in (("end",lambda v:v[-1]),("once",lambda v:v.any())):
    first=np.mean([fn(tr[(t,0)]) for t in inst]); orc=np.mean([max(fn(tr[(t,j)]) for j in range(3)) for t in inst])
    print(f"[{lab}] n_inst {len(inst)} first {first:.3f} oracle {orc:.3f}")
    for nm,d in (("TOPReward yn",T),("Robometer prog",P),("rank-sum TOP+Robo",E),("rank-sum all 4",E3)):
        allv=np.array([d[(t,j)] for t in inst for j in range(3)]); thr=np.quantile(allv,.5); res=[]
        for t in inst:
            for j in range(3):
                if d[(t,j)]>thr or j==2: res.append(fn(tr[(t,j)])); break
        num=den=0
        for t in inst:
            for a,b in combinations(range(3),2):
                ya,yb=fn(tr[(t,a)]),fn(tr[(t,b)])
                if ya!=yb:
                    p,n=((t,a),(t,b)) if ya else ((t,b),(t,a)); den+=1; num+=d[p]>d[n]
        print(f"   {nm:18s} retry>median {np.mean(res):.3f} (+{100*(np.mean(res)-first):.1f}) | pair acc {num/den:.3f} ({den} pairs)")

import json, glob, re, numpy as np
R="/mnt/nas/ishneet/qplan/data/rollouts/fastwam_heldout_fixedH"
tr={}
for f in glob.glob(f"{R}/**/*.npz", recursive=True):
    m=re.search(r"task(\d+)[/_]trial(\d+)",f)
    if m:
        z=np.load(f,allow_pickle=True); tr[(int(m.group(1)),int(m.group(2)))]=z["success_trace"].astype(bool)
def sc(model,key):
    d={}
    for (t,k) in tr:
        try: d[(t,k)]=json.load(open(f"{R}/reward_scores/trial{k}/{model}/jobs/full_{t}.json"))["comps"][key]
        except FileNotFoundError: pass
    return d
S={"TOPReward s_top":sc("topreward_32b","s_top"),"TOPReward yn":sc("topreward_32b","yn"),"Robometer succ":sc("robometer_4b","succ_last"),"Robometer prog":sc("robometer_4b","prog_last")}
inst=sorted({t for (t,k) in tr if all((t,j) in S["TOPReward s_top"] for j in range(3))})
print("instances with all 3 TOPReward scores:",len(inst))
for lab,fn in (("end",lambda v:v[-1]),("once",lambda v:v.any())):
    first=np.mean([fn(tr[(t,0)]) for t in inst]); orc=np.mean([max(fn(tr[(t,j)]) for j in range(3)) for t in inst])
    print(f"[{lab}] first {first:.3f} oracle {orc:.3f}")
    for nm,d in S.items():
        allv=np.array([d[(t,j)] for t in inst for j in range(3)])
        for q in (.3,.5):
            thr=np.quantile(allv,q); res=[];att=[]
            for t in inst:
                for j in range(3):
                    if d[(t,j)]>thr or j==2: res.append(fn(tr[(t,j)])); att.append(j+1); break
            print(f"   {nm:15s} >q{int(q*100)}: {np.mean(res):.3f} attempts {np.mean(att):.2f}  (+{100*(np.mean(res)-first):.1f} pts, {100*(np.mean(res)-first)/max(orc-first,1e-9):.0f}% of headroom)")

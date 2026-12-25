"""Source-only visual comparison at a fixed stop with explicit false-approval accounting."""
from pathlib import Path
import argparse
import json
import numpy as np
from cases import HERE,TARGETS,SOURCES,SPLITS
from verify_render import TICKS
from override_report import centered
from readout import regress
from roboeval_timing import write_json


def threshold(x,y,mode):
    if not np.isfinite(x).all() or y.all() or not y.any():
        raise ValueError("Expected both outcomes and finite scores")
    if mode=="retain95":
        # Largest cutoff still keeping at least 95% of successful calibration starts.
        return float(np.sort(x[y])[int(y.sum())//20])
    if mode!="balanced":
        raise ValueError(mode)
    def quality(t):
        good=int((x[y]>=t).sum())
        bad=int((x[~y]<t).sum())
        return (good*int((~y).sum())+bad*int(y.sum()),good)
    return float(max(np.unique(x),key=quality))


def kernel_motion(maps,i):
    # Per camera: average, strongest tile, high percentiles, and area visibly moving.
    x=maps[:,:i].reshape(len(maps),i,3,-1).astype(float)
    blocks=[x.mean(-1),x.max(-1),np.quantile(x,.99,axis=-1),np.quantile(x,.95,axis=-1),
            (x>10).mean(-1)*255.]
    z=np.concatenate([np.log1p(b).reshape(len(x),-1) for b in blocks],axis=1)
    return z@z.T


def head_motion(maps):
    x=maps[:,:2,0].reshape(len(maps),2,-1).astype(float)
    x=x-np.median(x,axis=2,keepdims=True)
    first,last=np.partition(x,-4,axis=-1)[:,:,-4:].mean(-1).T
    area=(x>10).sum(-1)
    return dict(head_early=-first,head_late=-last,head_peak=-np.maximum(first,last),
                head_ratio=-last/(1+first),head_growth=area[:,0]-area[:,1])


def read_data(directory,skip_rbm=False):
    rows=json.loads((directory/"trials.json").read_text())
    expected={f"{task}_{seed}_r0":(task,split) for split,(start,n) in SPLITS.items()
              for task in (TARGETS if split=="fresh" else SOURCES) for seed in range(start,start+n)}
    if len(rows)!=len(expected) or {r["tag"]:(r["task"],r["split"]) for r in rows}!=expected:
        raise ValueError("Bad data split")
    if any(len(r["hold"])!=100 or r["held"]!=(r["hold"][-1]=="1") for r in rows):
        raise ValueError("Wrong endpoint")
    with np.load(directory/"features.npz") as f:
        if f["tags"].tolist()!=[r["tag"] for r in rows] or tuple(f["times"])!=TICKS:
            raise ValueError("Mixed scenes")
        gram=f["gram"].reshape(4,len(rows),4,len(rows))
        motion=f["motion"]
    rbm=None
    if not skip_rbm:
        readings=json.loads((directory/"rewards.json").read_text())
        rbm=np.array([readings[r["tag"]]["values"] for r in rows])
    return rows,gram,motion,rbm


def scores(gram,maps,rbm,elapsed,train,targets):
    # Only the masked training outcomes enter any fit.
    n=len(train)
    y=targets[train].astype(float)
    def ridge(*ks):
        return regress(sum(ks)/len(ks),train,y)
    out={"time":elapsed,"accept_all":np.ones(n)}
    out.update(head_motion(maps))
    for i,tick in enumerate(TICKS):
        cur=gram[i,:,i,:]
        k=centered(cur,train)
        out[f"latest_{tick}"]=ridge(k)
        # Apply the stop-time fit unchanged to each later view.
        if i:
            together=np.block([[gram[0,:,0,:],gram[0,:,i,:]],[gram[i,:,0,:],cur]])
            frozen=centered(together,np.r_[train,np.zeros(n,bool)])
            out[f"fixed_{tick}"]=regress(frozen,np.r_[train,np.zeros(n,bool)],y)[n:]
        else:
            out["fixed_0"]=out["latest_0"]
        if rbm is not None:
            out[f"rbm_{tick}"]=rbm[:,i]
            if i:
                out[f"rbm_two_{tick}"]=np.minimum(rbm[:,i-1],rbm[:,i])
        if i:
            delta=cur+gram[0,:,0,:]-gram[0,:,i,:]-gram[i,:,0,:]
            kd=centered(delta,train)
            km=centered(kernel_motion(maps,i),train)
            out[f"motion_{tick}"]=-maps[:,:i].max((1,2,3,4)).astype(float)
            out[f"recent_motion_{tick}"]=-maps[:,i-1].max((1,2,3)).astype(float)
            out[f"motion_fit_{tick}"]=ridge(km)
            out[f"change_{tick}"]=ridge(k,kd)
            out[f"combined_{tick}"]=ridge(k,kd,km)
            out[f"two_{tick}"]=np.minimum(out[f"fixed_{TICKS[i-1]}"],out[f"fixed_{tick}"])
    return out


def stats(keep,held,at_stop):
    fp=int((keep & ~held).sum())
    fn=int((~keep & held).sum())
    return dict(n=int(len(keep)),good=int(held.sum()),bad=int((~held).sum()),
                bad_approved=fp,good_rejected=fn,good_approved=int(held.sum())-fn,
                caught_loss=int((~keep & ~held & at_stop).sum()),
                caught_incomplete=int((~keep & ~held & ~at_stop).sum()),
                rejected_settled=int((~keep & held & ~at_stop).sum()))


def report(rows,gram,maps,rbm):
    task=np.array([r["task"] for r in rows])
    split=np.array([r["split"] for r in rows])
    time=np.array([r["time"]/r["limit"] for r in rows])
    y=np.array([r["held"] for r in rows])
    z=np.array([r["at_stop"] for r in rows])
    fresh=split=="fresh"
    configs={}
    results={}
    for label in ("omitted","known"):
        choices={mode:{} for mode in ("balanced","retain95")}
        configs[label]={}
        for omit in (list(TARGETS) if label=="omitted" else [None]):
            source=(task!=omit) if omit else np.ones(len(rows),bool)
            train=source & (split=="train")
            cal=source & (split=="calibration")
            dest=fresh & (task==omit) if omit else fresh
            if (train.sum(),cal.sum(),dest.sum())!=((112,42,16) if omit else (128,48,64)):
                raise ValueError("Split size")
            values=scores(gram,maps,rbm,time,train,y)
            setup=configs[label][omit or "all"]=dict(n_train=int(train.sum()),n_cal=int(cal.sum()),
                train_loss=int((train & z & ~y).sum()),cal_bad=int((cal & ~y).sum()),cuts={})
            for mode,cs in choices.items():
                cuts=setup["cuts"][mode]={}
                for name,score in values.items():
                    ref="fixed_0" if name.startswith("fixed_") else name
                    cut=threshold(values[ref][cal],y[cal],mode)
                    cuts[name]=cut
                    cs.setdefault(name,np.zeros(len(rows),bool))[dest]=score[dest]>=cut
                for d in ("rbm","two"):
                    if d=="rbm" and rbm is None:
                        continue
                    stem="rbm" if d=="rbm" else "fixed"
                    cs.setdefault(d+"_both_fixed",np.zeros(len(rows),bool))[dest]=(
                        (values[stem+"_5"][dest]>=cuts[stem+"_0"]) &
                        (values[stem+"_10"][dest]>=cuts[stem+"_0"]))
                if rbm is not None:
                    cs.setdefault("rbm_fixed_10",np.zeros(len(rows),bool))[dest]=values["rbm_10"][dest]>=cuts["rbm_0"]
                    cs.setdefault("head_and_rbm",np.zeros(len(rows),bool))[dest]=(
                        cs["head_late"][dest] & cs["rbm_10"][dest])
        results[label]={}
        for mode,cs in choices.items():
            records=[dict(tag=rows[i]["tag"],held=bool(y[i]),at_stop=bool(z[i]),
                         approve={k:bool(v[i]) for k,v in cs.items()}) for i in np.flatnonzero(fresh)]
            groups={}
            for name in ("all",*TARGETS):
                mask=fresh if name=="all" else (fresh & (task==name))
                table={}
                for method,keep in cs.items():
                    s=stats(keep[mask],y[mask],z[mask])
                    for other in ("latest_10","fixed_0"):
                        wins=int((mask & (keep==y) & (cs[other]!=y)).sum())
                        losses=int((mask & (keep!=y) & (cs[other]==y)).sum())
                        s["vs_"+other]=[wins,losses]
                    table[method]=s
                groups[name]=table
            results[label][mode]=dict(groups=groups,records=records)
    return dict(settings=configs,results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=HERE/"evidence")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skip-rbm",action="store_true")
    args=p.parse_args()
    result=report(*read_data(args.input,args.skip_rbm))
    write_json(args.output,result)
    for method in result["results"]["known"]["balanced"]["groups"]["all"]:
        print(method,end=" ")
        for label in ("omitted","known"):
            for mode in ("balanced","retain95"):
                s=result["results"][label][mode]["groups"]["all"][method]
                print(f"{s['bad_approved']}/{s['good_rejected']}",end=" ")
        print()

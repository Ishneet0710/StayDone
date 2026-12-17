"""Five-example visual transition test. Same references and cuts as the earlier YAM analysis."""
import argparse
import json
from pathlib import Path
import numpy as np
from cases import HERE
from recorded_report import evaluate
from roboeval_timing import write_json

DEST=HERE/"evidence"
RESULTS=HERE/"results"
N=50
IN_FRAME=np.arange(64,192)  # central eight rows of the nine-row unpadded picture


def rgb_archive(root,task,dest):
    names=sorted(p.stem for p in (root/"clips").glob(task+"-*.npz"))
    x=[]
    for name in names:
        with np.load(root/"clips"/(name+".npz")) as f:
            x.append(f["images"][[0,-1]])
    a=np.stack(x,axis=1).astype(np.float32)/255
    # Average RGB per aligned spatial patch. The unpadded 16:9 picture begins at row 49.
    tiles=a.reshape(2,N,16,14,16,14,3).mean((3,5))
    crop=a[:,:,146:162,184:215,:].mean((2,3,4))
    np.savez_compressed(dest/(task+"_rgb.npz"),names=names,tiles=tiles,brightness=crop)


def kernels(task):
    with np.load(DEST/(task+".npz")) as f:
        names=f["names"].tolist()
        i,j=np.triu_indices(2*N)
        dino=np.empty((256,2*N,2*N),float)
        dino[:,i,j]=f["dino"]
        dino[:,j,i]=f["dino"]
    np.testing.assert_allclose(np.diagonal(dino,axis1=1,axis2=2),1.,atol=1e-5)
    with np.load(DEST/(task+"_rgb.npz")) as f:
        if names!=f["names"].tolist():
            raise ValueError("Mixed footage")
        rgb=f["tiles"].transpose(2,3,0,1,4).reshape(256,2*N,3).astype(float)
        brightness=f["brightness"]
    return names,dict(dino=dino,rgb=rgb@rgb.transpose(0,2,1)),brightness


def project(g,ref):
    # Compute dot products with a mean difference of reference patch features.
    if len(np.unique(ref))!=5 or (ref<0).any() or (ref>=N).any():
        raise ValueError("Need five references")
    delta=g[:,:,ref+N]-g[:,:,ref]
    agreement=delta[:,ref+N]-delta[:,ref]
    rank=(agreement.sum((1,2))-np.trace(agreement,axis1=1,axis2=2))/20.
    chosen=IN_FRAME[np.argsort(-rank[IN_FRAME],kind="stable")[:12]]
    p=delta.mean(-1)
    change=p[:,N:]-p[:,:N]
    zero=np.zeros(N)
    return dict(local=(change[chosen].mean(0),zero),
                final=(p[chosen,N:].mean(0),p[chosen,:N].mean(0)),
                whole=(change[IN_FRAME].mean(0),zero)),chosen


def score(task,mat,brightness,ref):
    scores={}
    patches={}
    for kind,g in mat.items():
        d,select=project(g,ref)
        scores.update({kind+"_"+name:pair for name,pair in d.items()})
        patches[kind]=select.tolist()
    if task=="drawer":
        scores["manual"]=(brightness[0]-brightness[1],np.zeros(N))
    return scores,patches


def split(names,task,labels):
    data=json.loads((RESULTS/"reference.json").read_text())[task]
    ref,cal=[np.array([names.index(k) for k in data[field]]) for field in ("references","calibration")]
    used=np.r_[ref,cal]
    if len(np.unique(used))!=14 or not labels[used].all() or any("pi05" not in names[i] for i in used):
        raise ValueError("Bad examples")
    return ref,cal


def summarize(task):
    names,mat,b=kernels(task)
    by_id={r["id"]:r for policy in ["pi05","gr00t"] for r in
           json.loads((RESULTS/(task+"-"+policy+".json")).read_text())}
    if set(names)!=set(by_id) or len(names)!=N:
        raise ValueError(task)
    y=np.array([by_id[k]["human_outcome"]=="success" for k in names])
    pi=np.array(["pi05" in k for k in names])
    ref,cal=split(names,task,y)
    decision,patches=score(task,mat,b,ref)
    held=pi.copy()
    held[np.r_[ref,cal]]=False
    groups={"pi05":held,"gr00t":~pi}
    if task=="drawer":
        groups["gr00t_after_drop"]=(~pi)&np.array([bool(by_id[k]["subtasks"]["3"]) for k in names])
    stats={}
    for method,(x,start) in decision.items():
        cut=float(x[cal].min())
        passed=x>=cut
        g={name:dict(**evaluate(y[m],passed[m],x[m]),start_approved=int((start[m]>=cut).sum()),
                accepted_ids=[names[i] for i in np.flatnonzero(m & passed)]) for name,m in groups.items()}
        stats[method]=dict(cut=cut,groups=g,scores=dict(zip(names,map(float,x))))
    # Changing only which previously known positives were used is a sensitivity check.
    rng=np.random.default_rng(8610015)
    sens={}
    for i in range(100):
        choice=rng.permutation(np.flatnonzero(pi & y))
        fit,valid=choice[:5],choice[5:14]
        eval_pi=pi.copy()
        eval_pi[choice[:14]]=False
        values,_=score(task,mat,b,fit)
        for method,(x,start) in values.items():
            cut=float(x[valid].min())
            passed=x>=cut
            slot=sens.setdefault(method,{})
            for name,m in [("pi05",eval_pi),("gr00t",~pi)]:
                record=slot.setdefault(name,[])
                record.append([int((y&m&passed).sum()),int((~y&m&passed).sum()),int((m&(start>=cut)).sum())])
    compact={}
    for method,groups in sens.items():
        compact[method]={k:dict(q10_median_q90=np.quantile(v,[.1,.5,.9],axis=0).tolist(),
                         all_successes_kept=sum(a==int(y[~pi].sum() if k=="gr00t" else y[pi].sum()-14)
                                                for a,bad,s in v)) for k,v in groups.items()}
    return dict(reference=[names[i] for i in ref],calibration=[names[i] for i in cal],chosen=patches,
                results=stats,sensitivity=compact)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rgb",type=Path)
    p.add_argument("--output",type=Path,default=DEST/"camera.json")
    args=p.parse_args()
    if args.rgb:
        for task in ["cups","drawer"]:
            rgb_archive(args.rgb,task,DEST)
    report={task:summarize(task) for task in ["cups","drawer"]}
    for task,r in report.items():
        for name,d in r["results"].items():
            print(task,name,[(k,v["kept_good"],v["accepted_bad"],v["start_approved"])
                             for k,v in d["groups"].items()])
    write_json(args.output,report)

"""Cross-check settling physics and an existing verifier without refitting its cutoffs."""
from pathlib import Path
import gzip
import json
import numpy as np
from cases import HERE
from verify_model import stats
from roboeval_timing import write_json


def legacy(directory):
    with gzip.open(directory/"records.json.gz") as f:
        files=json.load(f)
    acc=json.loads((directory/"acceptance.json").read_text())
    d,=[v for k,v in files.items() if k.endswith("/settle.json")]
    assert d["times"]==[0,5,20,100]
    trials=d["records"]
    if len(trials)!=64:
        raise ValueError("Unexpected size")
    y=np.array([r["end"] for r in trials.values()])
    report={}
    for method in ("seen_indexed_held","seen_indexed_now","heldout_shared_held","heldout_shared_now","seen_shared_held"):
        keeps=[]
        for tag,r in trials.items():
            if "indexed" in method:
                t=acc["methods"][method.removeprefix("seen_")]["0"]["threshold"]
            else:
                task=tag.split("_")[0]
                t=acc["transfer"][method]["0"]["tasks"][task]["threshold"]
            keeps.append(np.asarray(r[method]["scores"])>=t)
        x=np.stack(keeps)
        decisions={str(t):x[:,i] for i,t in enumerate(d["times"])}
        decisions["both_0_5"]=x[:,0]&x[:,1]
        decisions["either_0_5"]=x[:,0]|x[:,1]
        decisions["two_of_three"]=x[:,:3].sum(1)>=2
        report[method]={name:dict(bad_approved=int((v&~y).sum()),good_rejected=int((~v&y).sum()))
                        for name,v in decisions.items()}
    return dict(n=len(y),good=int(y.sum()),bad=int((~y).sum()),results=report)


def timing(rows):
    groups={}
    for split in ("source","fresh"):
        all_rows=[r for r in rows if (r["split"]=="fresh")== (split=="fresh")]
        out={}
        for task in ["all",*sorted({r["task"] for r in all_rows})]:
            group=[r for r in all_rows if task=="all" or task==r["task"]]
            flag=np.array([[r["at_stop"]]+[k=="1" for k in r["hold"]] for r in group])
            out[task]={str(t):stats(flag[:,t],flag[:,100],flag[:,0]) for t in (0,5,10,20,40)}
        groups[split]=out
    return groups


if __name__=="__main__":
    ev=HERE/"evidence"
    write_json(ev/"archive.json",dict(
        older_camera=legacy(HERE.parent/"overnight_2026_12_14"/"results"),
        physics=timing(json.loads((ev/"trials.json").read_text()))))

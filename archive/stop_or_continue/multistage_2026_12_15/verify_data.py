"""Build a portable numerical archive with no images. The Gram matrix preserves linear fits."""
import argparse
from pathlib import Path
import json
import numpy as np
from cases import HERE,PROMPTS
from readout import read_rows,folder
from verify_render import TICKS,VIEWS
from roboeval_timing import write_json


def pack(root,dest):
    rows=read_rows(root)
    loc=folder(root,"verify",(HERE/"verify.id").read_text().strip())
    table=[]
    clips=[]
    tiles=[]
    for r in rows:
        tag=r["tag"]
        t=r["rules"]["cap_4"]
        b=r["holds"][str(t)]
        rec=json.loads((loc/"verified"/(tag+".json")).read_text())
        if (rec["step"]!=t or rec["tag"]!=tag or rec["checkpoint"]!=b["checkpoint_fingerprint"]
                or rec["reset"]!=r["positions"] or rec["hold"]!=b["hold"] or rec["mae"]>1):
            raise ValueError("Wrong simulation "+tag)
        with np.load(loc/"features"/(tag+".npz")) as f:
            if tuple(f["idx"])!=TICKS or tuple(f["cams"])!=VIEWS or f["feat"].shape!=(4,51,768):
                raise ValueError("Wrong features "+tag)
            clips.append(f["feat"].reshape(4,-1))
        with np.load(loc/"verified"/(tag+".npz")) as f:
            if f["tiles"].shape!=(3,3,32,32):
                raise ValueError("Motion map layout")
            tiles.append(f["tiles"])
        table.append(dict(tag=tag,split=r["split"],task=r["task"],time=t,limit=r["limit"],
            held=b["end"],at_stop=b["pred_at_stop"],hold=b["hold"],rgb_mae=rec["mae"]))
    if len(table)!=240 or len({r["tag"] for r in table})!=240:
        raise ValueError("Unexpected count")
    x=np.stack(clips).transpose(1,0,2).reshape(960,-1).astype(np.float64)
    gram=x@x.T
    mats=np.stack(tiles)
    if not np.isfinite(gram).all() or not np.isfinite(mats).all():
        raise ValueError("Invalid measurements")
    dest.mkdir(parents=True,exist_ok=True)
    write_json(dest/"trials.json",table)
    np.savez_compressed(dest/"features.npz",tags=[r["tag"] for r in table],times=TICKS,gram=gram,motion=mats)
    print(len(table),"scenes, max mean rendering difference",max(r["rgb_mae"] for r in table))


def rewards(root,dest):
    judge=folder(root,"judge",(HERE/"judge.id").read_text().strip())
    table=json.loads((dest/"trials.json").read_text())
    records={}
    for r in table:
        tag=r["tag"]
        s=json.loads((judge/"scores"/(tag+".json")).read_text())
        if (s["t"]!=r["time"] or s["tag"]!=tag or s["goal"]!=PROMPTS[r["task"]]
                or len(s["values"])!=4 or not np.isfinite(s["values"]).all()):
            raise ValueError(tag)
        records[tag]=s
    if len(records)!=240 or len({s["digest"] for s in records.values()})!=240:
        raise ValueError("Missing or identical videos")
    write_json(dest/"rewards.json",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    p.add_argument("--dest",type=Path,default=HERE/"evidence")
    p.add_argument("--rewards",action="store_true")
    a=p.parse_args()
    (rewards if a.rewards else pack)(a.runs,a.dest)

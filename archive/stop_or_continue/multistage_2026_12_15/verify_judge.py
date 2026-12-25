"""Robometer history matched across delays. Change only the final camera image."""
import sys
import json
from pathlib import Path
import hashlib
import numpy as np
from cases import HERE, TARGETS, SOURCES, episodes, path_for, PROMPTS
from roboeval_timing import write_json


def prefix(x,ticks,t):
    # Seven strictly earlier observations, fixed even when the last image is delayed.
    n=int(np.searchsorted(ticks,t))
    if n<1 or not np.all(np.asarray(ticks[:n])<t):
        raise ValueError("Missing pre-stop context")
    return x[np.rint(np.linspace(0,n-1,7)).astype(int)]


def run(out,checkpoint):
    from score import Scorer
    scorer=Scorer(checkpoint)
    src=Path("runs")/("sd860-verify-"+(HERE/"verify.id").read_text().strip())
    for split in ("calibration","fresh","train"):
        for task in TARGETS if split=="fresh" else SOURCES:
            run=path_for(task,split)
            for ep in episodes(task,split):
                tag=ep["cont"]["tag"]
                row=json.loads((src/"verified"/(tag+".json")).read_text())
                t=row["step"]
                with np.load(run/"frames"/(tag+".npz")) as f:
                    before=prefix(f["head"],f["t"],t)
                with np.load(src/"frames"/(tag+".npz")) as f:
                    x=f["head"]
                    if f["t"].tolist()!=[0,5,10,20] or x.shape!=(4,3,256,256):
                        raise ValueError(tag)
                values=[]
                for i,frame in enumerate(x):
                    clip=np.concatenate([before,frame[None]]).transpose(0,2,3,1).copy()
                    value,_=scorer(clip,PROMPTS[task],tag+"-"+str(i))
                    values.append(float(value))
                write_json(out/(tag+".json"),dict(tag=tag,t=t,goal=PROMPTS[task],values=values,
                    digest=hashlib.sha256(before.tobytes()+x.tobytes()).hexdigest()))
                print(tag,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])

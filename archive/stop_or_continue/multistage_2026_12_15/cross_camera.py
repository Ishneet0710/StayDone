"""Extract scores using the same camera verifier with task-specific demonstration images."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from transformers import Dinov2Model
from camera_verifier import CameraVerifier,image_tokens,rgb_tokens
from cases import HERE,TARGETS,path_for,SPLITS


def run(model,out):
    encoder=Dinov2Model.from_pretrained(model,local_files_only=True).eval().cuda()
    refs=json.loads((HERE/"sim_examples.json").read_text())
    root=Path("runs")/("sd860-verify-"+(HERE/"verify.id").read_text().strip())
    record={}
    for task in TARGETS:
        images=[]
        names=[]
        for phase,(first,count) in SPLITS.items():
            base=path_for(task,phase)
            for seed in range(first,first+count):
                tag=f"{task}_{seed}_r0"
                with np.load(base/"frames"/(tag+".npz")) as f:
                    if f["t"][0]!=10:
                        raise ValueError(tag)
                    origin=f["head"][0]
                with np.load(root/"frames"/(tag+".npz")) as f:
                    if f["t"].tolist()!=[0,5,10,20]:
                        raise ValueError(tag)
                    y=f["head"]
                for frame in [origin,*y]:
                    raw=Image.fromarray(frame.transpose(1,2,0))
                    images.append(np.asarray(raw.resize((224,224),Image.Resampling.BILINEAR)))
                names.append(tag)
        if len(names)!=38:
            raise ValueError("Wrong count")
        rf=[names.index(k) for k in refs[task]["ref"]]
        cal=[names.index(k) for k in refs[task]["cal"]]
        frame_batch=np.stack(images)
        methods={}
        for kind,x in [("dino",image_tokens(frame_batch,encoder)),("rgb",rgb_tokens(frame_batch))]:
            z=x.reshape(len(names),5,256,-1)
            for variant in ("local","whole","goal","local_goal"):
                m=CameraVerifier.fit(z[rf,0],z[rf,3],z[cal,3],variant)
                scores=m.score(x).reshape(len(names),5)
                methods[kind+"_"+variant]=dict(cutoff=m.cutoff,patches=m.patches.tolist(),
                                              values=dict(zip(names,scores.tolist())))
        record[task]=methods
        print(task,len(names),flush=True)
    (out/"sim_camera.json").write_text(json.dumps(record,allow_nan=False,sort_keys=True)+"\n")


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]))

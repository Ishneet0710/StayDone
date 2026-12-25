"""Fit with successful camera images only. Save scores at fixed clock ticks for offline evaluation."""
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Model
from camera_verifier import CameraVerifier,image_tokens,rgb_tokens


def jpeg(image):
    stream=io.BytesIO()
    Image.fromarray(image).save(stream,format="JPEG",quality=95,subsampling=0)
    return np.array(Image.open(io.BytesIO(stream.getvalue())).convert("RGB"))


def observations(path):
    with np.load(path) as f:
        n,t,o,data=int(f["frames"]),f["ticks"],f["offsets"],f["data"]
    if not np.array_equal(t,np.arange(0,n,15)) or len(o)!=len(t)+1 or o[-1]!=len(data):
        raise ValueError("Inconsistent camera clock")
    return np.stack([np.array(Image.open(io.BytesIO(data[i:j].tobytes())).convert("RGB"))
                     for i,j in zip(o[:-1],o[1:])])


def pairs(root,names):
    frames=[]
    for name in names:
        with np.load(root/(name+".npz")) as f:
            frames.append(f["images"][[0,-1]])
    return np.stack(frames,axis=1)


def run(stream,clips,weights,out):
    ids=json.loads((Path(__file__).parent/"references_only.json").read_text())
    out.mkdir(exist_ok=True,parents=True)
    device="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    encoder=Dinov2Model.from_pretrained(weights,local_files_only=True).eval().to(device)
    print("Device",device,flush=True)
    for task in ("drawer","cups"):
        cfg=ids[task]
        names=cfg["reference"]+cfg["calibration"]
        if len(set(names))!=14 or any(not k.startswith(task+"-pi05-") for k in names):
            raise ValueError("Bad references")
        ref=pairs(clips,names).reshape(28,224,224,3)
        variants={}
        for kind,tokens in [("dino",image_tokens(ref,encoder)),("rgb",rgb_tokens(ref))]:
            first,last=np.split(tokens,2)
            for variant in ("local","whole","goal","local_goal"):
                variants[kind+"_"+variant]=CameraVerifier.fit(first[:5],last[:5],last[5:],variant)
        variants["dino_local"].save(out/(task+"_model.npz"))
        data={}
        paths=sorted(stream.glob(task+"-*.npz"))
        if len(paths)!=50:
            raise ValueError("Incomplete batch")
        for f in paths:
            x=observations(f)
            first,last=pairs(clips,[f.stem])[:,0]
            # Audit endpoints are separate, after all clock samples. No smoothing over the sequence.
            x=np.concatenate([x,np.stack([first,last,jpeg(last)])])
            dino=image_tokens(x,encoder)
            rgb=rgb_tokens(x)
            preds={}
            for method,m in variants.items():
                values=m.score(dino if method.startswith("dino") else rgb)
                preds[method]=dict(curve=values[:-3].tolist(),initial=float(values[-3]),
                                   terminal=float(values[-2]),jpeg_terminal=float(values[-1]))
            data[f.stem]=preds
            print(f.stem,len(x)-3,flush=True)
        report=dict(device=device,thresholds={k:m.cutoff for k,m in variants.items()},
                    patches={k:m.patches.tolist() for k,m in variants.items()},scores=data)
        (out/(task+"_stream.json")).write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

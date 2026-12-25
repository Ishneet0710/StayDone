"""Offline terminal score only. This program cannot load a policy or send commands."""
import json
from pathlib import Path
import sys
import numpy as np

def main(model,checkpoint,source,out):
    prompts=json.loads((source/"prompts.json").read_text())
    if model=="rbm":
        from score import Scorer
        r=Scorer(checkpoint)
        def score(x,p,t):
            return float(r(x,p,t)[0])
    else:
        from models import TopReward
        from PIL import Image
        r=TopReward(checkpoint)
        def score(x,p,t):
            return float(r.yn([Image.fromarray(z) for z in x],p))
    items=sorted((source/"clips").glob("*.npz"))
    if len(items)!=100:
        raise ValueError("Incomplete staging")
    results={}
    for file in items:
        name=file.stem
        task,policy,number=name.split("-")
        if task not in ("cups","drawer") or policy not in ("pi05","gr00t") or not 1<=int(number)<=25:
            raise ValueError(name)
        with np.load(file) as f:
            x=f["images"]
        if x.shape!=(8,224,224,3) or x.dtype!=np.uint8:
            raise ValueError(name)
        results[name]=[score(x,p,name+"-"+str(i)) for i,p in enumerate(prompts[task])]
        print(name,flush=True)
    (out/"predictions.json").write_text(json.dumps(dict(prompts=prompts,model=model,values=results),
                                                    sort_keys=True,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))

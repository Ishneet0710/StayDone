"""Secondary goal-example check. Score terminal similarity without using outcome labels on the GPU."""
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import Dinov2Model


def gram(x):
    z=x.flatten(1).double()
    z=z/z.norm(dim=1,keepdim=True).clamp_min(1.e-12)
    return (z@z.T).cpu().numpy()


@torch.inference_mode()
def run(source,model,out):
    files=sorted((source/"clips").glob("*.npz"))
    if len(files)!=100:
        raise ValueError(len(files))
    images=[]
    for f in files:
        with np.load(f) as clip:
            images.append(clip["images"][-1])
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).cuda().float()/255.
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    model=Dinov2Model.from_pretrained(model,local_files_only=True).eval().cuda()
    feat=torch.cat([model(pixel_values=(b-mean)/std).last_hidden_state for b in x.split(16)])
    tokens=torch.nn.functional.normalize(feat[:,1:],dim=-1)
    patch=torch.nn.functional.avg_pool2d(tokens.transpose(1,2).reshape(-1,768,16,16),4)
    rgb=torch.nn.functional.avg_pool2d(x,8)
    np.savez_compressed(out/"similarity.npz",names=[f.stem for f in files],
                        rgb=gram(rgb),dino=gram(patch),global_dino=gram(feat[:,0]))
    print("Scored",len(files),"terminal images",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))

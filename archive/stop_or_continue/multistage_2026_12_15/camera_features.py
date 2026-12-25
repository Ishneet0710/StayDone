"""Cache patch-wise similarities between camera views, without reading trial labels."""
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import Dinov2Model
from torch.nn import functional as F


@torch.inference_mode()
def main(root,model,out):
    encoder=Dinov2Model.from_pretrained(model,local_files_only=True).eval().cuda()
    for task in ("cups","drawer"):
        files=sorted((root/"clips").glob(task+"-*.npz"))
        if len(files)!=50:
            raise ValueError(task)
        frames=[]
        for path in files:
            with np.load(path) as f:
                frames.append(f["images"][[0,-1]])
        a=np.stack(frames).transpose(1,0,2,3,4).copy()
        if a.shape!=(2,50,224,224,3):
            raise ValueError(a.shape)
        x=torch.from_numpy(a.reshape(100,224,224,3)).permute(0,3,1,2).cuda().float()/255
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        feat=torch.cat([encoder(pixel_values=(b-mean)/std).last_hidden_state[:,1:] for b in x.split(16)])
        tokens=F.normalize(feat,dim=-1).transpose(0,1).double()
        gram=tokens@tokens.transpose(1,2)
        i,j=np.triu_indices(100)
        np.savez_compressed(out/(task+".npz"),names=[f.stem for f in files],
                            dino=gram[:,i,j].float().cpu().numpy())
        print(task,len(files),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))

"""Reference-based camera verifier. The only online input is an image, in time order."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def image_tokens(images,encoder,device=None,size=32):
    """224-square, letterboxed, RGB uint8, without overlays. Use the same camera for fit and test."""
    import torch
    import torch.nn.functional as F
    if images.dtype!=np.uint8 or images.shape[1:]!=(224,224,3):
        raise ValueError("Expected an RGB camera batch")
    if device is None:
        device=next(encoder.parameters()).device
    dtype=next(encoder.parameters()).dtype
    values=[]
    with torch.inference_mode():
        for i in range(0,len(images),size):
            x=torch.from_numpy(images[i:i+size].copy()).permute(0,3,1,2).to(device).float()/255
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
            std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            y=encoder(pixel_values=((x-mean)/std).to(dtype)).last_hidden_state[:,1:]
            values.append(F.normalize(y.float(),dim=-1).cpu().numpy())
    return np.concatenate(values)


def rgb_tokens(x):
    return (x.astype(np.float32)/255).reshape(-1,16,14,16,14,3).mean((2,4)).reshape(-1,256,3)


@dataclass
class CameraVerifier:
    patches: np.ndarray
    weights: np.ndarray
    cutoff: float
    required: int=2
    streak: int=0

    @classmethod
    def fit(cls,before,after,calibration,variant="local"):
        """Train only from successful image pairs and disjoint successful calibration endpoints."""
        if (before.ndim!=3 or before.shape!=after.shape or len(before)<2 or len(calibration)<1
                or before.shape[1]!=256 or calibration.shape[1:]!=before.shape[1:]):
            raise ValueError("Need matching reference features and calibration features")
        if variant not in ("local","whole","goal","local_goal"):
            raise ValueError(variant)
        start=before.astype(np.float64)
        end=after.astype(np.float64)
        delta=end-start
        # Mean pairwise agreement, excluding self-pairs.
        agreement=(np.square(delta.sum(0)).sum(-1)-np.square(delta).sum((0,2)))/(len(delta)*(len(delta)-1))
        valid=np.arange(64,192)
        local=valid[np.argsort(-agreement[valid],kind="stable")[:12]]
        patch=local if variant in ("local","local_goal") else valid
        w=(end if variant in ("goal","local_goal") else delta).mean(0)[patch]
        model=cls(patch,w,0.)
        model.cutoff=float(model.score(calibration).min())
        return model

    def score(self,tokens):
        x=tokens[:,self.patches].astype(np.float64)
        score=np.einsum("ijk,jk->i",x,self.weights)/len(self.patches)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite camera score")
        return score

    def reset(self):
        self.streak=0

    def step(self,tokens):
        """Call once per observation. Returns a judgment only, with no robot interface."""
        value=float(self.score(tokens[None])[0])
        self.streak=self.streak+1 if value>=self.cutoff else 0
        return value,self.streak>=self.required

    def save(self,path):
        np.savez_compressed(path,patches=self.patches,weights=self.weights,cutoff=self.cutoff,required=self.required)

    @classmethod
    def load(cls,path):
        with np.load(Path(path),allow_pickle=False) as f:
            return cls(f["patches"],f["weights"],float(f["cutoff"]),int(f["required"]))

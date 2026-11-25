"""Frozen DINOv2-B/14 features of Rho/RoboEval frames, same recipe as StayDone/code/verifier/extract_feats.py (qplan.features.DinoEncoder, facebook/dinov2-base, fp16):
per camera 224x224 (frames are already 224x224; a PIL bilinear resize to 224 is a no-op), ImageNet norm, CLS + 4x4 average-pooled patches = 17 tokens x 768.
Cameras in token order: head, left_wrist, right_wrist -> feat [n, 51, 768] fp16. Frames are the rollout's every-10-steps frames (obs after t = 10, 20, ... env steps); idx = t.
usage: CUDA_VISIBLE_DEVICES=g python extract_feats_rho.py --split test [--shard k --nshard n]
out: /mnt/nas/ishneet/qplan/roboeval/rho/feats/<split>/<tag>.npz  (idx int16[n], feat fp16[n,51,768], cams)"""
import argparse, sys, glob, os
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code")
torch.set_num_threads(4)
CAMS = ["head", "left_wrist", "right_wrist"]
R = Path("/mnt/nas/ishneet/qplan/roboeval/rho")

class DS(torch.utils.data.Dataset):
    def __init__(self, files): self.f = files
    def __len__(self): return len(self.f)
    def __getitem__(self, i):
        z = np.load(self.f[i])
        rs = lambda a: np.asarray(Image.fromarray(np.transpose(a, (1, 2, 0))).resize((224, 224), Image.BILINEAR))
        ims = [np.stack([rs(a) for a in z[c]]) for c in CAMS]
        return i, z["t"].astype(np.int16), ims

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True); ap.add_argument("--frames-dir", default="")
    ap.add_argument("--out-dir", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from qplan.features import DinoEncoder
    out = Path(a.out_dir) if a.out_dir else R / "feats" / a.split; out.mkdir(parents=True, exist_ok=True)
    fd = a.frames_dir or str(R / "runs/coll" / a.split / "frames")
    files = sorted(glob.glob(fd + "/*.npz"))[a.shard::a.nshard]
    files = [f for f in files if not (out / Path(f).name).exists()]
    print(a.split, "to do", len(files), flush=True)
    enc = DinoEncoder(device="cuda", dtype=torch.float16)
    dl = torch.utils.data.DataLoader(DS(files), batch_size=None, num_workers=a.workers, prefetch_factor=2, worker_init_fn=lambda _: torch.set_num_threads(1))
    for n, (i, t, ims) in enumerate(dl):
        f = torch.cat([enc.encode_cam(x) for x in ims], 1).half().cpu().numpy()   # each cam [n,17,768]
        tmp = out / (Path(files[i]).name + ".tmp.npz")
        np.savez(tmp, idx=t, feat=f, cams=np.array(CAMS)); os.replace(tmp, out / Path(files[i]).name)
        if n % 50 == 0: print(n, len(files), flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()

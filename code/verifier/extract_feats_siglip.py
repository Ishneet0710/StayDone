"""[SigLIP-2 variant] Frozen google/siglip2-base-patch16-224 vision features (pooled MAP token + 4x4 pooled patches = 17/cam).
Original doc: Frozen DINOv2-B/14 features of video frames (agentview + wrist, CLS + 4x4 pooled patches = 34x768, fp16).
Frames: every 10 steps 0..690, 699 (last stored observation) and the exact first-success frame s (if s <= 699).
usage: CUDA_VISIBLE_DEVICES=g python extract_feats.py --policy fastwam --split train [--workers 8]
out: verifier/feats/<run>/task<t>_trial<k>.npz  (idx int16[n], feat fp16[n,34,768])"""
import argparse, os, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier"); sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code")
from common import *
torch.set_num_threads(4)


class SigEnc:
    def __init__(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("google/siglip2-base-patch16-224", torch_dtype=torch.float16).vision_model.cuda().eval()
    @torch.no_grad()
    def cam(self, imgs):
        x = torch.as_tensor(imgs).cuda().permute(0, 3, 1, 2).float() / 255.0
        o = self.m(pixel_values=((x - 0.5) / 0.5).half())
        h = o.last_hidden_state.float(); B, P, D = h.shape; g = int(round(P ** 0.5))
        pooled = torch.nn.functional.adaptive_avg_pool2d(h.transpose(1, 2).reshape(B, D, g, g), 4).flatten(2).transpose(1, 2)
        return torch.cat([o.pooler_output.float()[:, None], pooled], 1)
    def encode(self, p, w, batch=128):
        outs = []
        for i in range(0, len(p), batch): outs.append(torch.cat([self.cam(p[i:i + batch]), self.cam(w[i:i + batch])], 1))
        return torch.cat(outs, 0)


class DS(torch.utils.data.Dataset):
    def __init__(self, eps): self.eps = eps
    def __len__(self): return len(self.eps)
    def __getitem__(self, i):
        import imageio.v3 as iio
        e = self.eps[i]
        fr = iio.imread(e["video"], plugin="pyav")             # [700, 256, 512, 3] agentview | wrist
        idx = sorted(set(GRID) | ({e["s"]} if 0 < e["s"] < len(fr) else set()))
        idx = [j for j in idx if j < len(fr)]
        rs = lambda a: np.asarray(Image.fromarray(a).resize((224, 224), Image.BILINEAR))
        p = np.stack([rs(fr[j, :, :256]) for j in idx]); w = np.stack([rs(fr[j, :, 256:]) for j in idx])
        return i, np.asarray(idx, np.int16), p, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--policy"); ap.add_argument("--split"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--trials", default="")
    a = ap.parse_args()
    run = RUNS[(a.policy, a.split)]; out = V / "feats_siglip" / run; out.mkdir(parents=True, exist_ok=True)
    eps = []
    for e in episodes(a.policy, a.split):
        if a.trials and e["trial"] not in {int(x) for x in a.trials.split(",")}: continue
        if (out / f"task{e['task_id']}_trial{e['trial']}.npz").exists(): continue
        if "first_success_step" in e: e["s"] = e["first_success_step"]
        else:
            tr = trace(e); e["s"] = int(tr.argmax()) + 1 if tr is not None and tr.any() else -1
        eps.append(e)
    print(run, "to do", len(eps), flush=True)
    enc = SigEnc()
    dl = torch.utils.data.DataLoader(DS(eps), batch_size=None, num_workers=a.workers, prefetch_factor=2,
                                     worker_init_fn=lambda _: torch.set_num_threads(1))
    for n, (i, idx, p, w) in enumerate(dl):
        e = eps[i]
        f = enc.encode(p, w, batch=128).half().cpu().numpy()
        np.savez(out / f"task{e['task_id']}_trial{e['trial']}.npz", idx=idx, feat=f)
        if n % 50 == 0: print(n, len(eps), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

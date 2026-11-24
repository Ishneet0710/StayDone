"""DINOv2 features (same encoder/pooling/resizing as extract_feats.py) of the settled-hold frames (data/checks/hold_settle/<pol>/*.mp4,
frames at hold offsets 10..100) -> verifier/feats_hold/<pol>/task<t>_trial<k>.npz {off, feat, y}"""
import json, sys, glob
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier"); sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code")
from common import *
import imageio.v3 as iio
from qplan.features import DinoEncoder
enc = DinoEncoder(device="cuda", dtype=torch.float16)
for pol in sys.argv[1:]:
    od = V / "feats_hold" / pol; od.mkdir(parents=True, exist_ok=True)
    for js in sorted(glob.glob(str(Q / "data/checks/hold_settle" / pol / "*.json"))):
        name = Path(js).stem; of = od / f"{name}.npz"
        if of.exists(): continue
        m = json.load(open(js)); fr = iio.imread(str(Path(js).with_suffix(".mp4")), plugin="pyav")
        rs = lambda a: np.asarray(Image.fromarray(a).resize((224, 224), Image.BILINEAR))
        offs = m["frame_offsets"][1:]; p = np.stack([rs(fr[i, :, :256]) for i in range(1, len(offs) + 1)]); w = np.stack([rs(fr[i, :, 256:]) for i in range(1, len(offs) + 1)])
        f = enc.encode(p, w).half().cpu().numpy(); y = np.array([float(m["success_during_hold"][o - 1]) for o in offs], np.float32)
        np.savez(of, off=np.array(offs), feat=f, y=y, match=m["replay_matches_log"])
    print(pol, len(list(od.glob("*.npz"))), flush=True)

"""Score archived event features with frozen shared heads, excluding each target task."""
from pathlib import Path
import sys
import numpy as np
import torch
from learn import Net, SEEDS
from event_calibration import cal_rows
from settle import TIMES
from holds import HERE, TARGETS
from roboeval_timing import write_json


def run(out):
    features = Path("runs")/("sd850-event-"+(HERE/"event.id").read_text().strip())/"features"
    weights = Path("runs")/("sd850-learn-"+(HERE/"learn.id").read_text().strip())
    result = {}
    for omit in ["all", *TARGETS]:
        tags = [r["tag"] for r in cal_rows() if r["task"] != omit]
        values = []
        for tag in tags:
            with np.load(features/(tag+".npz")) as f:
                np.testing.assert_array_equal(f["idx"], TIMES)
                values.append(f["feat"])
        x = torch.from_numpy(np.concatenate(values)).cuda()
        ids = torch.zeros(len(x), dtype=torch.long, device="cuda")
        result[omit] = {}
        with torch.inference_mode():
            for name in ["shared_now","shared_held"]:
                scores = []
                for seed in SEEDS:
                    net = Net("shared",0)
                    state = torch.load(weights/f"{omit}_{name}_{seed}.pt",map_location="cpu",weights_only=True)
                    net.load_state_dict(state["model"])
                    net.cuda().eval()
                    scores.append(net(x,ids,None).cpu().numpy())
                logits = np.mean(scores,axis=0,dtype=np.float64).reshape(len(tags),len(TIMES))
                if not np.isfinite(logits).all():
                    raise ValueError(name)
                result[omit][name] = dict(zip(tags,logits.tolist(),strict=True))
        print(omit,len(tags),flush=True)
    write_json(out/"transfer.json",result)


if __name__=="__main__":
    run(Path(sys.argv[1]))

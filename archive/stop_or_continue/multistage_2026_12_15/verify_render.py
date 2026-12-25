"""Collect four causal observations of an uninterrupted hold at a fixed stop."""
from pathlib import Path
import sys
import json
import numpy as np
from cases import HERE, TARGETS, episodes, trace
from override import Record, VIEWS
from roboeval_timing import replay_branch,write_json

TICKS=(0,5,10,20)


def render(task,out):
    from roboeval_solution.sim import speedups
    speedups.install_shared_gl()
    speedups.install()
    speedups.install_lazy_render()
    from roboeval.challenge import submission
    iface=submission.Interface.from_dict({"action_mode":{"absolute":False,"ee":True},"control_frequency":20,
        "observation":{"proprioception":True,"cameras":[{"name":v,"resolution":[256,256],"rgb":True,
                                                        "depth":False} for v in VIEWS]}})
    env=Record(submission.make_env(task,"PositionAndOrientation",iface))
    prior=Path("runs")/("sd860-override-"+(HERE/"override.id").read_text().strip())
    for split in (["train","calibration","fresh"] if task in TARGETS else ["train","calibration"]):
        for ep in episodes(task,split):
            start,a,y=trace(task,split,ep)
            name=start.tag+".json"
            old=json.loads((prior/"verified"/name).read_text())["early"]
            t=old["steps"]
            env.capture=tuple(t+k for k in TICKS)
            replay=replay_branch(env,start,a,y,t,t)
            if replay!=old or not replay["prefix_exact"] or replay["forced_failure"]:
                raise ValueError("Changed simulation "+start.tag)
            x=np.stack(env.frames)
            if x.shape!=(4,3,3,256,256):
                raise ValueError(x.shape)
            with np.load(prior/"frames"/(start.tag+".npz")) as f:
                if f["t"][-1]!=t:
                    raise ValueError("Wrong prior frame")
                diff=np.abs(x[0].astype(float)-np.stack([f[k][-1] for k in VIEWS]))
            if diff.mean()>1.0:
                raise ValueError("Different rendering "+start.tag)
            # Compute motion in 8 x 8 pixel tiles. Three camera views, successive intervals.
            change=np.abs(np.diff(x.astype(np.int16),axis=0)).mean(2)
            tiles=change.reshape(3,3,32,8,32,8).mean((3,5))
            np.savez_compressed(out/"frames"/(start.tag+".npz"),t=TICKS,
                                **{v:x[:,i] for i,v in enumerate(VIEWS)})
            np.savez_compressed(out/"verified"/(start.tag+".npz"),tiles=tiles.astype(np.float32))
            write_json(out/"verified"/name,dict(tag=start.tag,reset=env.digest,step=t,mae=float(diff.mean()),
                checkpoint=replay["checkpoint_fingerprint"],hold=replay["hold"]))
            print("Checked",start.tag,flush=True)


if __name__=="__main__":
    render(sys.argv[1],Path(sys.argv[2]))

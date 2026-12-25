"""Build a standalone camera trial viewer from the 2 Hz samples and numerical outputs."""
from pathlib import Path
import sys
import json
import base64
import numpy as np
from stream_eval import read_task
from cases import HERE


def collect(stream,tasks):
    root=HERE/"evidence"
    batches=[]
    for task in tasks:
        analysis=read_task(task,root)["methods"]["dino_local"]
        traces=json.loads((root/(task+"_stream.json")).read_text())
        for policy in ("gr00t","pi05"):
            labels=json.loads((HERE/"results"/(task+"-"+policy+".json")).read_text())
            by_id={r["id"]:r["human_outcome"] for r in labels}
            data=[]
            for r in analysis["episodes"]:
                tag=r["tag"]
                if tag not in by_id:
                    continue
                trace=traces["scores"][tag]["dino_local"]["curve"]
                hit=r["tests"]["2"]["frame"]
                mid=hit//15 if hit is not None else int(np.argmax(trace))
                with np.load(stream/(tag+".npz")) as f:
                    offsets,raw=f["offsets"],f["data"]
                    if len(trace)+1!=len(offsets):
                        raise ValueError(tag)
                    frames=[base64.b64encode(raw[offsets[i]:offsets[i+1]].tobytes()).decode()
                            for i in [0,mid,len(trace)-1]]
                data.append(dict(id=tag[-3:],outcome=by_id[tag],curve=[round(t,6) for t in trace],
                    hit=hit/30 if hit is not None else None,mid=mid,images=frames,
                    sustained=r["tests"]["2"]["persistent"],last=r["tests"]["last_sample"]["frame"] is not None))
            batches.append(dict(name=task.title()+" · "+("GR00T" if policy=="gr00t" else "π₀.₅"),
                         patches=traces["patches"]["dino_local"],cut=analysis["cut"],trials=data))
    return batches


if __name__=="__main__":
    tasks=sys.argv[2:] or ["drawer","cups"]
    data=collect(Path(sys.argv[1]),tasks)
    page=(HERE/"review_template.html").read_text().replace("__CAMERA_DATA__",json.dumps(data,separators=(",",":")))
    path=HERE/"evidence"/"camera_review.html"
    path.write_text(page)
    print(path.stat().st_size,"bytes",sum(len(k["trials"]) for k in data),"trials")

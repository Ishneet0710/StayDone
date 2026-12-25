"""Diagnostic only. Read the simulator predicate at the stop and throughout the same hold."""
from pathlib import Path
import argparse
import json
import numpy as np
from cases import TARGETS
from readout import read_rows
from roboeval_timing import write_json


def summarize(root):
    out={}
    for name in ("winner","scripted"):
        rows=[r for r in read_rows(root,scripted=name=="scripted") if r["split"]=="fresh"]
        tables={}
        for task in [*TARGETS,"all"]:
            selected=[r for r in rows if task in (r["task"],"all")]
            bs=[r["holds"][str(r["rules"]["cap_4"])] for r in selected]
            x=np.array([[b["pred_at_stop"]]+[c=="1" for c in b["hold"]] for b in bs])
            final=x[:,-1:]
            tables[task]=dict(n=len(bs),achieved=x.sum(0).tolist(),
                    accepted_bad=(x & ~final).sum(0).tolist(),rejected_good=(~x & final).sum(0).tolist())
        out[name]=tables
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    write_json(args.output,summarize(args.runs))

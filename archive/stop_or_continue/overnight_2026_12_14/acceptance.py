"""Event-specific threshold calibration. Secondary, because the hypothesis followed the main study."""
import argparse
import json
from pathlib import Path
import numpy as np
from study import HERE, load_rows
from holds import TARGETS, plan
from roboeval_timing import write_json


def threshold(x, y):
    if not y.any() or y.all():
        raise ValueError("Cannot fit balanced accuracy with a single outcome class")
    # Maximum balanced accuracy, tie toward the higher threshold.
    return float(max([np.nextafter(float(x.max()),np.inf),*np.unique(x)[::-1]],
                     key=lambda t:int((x[y]>=t).sum())*int((~y).sum())+int((x[~y]<t).sum())*int(y.sum())))


def stats(x,y,cut):
    a,b=x[y],x[~y]
    n_tp,n_fp=int((a>=cut).sum()),int((b>=cut).sum())
    return dict(accepted=n_tp+n_fp,wrong_keeps=n_fp,rejected_successes=len(a)-n_tp,
                coverage=float((n_tp+n_fp)/len(x)),threshold=cut,
                auc=float(((a[:,None]>b)+.5*(a[:,None]==b)).mean()),
                hindsight_max_good_zero_wrong=int((a>b.max()).sum()))


def transfer(root, cal, ev, tasks):
    folder=root/("sd850-eventx-"+(HERE/"transfer.id").read_text().strip())
    shared=json.loads((folder/"transfer.json").read_text())
    if set(shared)!={"all",*TARGETS}:
        raise ValueError("Missing folds")
    table={}
    for split in ("seen","heldout"):
        for name in ("steps","fraction","shared_now","shared_held"):
            # One threshold per fold and observation time, with no test-set selection.
            for i,when in enumerate([0] if name in ("steps","fraction") else [0,5,20,100]):
                results={}
                for target in TARGETS:
                    omit="all" if split=="seen" else target
                    source=[k for k in cal if tasks[k]!=omit]
                    dest=[k for k in ev if tasks[k]==target]
                    if len(source)!=(24 if split=="seen" else 18) or len(dest)!=16:
                        raise ValueError("Incomplete transfer fold")
                    if name.startswith("shared"):
                        scores=shared[omit][name]
                        if set(scores)!=set(source):
                            raise ValueError("Calibration fold mismatch")
                        x=np.array([scores[k][i] for k in source])
                        z=np.array([ev[k][split+"_"+name]["scores"][i] for k in dest])
                    else:
                        def elapsed(data,k):
                            return data[k]["step"]/(1 if name=="steps" else TARGETS[tasks[k]][0])
                        x=np.array([elapsed(cal,k) for k in source])
                        z=np.array([elapsed(ev,k) for k in dest])
                    y=np.array([cal[k]["end"] for k in source])
                    truth=np.array([ev[k]["end"] for k in dest])
                    cut=threshold(x,y)
                    keep=z>=cut
                    results[target]=dict(threshold=cut,cal_failures=int((~y).sum()),
                                         wrong_keeps=int((keep & ~truth).sum()),
                                         rejected_successes=int((~keep & truth).sum()))
                totals={k:sum(v[k] for v in results.values()) for k in ("wrong_keeps","rejected_successes")}
                table.setdefault(split+"_"+name,{})[str(when)]={**totals,"tasks":results}
                print(split,name,when,totals)
    return table


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    cal=json.loads((args.runs/("sd850-event-"+(HERE/"event.id").read_text().strip())/"calibration.json").read_text())
    ev=json.loads((args.runs/("sd850-settle-"+(HERE/"settle.id").read_text().strip())/"settle.json").read_text())["records"]
    if set(cal)&set(ev) or len(cal)!=24 or len(ev)!=64:
        raise ValueError("Incomplete or overlapping sets")
    rows=load_rows(args.runs)
    for r in rows:
        if r["split"]!="calibration" or r["task"] not in TARGETS:
            continue
        l,t,k=TARGETS[r["task"]]
        row=cal[r["tag"]]
        if (row["step"]!=plan(r["commands"],l,t)[k] or len(row["hold"])!=100
                or (row["hold"][-1]=="1")!=row["end"]):
            raise ValueError(r["tag"])
    y=np.asarray([r["end"] for r in cal.values()])
    z=np.asarray([r["end"] for r in ev.values()])
    report={"cal_success":int(y.sum()),"eval_success":int(z.sum()),"methods":{}}
    report["transfer"]=transfer(args.runs,cal,ev,{r["tag"]:r["task"] for r in rows})
    print("Calibration successes",int(y.sum()),"of",len(y))
    for head in ("indexed_now","indexed_held"):
        d=report["methods"][head]={}
        for i,t in enumerate([0,5,20,100]):
            source=np.array([r[head][i] for r in cal.values()])
            test=np.array([r["seen_"+head]["scores"][i] for r in ev.values()])
            cut=threshold(source,y)
            d[str(t)]=stats(test,z,cut)
            print(head,t,d[str(t)])
    write_json(args.output,report)


if __name__=="__main__":
    main()

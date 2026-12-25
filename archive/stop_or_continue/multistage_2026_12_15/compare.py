"""Counterfactual stopping decisions and non-deployable ceilings, one entry per reset."""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np
from cases import HERE,SOURCES,TARGETS,CFG,FRACTIONS
from visual import frame_pair
from readout import load_table,read_rows,folder
from roboeval_timing import write_json

BASE="first_guard_or_120"
WAIT="always_wait"


def branch(row,method):
    return row["holds"][str(row["rules"][method])]


def winner(rows,options):
    # Highest retained success, then shortest realized policy time.
    def value(k):
        bs=[branch(r,k) for r in rows]
        return (sum(b["end"] for b in bs),-sum(b["steps"] for b in bs))
    return max(options,key=value)


def calibrate(examples):
    # Lower values mean a smaller reason to wait. Include always-stop and always-wait.
    if not examples:
        raise ValueError("No calibration data")
    candidates=sorted({v for v,_,_ in examples},reverse=True)
    if not np.isfinite(candidates).all():
        raise ValueError("Non-finite delay score")
    candidates.append(float(np.nextafter(min(candidates),-np.inf)))
    def value(cut):
        choices=[go if score>cut else stop for score,stop,go in examples]
        return (sum(x["end"] for x in choices),-sum(x["steps"] for x in choices))
    return max(candidates,key=value)


def scores(row,predicted,goal="goal"):
    t=row["rules"][BASE]
    if t<10 or branch(row,BASE)["forced_failure"]:
        return {}
    out=predicted[row["tag"]][goal].copy()
    for name,key in [("rbm","scores"),("top","top")]:
        if key not in row:
            continue
        values=row[key][goal]["values"]
        before,now=frame_pair(t)
        # Require two consecutive available measurements to support stopping.
        out[name]=-values[str(now)]
        out[name+"_two"]=-min(values[str(before)],values[str(now)])
    return out


def settings(rows,fit,task):
    omit=fit["omit"]
    train=[r for r in rows if r["split"]=="train" and r["task"]!=omit]
    cal=[r for r in rows if r["split"]=="calibration" and r["task"]!=omit]
    if sorted(r["tag"] for r in train)!=fit["source"] or omit not in (None,task) or len(cal)!=(42 if omit else 48):
        raise ValueError("Wrong fit")
    examples={}
    for r in cal:
        for name,v in scores(r,fit["predicted"]).items():
            examples.setdefault(name,[]).append((v,branch(r,BASE),branch(r,WAIT)))
    cuts={name:(0.0 if name=="always_sign" else calibrate(obs)) for name,obs in examples.items()}
    return dict(thresholds=cuts,source_cap=winner(train,[f"cap_{i}" for i in FRACTIONS]),
                source_constant=winner(train,[BASE,WAIT]),
                source_rule=winner(train,[BASE,WAIT,"first_guard_or_half","guarded","second_guard","second_open",
                                         "step120","deadline",*[f"cap_{i}" for i in FRACTIONS]]))


def calibrations(rows,fits):
    out={}
    for t in TARGETS:
        task_train=[r for r in rows if r["split"]=="train" and r["task"]==t]
        out[t]=dict(omitted=settings(rows,fits[t],t),known=settings(rows,fits["all"],t),
                    task_constant=winner(task_train,[BASE,WAIT]),
                    task_rule=winner(task_train,[BASE,WAIT,"first_guard_or_half","guarded","second_guard",
                                              "second_open","step120","deadline","historical",
                                              *[f"cap_{i}" for i in FRACTIONS]]))
    return out


def methods(row,fits,cfg,goal="goal"):
    decision=dict(row["rules"])
    for source in ["source_cap","source_rule","source_constant"]:
        decision[source]=row["rules"][cfg["omitted"][source]]
    for key in ["task_constant","task_rule"]:
        decision[key]=row["rules"][cfg[key]]
    decision["wait_if_no_release"]=row["rules"][BASE if row["rules"]["guarded"]<=120 else WAIT]
    # Same two choices as the learned gate, manually specified physical goal categories.
    late=goal=="goal" and row["task"] in ("StackSingleBookShelf","PackBox")
    decision["manual_wait"]=row["rules"][WAIT if late else BASE]
    for name,key in [("omitted",row["task"]),("known","all")]:
        values=scores(row,fits[key]["predicted"],goal)
        for model,cut in cfg[name]["thresholds"].items():
            if not values and not (branch(row,BASE)["forced_failure"] or row["rules"][BASE]<10):
                raise ValueError("Missing score")
            go=bool(values and values[model]>cut)
            decision[name+"_"+model]=row["rules"][WAIT if go else BASE]
    return decision


def evaluate(row,fits,config):
    task=row["task"]
    cfg=config[task]
    plans=methods(row,fits,cfg)
    obs={}
    for name,t in plans.items():
        b=row["holds"][str(t)]
        obs[name]=dict(t=t,steps=b["steps"],ok=b["end"],continuous=b["all_hold"],forced=b["forced_failure"])
    early,go=branch(row,BASE),branch(row,WAIT)
    flags=[b["end"] for b in row["holds"].values()]
    extra={}
    if task in ("StackSingleBookShelf","PackBox"):
        aux="pickup" if task=="StackSingleBookShelf" else "one_flap"
        alternate=methods(row,fits,cfg,aux)
        for name in ("omitted_advantage","known_advantage","omitted_rbm","omitted_top","manual_wait"):
            if name not in plans:
                continue
            primary=plans[name]
            other=alternate[name]
            extra[name]=dict(change=primary!=other,native=row["holds"][str(primary)]["end"],
                alternate=row["holds"][str(other)]["stage_held"],
                alternate_with_native_prompt=row["holds"][str(primary)]["stage_held"],
                native_with_alternate_prompt=row["holds"][str(other)]["end"])
        extra["stages"]=[early["stage_held"],go["stage_held"]]
    return dict(task=task,tag=row["tag"],first="1" in row["predicates"],obs=obs,extra=extra,
                pair=[early["end"],go["end"]],best_any=any(flags))


def summary(records):
    n=len(records)
    table={}
    for method in records[0]["obs"]:
        pairs=[(r["obs"][method],r["obs"][BASE]) for r in records]
        table[method]=dict(success=sum(a["ok"] for a,b in pairs),continuous=sum(a["continuous"] for a,b in pairs),
                forced=sum(a["forced"] for a,b in pairs),mean_steps=sum(a["steps"] for a,b in pairs)/n,
                wins=sum(a["ok"] and not b["ok"] for a,b in pairs),
                losses=sum(b["ok"] and not a["ok"] for a,b in pairs))
    changes={}
    for method in records[0]["extra"]:
        if method=="stages" or len({r["task"] for r in records})>1:
            continue
        changes[method]={key:sum(r["extra"][method][key] for r in records) for key in records[0]["extra"][method]}
    conflicts=[r for r in records if r["pair"][0]!=r["pair"][1] and
               r["pair"][::-1]==r["extra"].get("stages")]
    resolved={name:sum(r["extra"][name]["native"] and r["extra"][name]["alternate"]
                       for r in conflicts) for name in changes}
    return dict(n=n,first=sum(r["first"] for r in records),pair_ceiling=sum(any(r["pair"]) for r in records),
        conflicts=len(conflicts),conflicts_resolved=resolved,
        sampled_ceiling=sum(r["best_any"] for r in records),
        pair_counts=dict(Counter("".join(str(int(f)) for f in r["pair"]) for r in records)),
        table=table,prompt_swap=changes)


def report(rows,fits):
    config=calibrations(rows,fits)
    records=[evaluate(r,fits,config) for r in rows if r["split"]=="fresh"]
    if len(records)!=64 or len({r["tag"] for r in records})!=64:
        raise ValueError("Incomplete development results")
    groups={k:[k] for k in TARGETS}
    groups.update(primary=CFG["primary"],controls=CFG["controls"],all=list(TARGETS))
    tables={k:summary([r for r in records if r["task"] in g]) for k,g in groups.items()}
    return dict(settings=config,groups=tables,decisions=records)


def add_top(rows,root):
    loc=folder(root,"visual",load_table("next.tsv")["top"])
    for r in rows:
        if r["split"]=="train":
            continue
        x=json.loads((loc/(r["tag"]+".json")).read_text())
        if (x["model"]!="top" or any(r[k]!=x[k] for k in ("tag","action_digest","split","start_frame"))
                or any(x["scores"][k]["prompt"]!=v["prompt"] for k,v in r["scores"].items())):
            raise ValueError("Different TOPReward input")
        r["top"]=x["scores"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--source-only",action="store_true")
    p.add_argument("--without-top",action="store_true")
    p.add_argument("--scripted",action="store_true")
    args=p.parse_args()
    rows=read_rows(args.runs,args.source_only,args.scripted)
    fits=json.loads(args.fit.read_text())
    if args.source_only:
        write_json(args.output,calibrations(rows,fits))
        return
    if not (args.without_top or args.scripted):
        add_top(rows,args.runs)
    result=report(rows,fits)
    write_json(args.output,result)
    for group,r in result["groups"].items():
        print(group,r["first"],r["pair_counts"],r["sampled_ceiling"])
    for m,s in result["groups"]["all"]["table"].items():
        print(m," ".join(str(result["groups"][k]["table"][m]["success"]) for k in TARGETS),
              s["success"],round(s["mean_steps"],2),s["wins"],s["losses"])


if __name__=="__main__":
    main()

"""Post-hoc rule comparison on the same starts. Only the source tasks supply fit labels."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

from evaluate import calibrate, choose, logit
from holds import HERE, SOURCES, TARGETS, plan
from roboeval_release import ROOT
from roboeval_timing import read_jsonl, write_json
from study import points, validate

# Human-supplied descriptor for a diagnostic, never required by the first-event rule.
PLACEMENT_OR_PASS = {"CubeHandover", "StackTwoBlocks", "StackSingleBookShelf", "PackBox"}
TENTHS = (2,3,4,5,6,8,10)


def data():
    with gzip.open(HERE/"results"/"records.json.gz") as f:
        records=json.load(f)
    jobs={(s,int(i)):job for s,i,job in
          (line.split() for line in (HERE/"holds.tsv").read_text().splitlines())}
    rows=[]
    exact={}
    for task in SOURCES:
        prior=read_jsonl(ROOT/"guard"/(task+".jsonl"))
        if len(prior)!=16:
            raise ValueError(task)
        for split,start,n in [("train",8000000,16),("calibration",9000000,6),("fresh",8500000,16)]:
            if split=="fresh" and task not in TARGETS:
                continue
            for i in range(n):
                seed=start+i
                tag=f"{task}_{seed}_r0"
                job=jobs["fresh" if split=="fresh" else "source",seed%2]
                row=records[f"sd850-holds-{job}/{tag}.json"]
                validate(row,tag,task,split,seed)
                rows.append(row)
                if split=="train":
                    old=prior[i]
                    if any(old[k]!=row[k] for k in ("tag","commands","predicates","initial","termination")):
                        raise ValueError(f"Different archive {tag}")
                    exact[tag]=old
                elif split=="fresh":
                    exact[tag]=dict(stops=row["rules"],holds=row["holds"])
    return rows,exact


def fit(pts,rows,omit):
    train=np.array([p["task"]!=omit and p["split"]=="train" and p["grid"] for p in pts])
    cal=[r for r in rows if r["split"]=="calibration" and r["task"]!=omit]
    if len(cal)!=42 or len({p["tag"] for p,ok in zip(pts,train) if ok})!=112:
        raise ValueError("Bad source fold")
    x=np.array([p["motor"][:2] for p in pts])
    y=np.array([p["held"] for p in pts])
    scores={(p["tag"],p["t"]):float(v) for p,v in zip(pts,logit(x,y,train)) if p["grid"]}
    tau,_=calibrate(cal,scores)
    k=max(TENTHS,key=lambda i:sum(r["holds"][str(r["limit"]*i//10)]["end"] for r in cal))
    return scores,tau,k


def stops(timer,release,task,budget,fraction):
    return dict(time=timer,guard=release,first=min(timer,release),
                first_delayed=min(timer,10*((release+9)//10)),
                manual=release if task in PLACEMENT_OR_PASS else timer,
                half=budget//2,first_half=min(release,budget//2),
                first_fraction=min(release,budget*fraction//10))


def source_cap(records,omit):
    """Choose the cap for the combined rule using the other seven training tasks only."""
    source=[r["outcomes"] for r in records if r["task"]!=omit and r["split"]=="train"]
    def utility(k):
        chosen=[s[f"cap_{k}"] for s in source]
        return sum(x["end"] for x in chosen),-sum(x["steps"] for x in chosen)
    return max(TENTHS,key=utility)


def run():
    rows,exact=data()
    # No interpolation. There is just one common timer across the four development tasks.
    common,=set.intersection(*(set(r["timeline"]) for r in rows if r["split"]=="fresh"))
    pts=list(points(rows))
    check={(x["tag"],x["method"]):x for x in read_jsonl(HERE/"results"/"decisions.jsonl")}
    result={}
    for task,(_,budget,historical) in SOURCES.items():
        scores,tau,k=fit(pts,rows,task)
        for row in rows:
            if row["task"]!=task or row["split"]=="calibration":
                continue
            tag=row["tag"]
            old=exact[tag]
            release=plan(row["commands"],budget,historical)["guarded"]
            if release!=old["stops"]["guarded"]:
                raise ValueError(f"Guard mismatch {tag}")
            b=old["holds"][str(release)]
            if (not b["prefix_exact"] or b["initial_fingerprint"]!=row["initial"]
                or b["steps"]!=min(release,len(row["commands"]))
                or (not b["forced_failure"] and (len(b["hold"])!=100 or b["end"]!=(b["hold"][-1]=="1")))):
                raise ValueError(f"Guard hold mismatch {tag}")
            if str(release) in row["holds"] and row["holds"][str(release)]["end"]!=b["end"]:
                raise ValueError(f"Inconsistent outcomes {tag}")
            timer=choose(row,scores,tau)
            if row["split"]=="fresh" and (check[tag,"heldout_time"]["t"]!=timer or
                                         check[tag,"heldout_fraction"]["t"]!=budget*k//10):
                raise ValueError(f"Timer mismatch {tag}")
            times=stops(timer,release,task,budget,k)
            times.update({f"cap_{j}":min(release,budget*j//10) for j in TENTHS})
            if row["split"]=="fresh":
                times.update(common=common,first_common=min(common,release),fixed=row["rules"]["fixed"])
            outcomes={}
            for method,t in times.items():
                branch=b if t==release else row["holds"][str(t)]
                outcomes[method]=dict(t=t,steps=branch["steps"],end=branch["end"],all_hold=branch["all_hold"])
            result[tag]=dict(task=task,split=row["split"],outcomes=outcomes,
                             sampled_successes=sorted(int(t) for t,v in row["holds"].items() if v["end"]))
    caps={task:source_cap(result.values(),task) for task in SOURCES}
    for r in result.values():
        r["cap_tenths"]=caps[r["task"]]
        r["outcomes"]["source_cap"]=r["outcomes"][f"cap_{r['cap_tenths']}"]
    return result


def summarize(rows):
    methods=list(rows[0]["outcomes"])
    result={}
    for m in methods:
        obs=[r["outcomes"][m] for r in rows]
        result[m]=dict(success=sum(x["end"] for x in obs),steps=sum(x["steps"] for x in obs)/len(obs),
                       all_hold=sum(x["all_hold"] for x in obs))
    result["n"]=len(rows)
    pairs=[(r["outcomes"]["first"]["end"],r["outcomes"]["time"]["end"]) for r in rows]
    result["first_vs_time"]=dict(wins=pairs.count((True,False)),losses=pairs.count((False,True)))
    result["best_of_time_and_guard"]=sum(any(r["outcomes"][m]["end"] for m in ("time","guard")) for r in rows)
    if "first_common" in methods:
        failures=[r for r in rows if not r["outcomes"]["first_common"]["end"]]
        result["common_failures_recoverable"]=sum(bool(r["sampled_successes"]) for r in failures)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    records=run()
    tables={}
    for split in ("fresh","train"):
        batch=[r for r in records.values() if r["split"]==split]
        grouped=defaultdict(list)
        for r in batch:
            grouped[r["task"]].append(r)
        if len(batch)!=(64 if split=="fresh" else 128) or any(len(v)!=16 for v in grouped.values()):
            raise ValueError(split)
        items=tables[split]={t:summarize(v) for t,v in grouped.items()}
        items["all"]=summarize(batch)
        print(split,items["all"])
        for task,summary in items.items():
            print(task,*(summary[m]["success"] for m in batch[0]["outcomes"]),summary["first_vs_time"])
    write_json(a.output,dict(tables=tables,episodes=records))

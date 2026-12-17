"""Verify transfer to the privileged scripted controllers and summarize the same 64 seeds."""
import argparse
import json
from pathlib import Path

from evaluate import aggregate, paired
from holds import TARGETS, HERE
from roboeval_timing import write_json
from scripted import HEADS
from replay_scripted import validate
from study import load_rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    def job(prefix,name):
        return a.runs/("sd850-"+prefix+"-"+(HERE/(name+".id")).read_text().strip())
    folder=job("live","live")/"results"
    recorded=job("replayed","replayed")/"results"
    tray=job("tray","tray")
    diagnostic=json.loads((tray/"diagnostic.json").read_text())
    if any(diagnostic[mode][field] for mode in ("live","live_rendered")
           for field in ("mismatched_actions","mismatched_truth")):
        raise ValueError("Live controller failed to reproduce tray")
    differences=[]
    checked=0
    frozen=json.loads((HERE/"thresholds.json").read_text())["all"]
    prior=[r for r in load_rows(a.runs) if r["split"]=="fresh"]
    results=[]
    rows=[]
    for r in prior:
        row=json.loads((folder/(r["tag"]+".json")).read_text())
        validate(row)
        file=r["tag"]+".json"
        check=tray if file=="LiftTray_8500014_r0.json" else recorded
        other=json.loads((check/file).read_text())
        if other["rules"]!=row["rules"] or other["scores"]!=row["scores"]:
            raise ValueError("Controller inputs changed")
        for t,b in row["holds"].items():
            if not b["scripted_actions_exact"]:
                raise ValueError("Action mismatch")
            checked+=1
            if b["hold"]!=other["holds"][t]["hold"]:
                differences.append((r["tag"],t))
        if any(r[k]!=row[k] for k in ("tag","task","limit","seed","initial")):
            raise ValueError("Reset mismatch")
        task=row["task"]
        rules=row["rules"]
        deadline,timer,rule=TARGETS[task]
        if rules["timer"]!=timer or rules["deadline"]!=deadline or rules["fixed"]!=rules[rule]:
            raise ValueError("Rule mismatch")
        for name in HEADS:
            values=row["scores"][name]
            expected=[t for t in row["timeline"] if t<=row["steps"] and
                      not (t==row["steps"] and row["forced"])]
            if sorted(map(int,values))!=expected:
                raise ValueError("Score grid mismatch")
            first=next((t for t in expected if values[str(t)]>=frozen[name]["stop"]),deadline)
            if first!=rules[name]:
                raise ValueError("Threshold mismatch")
        for name,t in rules.items():
            b=row["holds"][str(t)]
            if (not b["prefix_exact"] or b["initial_fingerprint"]!=row["initial"] or b["planned_stop"]!=t
                    or b["pred_at_stop"]!=(row["predicates"][b["steps"]-1]=="1")
                    or b["steps"]!=min(t,row["steps"])):
                raise ValueError("Prefix mismatch")
            if b["forced_failure"]:
                if not row["forced"] or b["end"]:
                    raise ValueError("Bad termination")
            elif (not b["checkpoint_fingerprint"] or len(b["hold"])!=100 or b["end"]!=(b["hold"][-1]=="1")
                  or b["all_hold"]!=("0" not in b["hold"])):
                raise ValueError("Outcome mismatch")
            results.append(dict(tag=row["tag"],task=task,method=name,t=t,steps=b["steps"],success=b["end"],
                           all_hold=b["all_hold"],forced=b["forced_failure"],
                           early=t<deadline and not b["forced_failure"],
                           before_first=row["first"] is None or row["first"]>b["steps"]))
        rows.append(row)
    report=dict(tables=aggregate(results),tray_diagnostic=diagnostic,
                hold_trace_comparisons=checked,hold_trace_differences=differences,
                first={t:sum(r["first"] is not None for r in rows if r["task"]==t) for t in TARGETS},
                verified=sum(len(r["holds"]) for r in rows),
                fixed_minus_deadline=paired(results,"fixed","deadline"),
                fixed_minus_timer=paired(results,"fixed","timer"))
    print(report["first"],report["verified"],report["fixed_minus_deadline"],report["fixed_minus_timer"])
    for k,t in report["tables"].items():
        print(k,t["all"]["success"],t["all"]["mean_steps"],[t[task]["success"] for task in TARGETS])
    write_json(a.output,report)


if __name__=="__main__":
    main()

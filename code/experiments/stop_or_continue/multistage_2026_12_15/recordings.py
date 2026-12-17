"""Prepare *offline* RoboColosseum development recordings for a separate endpoint check."""
from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import sys
import time
import numpy as np
import duckdb
from audit_robocolosseum import REVISION,inventory,fetch,single_path,join_trials
from inspect_yam_release import first_open,right_reopen
from prepare_robocolosseum_prefixes import video_metadata,decode,sampled_frames
from robocolosseum_subtasks import summarize

GROUPS=("cups-pi05","drawer-pi05","cups-gr00t","drawer-gr00t")
PROMPTS={"cups":["Place both outer cups inside the middle cup.","Place at least one outer cup inside the middle cup."],
         "drawer":["Put the bowl in the drawer and close the drawer completely.","Put the bowl in the drawer."]}


def stage(root,group):
    if group not in GROUPS:
        raise ValueError(group)
    task,policy=group.split("-")
    cache=root/group
    entries=inventory(group,REVISION)
    run=str(PurePosixPath(single_path(entries,"episode_logs.json")).parent)
    def get(source,dest):
        for attempt in range(4):
            try:
                return fetch(source,entries[source],cache/dest,REVISION)
            except Exception:
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    def metadata(name):
        return get(single_path(entries,name),name).read_text()
    log=json.loads(metadata("episode_logs.json"))
    stats=summarize(task,log["episodes"])
    if stats["annotated"]!=25:
        raise ValueError(group)
    trials=join_trials(log,[json.loads(l) for l in metadata("log.jsonl").splitlines()],
                       entries,run,group,PROMPTS[task][0])
    if [r["episode"] for r in trials]!=list(range(1,26)):
        raise ValueError("Episode indices")
    schema=json.loads(metadata("info.json"))
    if schema["fps"]!=30 or schema["features"]["action"]["shape"]!=[14]:
        raise ValueError("Unexpected schema")
    file=get(run+"/dataset/data/chunk-000/file-000.parquet","data.parquet")
    rows=duckdb.read_parquet(str(file)).order('"index"').project(
        '"index",episode_index,frame_index,timestamp,action[7],action[14]').fetchall()
    index_file=get(run+"/dataset/meta/episodes/chunk-000/file-000.parquet","meta.parquet")
    lengths=duckdb.read_parquet(str(index_file)).order("episode_index").project(
        "episode_index,dataset_from_index,dataset_to_index,length").fetchall()
    if len(lengths)!=len(trials):
        raise ValueError("Missing command episodes")
    offset=0
    meta={r["episode"]:r for r in log["episodes"]}
    for trial in trials:
        i=trial["episode"]-1
        eid,start,end,n=lengths[i]
        if (eid,start,end)!=(i,offset,offset+n):
            raise ValueError("Invalid command boundaries")
        # Standalone MP4s and the LeRobot table have different sample counts.
        # Join only at episode level. Do not align individual command/video frames.
        trial["command_samples"]=n
        batch=rows[offset:offset+n]
        if len(batch)!=n or any((k,ep,f,round(t*30))!=(offset+j,i,j,j) for j,(k,ep,f,t,*_) in enumerate(batch)):
            raise ValueError(f"Frame mismatch {group} {i}")
        offset+=n
        c=[(left,right) for *_,left,right in batch]
        trial["cue"]=first_open(c)
        trial["second"]=right_reopen(c,trial["cue"])
        trial["subtasks"]=meta[i+1]["subtask_scores"]
    if len(rows)!=offset:
        raise ValueError(group)
    if policy=="pi05":
        known=Path(__file__).resolve().parents[1]/"results/offline_robocolosseum/yam_release_cues.csv"
        with known.open() as f:
            checks=[x for x in csv.DictReader(f) if x["task"]==task]
        for r,x in zip(trials,checks,strict=True):
            for k in ("cue","second"):
                if r[k]!=(int(x[k]) if x[k] else None):
                    raise ValueError("Existing cue mismatch")
    def prep(r):
        destination=root/"clips"/(r["id"]+".npz")
        if not destination.exists():
            video=get(r["top"],r["id"]+".mp4")
            n,fps=video_metadata(video)
            if fps!=30 or n!=r["frames"]:
                raise ValueError(f"Frame alignment {r['id']} {n} {fps}")
            # Only the final prefix is scored against the final human label.
            indices=sampled_frames(n-1)
            images=decode(video,indices)
            np.savez_compressed(destination,images=images)
        return {k:r[k] for k in ("id","frames","command_samples","cue","second","human_outcome","subtasks")}
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(prep,trials))
    (root/(group+".json")).write_text(json.dumps(records,sort_keys=True,indent=2)+"\n")
    print(group,len(records),"ok",flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    (root/"clips").mkdir(exist_ok=True,parents=True)
    for g in GROUPS:
        stage(root,g)

"""Bundle small numerical results or reproduce the analysis from the bundled data."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DEFAULT = HERE/"results"/"records.json.gz"


def bundle(root, destination):
    files=[]
    for table, prefix, mode in (("collection.tsv","roboeval-pending-plan-study850-","manifest.json"),
                                ("holds.tsv","sd850-holds-","*.json"),("scores.tsv","sd850-scores-","*.json"),
                                ("learn.id","sd850-learn-","*.json"),("offset.id","sd850-offset-","*.json"),
                                ("settle.id","sd850-settle-","settle.json"),
                                ("event.id","sd850-event-","calibration.json"),
                                ("transfer.id","sd850-eventx-","transfer.json"),
                                ("replayed.id","sd850-replayed-","results/*.json"),
                                ("tray.id","sd850-tray-","*.json"),
                                ("live.id","sd850-live-","results/*.json")):
        for line in (HERE/table).read_text().splitlines():
            job = line.split()[-1]
            files.extend(sorted((root/(prefix+job)).glob(mode)))
    data={str(f.relative_to(root)):json.loads(f.read_text()) for f in files}
    if len(data)!=4+240+480+6+4+1+1+1+63+2+64:
        raise ValueError(f"Incomplete numerical archive ({len(data)})")
    with gzip.GzipFile(filename=destination,mode="xb",mtime=0) as f:
        f.write(json.dumps(data,separators=(",",":"),sort_keys=True,allow_nan=False).encode())


def reproduce(archive,out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        with gzip.open(archive) as f:
            files=json.load(f)
        for rel,record in files.items():
            path=root/rel
            if not path.resolve().is_relative_to(root) or path.suffix!=".json":
                raise ValueError(rel)
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(json.dumps(record))
        env=dict(os.environ, PYTHONPATH=str(HERE.parent), OPENBLAS_NUM_THREADS="1")
        for script,target in [("audit","audit.json"),("evaluate",""),("sensitivity",""),
                              ("fewshot","fewshot.json"),("adapt","adapt.json"),("check_settle",""),
                              ("acceptance","acceptance.json"),("scripted_report","scripted.json")]:
            subprocess.run([sys.executable,str(HERE/(script+".py")),"--runs",str(root),"--output",str(out/target)],
                           env=env,cwd=HERE,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pack",type=Path,help="Directory containing downloaded numerical job outputs")
    p.add_argument("--archive",type=Path,default=DEFAULT)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.pack:
        bundle(a.pack,a.archive)
    if a.output:
        reproduce(a.archive,a.output)
    if not (a.pack or a.output):
        p.error("Provide --output to reproduce or --pack to archive the run summaries")

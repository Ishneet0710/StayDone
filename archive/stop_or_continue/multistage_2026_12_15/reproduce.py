"""Reproduce the numerical summaries from the archived branch records and feature outputs."""
from pathlib import Path
import os
import sys
import subprocess
import tarfile
import tempfile
import argparse
import gzip

HERE=Path(__file__).resolve().parent
DATA=HERE/"results"


def archive(root):
    groups={"sd860-branch-*/*.json":240,"sd860-visual-*/*.json":352,"sd860-visual-*/*.npz":316,
            "sd860-script-*/branches/*.json":64,"sd860-rescore-*/visual/*.json":64,
            "sd860-rescore-*/visual/*.npz":96,"sd860-override-*/verified/*.json":240}
    paths=[]
    for glob,n in groups.items():
        files=sorted(root.glob(glob))
        if len(files)!=n or any(f.is_symlink() or not f.is_file() for f in files):
            raise ValueError((glob,len(files)))
        paths.extend(files)
    with gzip.GzipFile(str(DATA/"inputs.tar.gz"),"wb",compresslevel=6,mtime=0) as gz:
        with tarfile.open(fileobj=gz,mode="w") as tar:
            for f in paths:
                info=tarfile.TarInfo(f.relative_to(root).as_posix())
                info.size=f.stat().st_size
                with f.open("rb") as stream:
                    tar.addfile(info,stream)
    print(len(paths),"numerical inputs")


def verify(work):
    with tarfile.open(DATA/"inputs.tar.gz") as tar:
        tar.extractall(work,filter="data")
    jobenv=dict(os.environ,PYTHONPATH=os.pathsep.join([str(HERE.parent),str(HERE.parent/"offline")]),
                OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    def run(script,name,*args,check=True):
        out=work/name
        subprocess.run([sys.executable,script+".py",*args,"--output",out],cwd=HERE,env=jobenv,
                       check=True,stdout=subprocess.DEVNULL)
        if check:
            if (DATA/name).read_bytes()!=out.read_bytes():
                raise ValueError("Output differs from reference "+name)
            print("Matched",name,flush=True)
    base=["--runs",work]
    run("readout","source.json",*base,"--source-only",check=False)
    run("compare","source_settings.json",*base,"--source-only","--fit",work/"source.json")
    for fit,report,args in [("fit.json","compare.json",[]),("script_fit.json","scripted.json",["--scripted"])]:
        run("readout",fit,*base,*args)
        run("compare",report,*base,*args,"--fit",work/fit)
    run("audit","audit.json",*base,"--results",work)
    run("settling","settling.json",*base)
    run("override_report","override.json",*base,"--kernels",DATA/"override_kernel.npz")
    run("recorded_report","recorded.json")
    run("reference_report","reference.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pack",type=Path,help="Optional source runs directory for rebuilding the archive.")
    a=p.parse_args()
    if a.pack:
        archive(a.pack)
    with tempfile.TemporaryDirectory() as path:
        verify(Path(path))

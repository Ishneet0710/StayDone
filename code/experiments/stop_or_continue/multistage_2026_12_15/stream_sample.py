"""Sample public development videos at a fixed clock, without using their outcome annotations."""
import sys
import io
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from prepare_robocolosseum_prefixes import decode,video_metadata


def process(root,trial):
    name,frames=trial["id"],trial["frames"]
    path=root/name.rsplit("-",1)[0]/(name+".mp4")
    target=root/"stream"/(name+".npz")
    if target.exists():
        with np.load(target) as f:
            if f["frames"].item()!=frames or f["ticks"].tolist()!=list(range(0,frames,15)):
                raise ValueError("Cached frames differ")
        return
    count,fps=video_metadata(path)
    if count!=frames or fps!=30:
        raise ValueError(path)
    ticks=list(range(0,count,15))
    x=decode(path,ticks)
    chunks=[]
    offsets=[0]
    with np.load(root/"clips"/(name+".npz")) as f:
        if not np.array_equal(x[0],f["images"][0]):
            raise ValueError("Start differs "+name)
    for image in x:
        stream=io.BytesIO()
        Image.fromarray(image).save(stream,format="JPEG",quality=95,subsampling=0)
        chunks.append(stream.getvalue())
        offsets.append(offsets[-1]+len(chunks[-1]))
    temp=target.with_suffix(".part.npz")
    np.savez(temp,frames=count,ticks=ticks,offsets=offsets,data=np.frombuffer(b"".join(chunks),np.uint8))
    temp.replace(target)
    print(name,len(ticks),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    (root/"stream").mkdir(exist_ok=True)
    trials=[r for task in ("drawer","cups") for policy in ("gr00t","pi05")
            for r in json.loads((root/(task+"-"+policy+".json")).read_text())]
    if len(trials)!=100:
        raise ValueError("Missing trials")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda r:process(root,r),trials))

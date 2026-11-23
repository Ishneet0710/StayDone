import glob, re, json, numpy as np, random
from PIL import Image, ImageDraw
R="/mnt/nas/ishneet/qplan/data/rollouts/fastwam_heldout_fixedH"
L=json.load(open(f"{R}/oracle_labels.json")); instr={(int(v['task_id']),int(v['trial'])):v.get('instruction','') for v in L.values()}
cands=[]
for f in glob.glob(f"{R}/**/*.npz", recursive=True):
    m=re.search(r"task(\d+)/trial(\d+)",f); z=np.load(f,allow_pickle=True); tr=z["success_trace"].astype(bool)
    if not tr.any() or tr[-1]: continue
    a=int(np.argmax(tr)); runlen=int(np.argmax(~tr[a:])) if (~tr[a:]).any() else 0
    if runlen>=25: cands.append((f,a,a+runlen,(int(m.group(1)),int(m.group(2)))))
random.Random(0).shuffle(cands); print("stable-undo episodes:",len(cands))
for n,(f,a,u,k) in enumerate(cands[:12]):
    z=np.load(f,allow_pickle=True); t=z["t"]; img=z["img_primary"]
    idx=[int(np.searchsorted(t,x)) for x in (a, u-1, min(u+40,699), 699)]; idx=[min(i,len(t)-1) for i in idx]
    W=224; sheet=Image.new("RGB",(W*4,W+30),"white"); d=ImageDraw.Draw(sheet)
    for j,(i,lab) in enumerate(zip(idx,("first success","last success","undo+40","step 700"))):
        im=Image.fromarray(img[i]).rotate(180) ; sheet.paste(im,(j*W,30)); d.text((j*W+4,4),f"{lab} t={t[i]}",fill="black")
    d.text((4,16),instr.get(k,'')[:110],fill="blue")
    sheet.save(f"undo_sheets/fastwam_{n:02d}_task{k[0]}_tr{k[1]}.png")
print("ok")

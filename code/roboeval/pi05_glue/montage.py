import sys,numpy as np
from PIL import Image
# usage: montage.py npz out.png [cams...] ; rows = frames at steps around first success and later; cols = cams
z=np.load(sys.argv[1]); out=sys.argv[2]; cams=sys.argv[3:] or ['front','external']
s=z['succ']; t=z['t']; fs=int(np.argmax(s))+1
# pick frames: first success, then every ~ (L-fs)/5 later
idx=[int(np.argmin(abs(t-fs)))]
rest=np.linspace(idx[0],len(t)-1,6)[1:].astype(int); idx+=list(rest)
rows=[]
for i in idx:
    row=[]
    for c in cams:
        a=z[c][i]; a=np.transpose(a,(1,2,0)) if a.shape[0]==3 else a
        row.append(a)
    rows.append(np.concatenate(row,1))
img=np.concatenate(rows,0)
Image.fromarray(img).resize((img.shape[1]//2,img.shape[0]//2)).save(out)
print('steps',[int(t[i]) for i in idx],'succ at those',[int(s[t[i]-1]) for i in idx],'first success',fs)

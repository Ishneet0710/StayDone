import numpy as np, json, sys
from PIL import Image, ImageDraw
from scipy import ndimage
R='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/filmstrip/'
M={i['instance']:i for i in json.load(open(R+'manifest.json'))['instances']}
rows=['pi05_fresh_task746','fastwam_fresh_task2005','pi05_fresh_task535','pi05_fresh_task492']
cols=['approach','success_reached','staydone_stop','fixedcap_hold_end','clock_robometer_hold_end','staydone_hold_end']
kpkey={'approach':'staydone_approach','success_reached':'staydone_success_reached','staydone_stop':'staydone_staydone_stop',
       'staydone_hold_end':'staydone_staydone_hold_end','fixedcap_hold_end':'fixedcap_hold_end','clock_robometer_hold_end':'clock_robometer_hold_end'}
BLUE=np.array([31,78,158]); VERM=np.array([228,87,46]); GREY=np.array([201,205,211])
base=Image.open('fig4_ph.png').convert('RGB'); A=np.array(base).astype(float)
r,g,b=A[...,0],A[...,1],A[...,2]
core=(r>200)&(g<90)&(b>200); fringe=(r>140)&(b>140)&(r-g>50)&(b-g>50)
lab,n=ndimage.label(core); objs=ndimage.find_objects(lab)
comps=[(i+1,sl) for i,sl in enumerate(objs) if (lab[sl]==i+1).sum()>3000]
cells=[c for c in comps if c[1][0].stop-c[1][0].start>100]; rings=[c for c in comps if c[1][0].stop-c[1][0].start<=100]
cells.sort(key=lambda c:(round(c[1][0].start/60),c[1][1].start)); assert len(cells)==24, len(cells)
def kp(inst,col):
    p=M[inst]['key_object']['pixel_xy_saved_agentview'].get(kpkey[col])
    x,y=p if p else (512,450)
    if x<40: x=110   # moka pot body centre is just off-frame after being knocked off; visible part near x~110
    if inst=='fastwam_fresh_task2005': x,y=190,600     # microwave door handle (door state)
    if inst=='pi05_fresh_task492': x,y=660,430         # caddy back compartment
    return x,y
def crop(img,W,H,cx,cy,hfrac):
    iw,ih=img.size; ch=int(ih*hfrac); cw=int(ch*W/H)
    if cw>iw: cw=iw; ch=int(cw*H/W)
    x0=int(np.clip(cx-cw/2,0,iw-cw)); y0=int(np.clip(cy-ch/2,0,ih-ch))
    return np.array(img.crop((x0,y0,x0+cw,y0+ch)).resize((W,H),Image.LANCZOS)).astype(float)
def fill(lid,sl,patch_fn):
    y0,y1,x0,x1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop
    m=(lab[y0:y1,x0:x1]==lid); m=m|(ndimage.binary_dilation(m,iterations=3)&fringe[y0:y1,x0:x1])
    mag=np.clip(((A[y0:y1,x0:x1,0]+A[y0:y1,x0:x1,2])/2-A[y0:y1,x0:x1,1]-40)/120,0,1)
    al=np.where(core[y0:y1,x0:x1],1.0,mag)*m
    P=patch_fn(x1-x0,y1-y0); A[y0:y1,x0:x1]=A[y0:y1,x0:x1]*(1-al[...,None])+P*al[...,None]
for k,(lid,sl) in enumerate(cells):
    ri,ci=divmod(k,6); inst=rows[ri]; col=cols[ci]
    img=Image.open(R+M[inst]['frames'][col]).convert('RGB')
    kx,ky=kp(inst,col); cx,cy=(kx+512)/2,(ky+460)/2
    fill(lid,sl,lambda W,H: crop(img,W,H,cx,cy,0.62))
    if ci>=3:   # zoom ring inside this cell
        for rid,rs in rings:
            if rs[0].start>=sl[0].start and rs[0].stop<=sl[0].stop and rs[1].start>=sl[1].start and rs[1].stop<=sl[1].stop:
                fill(rid,rs,lambda W,H: crop(img,W,H,kx,ky,0.26))
# timeline strips
cy_=(r<80)&(g>200)&(b>200); labc,nc=ndimage.label(cy_)
strips=sorted([sl for i,sl in enumerate(ndimage.find_objects(labc)) if (labc[sl]==i+1).sum()>3000],key=lambda s:s[0].start)
CAP=520
for ri,sl in enumerate(strips):
    inst=M[rows[ri]]; tr=inst['staydone_trace']['success_logged_steps_1_to_700'][:CAP]; fs=inst['staydone_trace']['first_success_step']
    y0,y1,x0,x1=sl[0].start-1,sl[0].stop+1,sl[1].start-1,sl[1].stop+1
    W=x1-x0
    for x in range(W):
        t=min(int(x/W*CAP),CAP-1); s=tr[t]
        c=GREY if t+1<fs else (BLUE if s else VERM)
        A[y0:y1,x0+x]=c
    im=Image.fromarray(np.clip(A,0,255).astype(np.uint8)); d=ImageDraw.Draw(im)
    for key,wd in [('approach',2),('success_reached',2),('staydone_stop',5)]:
        t=inst['times_steps'][key]; xx=x0+int(t/CAP*W)
        d.line([(xx,y0-4),(xx,y1+4)],fill=(0,0,0),width=wd)
    A=np.array(im).astype(float)
# recolour legend squares to the paper palette
H=A.shape[0]; bot=slice(int(H*0.92),H)
L=A[bot]; lr,lg,lb=L[...,0],L[...,1],L[...,2]
L[(lb>180)&(lr<90)&(lg<110)]=BLUE; L[(lr>200)&(lg<140)&(lb<90)]=VERM; A[bot]=L
pr,pg,pb=A[...,0],A[...,1],A[...,2]
pink=(pr>190)&(pb>170)&(pr-pg>35)&(pb-pg>25)
A[pink]=[255,255,255]
Image.fromarray(np.clip(A,0,255).astype(np.uint8)).save(sys.argv[1]); print('ok')

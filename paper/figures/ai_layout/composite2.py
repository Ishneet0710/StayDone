import numpy as np, json, sys
from PIL import Image
from scipy import ndimage
R='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/filmstrip/'
inst=[i for i in json.load(open(R+'manifest.json'))['instances'] if i['instance']=='pi05_fresh_task746'][0]
F=inst['frames']; BLUE=np.array([31,78,158]); VERM=np.array([228,87,46]); GREY=np.array([201,205,211])
A=np.array(Image.open('fig2_mock.png').convert('RGB')).astype(float)
r,g,b=A[...,0],A[...,1],A[...,2]
core=(r>200)&(g<90)&(b>200); fringe=(r>140)&(b>140)&(r-g>50)&(b-g>50)
lab,n=ndimage.label(core); comps=[(i+1,sl) for i,sl in enumerate(ndimage.find_objects(lab)) if (lab[sl]==i+1).sum()>3000]
comps.sort(key=lambda c:c[1][1].start); print([ (c[1][1].start,c[1][0].start) for c in comps])
def crop(img,W,H,cx,cy,hfrac):
    iw,ih=img.size; ch=int(ih*hfrac); cw=int(ch*W/H)
    if cw>iw: cw=iw; ch=int(cw*H/W)
    x0=int(np.clip(cx-cw/2,0,iw-cw)); y0=int(np.clip(cy-ch/2,0,ih-ch))
    return np.array(img.crop((x0,y0,x0+cw,y0+ch)).resize((W,H),Image.LANCZOS)).astype(float)
def fill(lid,sl,img,cx,cy,hf):
    y0,y1,x0,x1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop
    m=(lab[y0:y1,x0:x1]==lid); m=m|(ndimage.binary_dilation(m,iterations=3)&fringe[y0:y1,x0:x1])
    mag=np.clip(((A[y0:y1,x0:x1,0]+A[y0:y1,x0:x1,2])/2-A[y0:y1,x0:x1,1]-40)/120,0,1)
    al=np.where(core[y0:y1,x0:x1],1.0,mag)*m
    A[y0:y1,x0:x1]=A[y0:y1,x0:x1]*(1-al[...,None])+crop(img,x1-x0,y1-y0,cx,cy,hf)*al[...,None]
spec=[(F['approach'],300,450,0.55),(F['success_reached'],250,430,0.55),(F['fixedcap_hold_end'],250,420,0.55),
      (F['staydone_stop'],300,420,0.6),(F['staydone_hold_end'],350,420,0.7)]
for (lid,sl),(f,cx,cy,hf) in zip(comps,spec):
    fill(lid,sl,Image.open(R+f).convert('RGB'),cx,cy,hf)
# label strip = real per-step success of the continued rollout (to 700 steps)
cy_=(r<80)&(g>200)&(b>200); labc,nc=ndimage.label(cy_)
sl=max(ndimage.find_objects(labc),key=lambda s:(s[0].stop-s[0].start)*(s[1].stop-s[1].start))
tr=inst['staydone_trace']['success_logged_steps_1_to_700']; fs=inst['staydone_trace']['first_success_step']
y0,y1,x0,x1=sl[0].start-1,sl[0].stop+1,sl[1].start-1,sl[1].stop+1; W=x1-x0
for x in range(W):
    t=min(int(x/W*700),699); A[y0:y1,x0+x]=GREY if t+1<fs else (BLUE if tr[t] else VERM)
pr,pg,pb=A[...,0],A[...,1],A[...,2]; A[(pr>190)&(pb>170)&(pr-pg>35)&(pb-pg>25)]=[255,255,255]
Image.fromarray(np.clip(A,0,255).astype(np.uint8)).save(sys.argv[1]); print('ok')

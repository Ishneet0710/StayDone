import numpy as np, json, sys
from PIL import Image
from scipy import ndimage
R='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/filmstrip/'
inst=[i for i in json.load(open(R+'manifest.json'))['instances'] if i['instance']=='pi05_fresh_task746'][0]
F=inst['frames']; BLUE=np.array([31,78,158]); VERM=np.array([228,87,46]); GREY=np.array([201,205,211])
A=np.array(Image.open('fig1v2_ph.png').convert('RGB')).astype(float)
r,g,b=A[...,0],A[...,1],A[...,2]
core=(r>200)&(g<90)&(b>200); fringe=(r>140)&(b>140)&(r-g>50)&(b-g>50)
lab,n=ndimage.label(core); comps=[(i+1,sl) for i,sl in enumerate(ndimage.find_objects(lab)) if (lab[sl]==i+1).sum()>3000]
comps.sort(key=lambda c:(c[1][1].start,c[1][0].start)); print([(c[1][1].start,c[1][0].start,c[1][1].stop-c[1][1].start,c[1][0].stop-c[1][0].start) for c in comps])
def crop(img,W,H,cx,cy,hfrac):
    iw,ih=img.size; ch=int(ih*hfrac); cw=int(ch*W/H)
    if cw>iw: cw=iw; ch=int(cw*H/W)
    x0=int(np.clip(cx-cw/2,0,iw-cw)); y0=int(np.clip(cy-ch/2,0,ih-ch))
    return np.array(img.crop((x0,y0,x0+cw,y0+ch)).resize((W,H),Image.LANCZOS)).astype(float)
def fill(lid,sl,img,cx,cy,hf,fit=False):
    y0,y1,x0,x1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop
    m=(lab[y0:y1,x0:x1]==lid); m=m|(ndimage.binary_dilation(m,iterations=3)&fringe[y0:y1,x0:x1])
    mag=np.clip(((A[y0:y1,x0:x1,0]+A[y0:y1,x0:x1,2])/2-A[y0:y1,x0:x1,1]-40)/120,0,1)
    al=np.where(core[y0:y1,x0:x1],1.0,mag)*m
    if fit:  # letterbox chart on white
        W,H=x1-x0,y1-y0; im=img.copy(); im.thumbnail((W,H),Image.LANCZOS); P=Image.new('RGB',(W,H),'white'); P.paste(im,((W-im.size[0])//2,(H-im.size[1])//2)); P=np.array(P).astype(float)
    else: P=crop(img,x1-x0,y1-y0,cx,cy,hf)
    A[y0:y1,x0:x1]=A[y0:y1,x0:x1]*(1-al[...,None])+P*al[...,None]
CX,CY,HF=330,430,0.62
order=[('success_reached',False),('staydone_stop',False),('fixedcap_at520',False),('staydone_hold_end',False)]
photos=[c for c in comps if c[1][1].start<1450]; chart=[c for c in comps if c[1][1].start>=1450][0]
photos.sort(key=lambda c:(c[1][1].start//200, c[1][0].start))   # A, B, then C (upper), D (lower)
for (lid,sl),(k,_) in zip(photos,order): fill(lid,sl,Image.open(R+F[k]).convert('RGB'),CX,CY,HF)
fill(chart[0],chart[1],Image.open('fig1v2_chart.png').convert('RGB'),0,0,0,fit=True)
# strip: real per-step labels from the stop (s270) to the cap (s520) on the continued rollout
cy_=(r<80)&(g>200)&(b>200); labc,nc=ndimage.label(cy_)
sl=max(ndimage.find_objects(labc),key=lambda s:(s[0].stop-s[0].start)*(s[1].stop-s[1].start))
tr=inst['staydone_trace']['success_logged_steps_1_to_700']; t0,t1=270,520
y0,y1,x0,x1=sl[0].start-1,sl[0].stop+1,sl[1].start-1,sl[1].stop+1; W=x1-x0
for x in range(W):
    t=t0+int(x/W*(t1-t0)); A[y0:y1,x0+x]=BLUE if tr[min(t,699)-1] else VERM
pr,pg,pb=A[...,0],A[...,1],A[...,2]; A[(pr>190)&(pb>170)&(pr-pg>35)&(pb-pg>25)]=[255,255,255]
Image.fromarray(np.clip(A,0,255).astype(np.uint8)).save(sys.argv[1]); print('ok')

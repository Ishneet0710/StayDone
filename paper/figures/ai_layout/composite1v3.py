import numpy as np, sys
from PIL import Image
from scipy import ndimage
H='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/hero/pi05_task16_trial1_mokapot/'
G='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/hero_v2/pi05_task16_trial1_mokapot/'
A=np.array(Image.open('fig1v3_ph.png').convert('RGB')).astype(float)
r,g,b=A[...,0],A[...,1],A[...,2]
core=(r>200)&(g<90)&(b>200); fringe=(r>140)&(b>140)&(r-g>50)&(b-g>50)
lab,n=ndimage.label(core); comps=[(i+1,sl) for i,sl in enumerate(ndimage.find_objects(lab)) if (lab[sl]==i+1).sum()>3000]
for c in comps: print(c[0],'x',c[1][1].start,c[1][1].stop,'y',c[1][0].start,c[1][0].stop)
def fill(lid,sl,img,box=None,center=None,hf=1.0):
    ids=lid if isinstance(lid,list) else [lid]
    ys,xs=np.where(np.isin(lab,ids)); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; W,Hh=x1-x0,y1-y0
    m=np.isin(lab[y0:y1,x0:x1],ids); m=m|(ndimage.binary_dilation(m,iterations=3)&fringe[y0:y1,x0:x1])
    mag=np.clip(((A[y0:y1,x0:x1,0]+A[y0:y1,x0:x1,2])/2-A[y0:y1,x0:x1,1]-40)/120,0,1)
    al=np.where(core[y0:y1,x0:x1],1.0,mag)*m
    iw,ih=img.size
    if box is None:
        ch=int(ih*hf); cw=int(ch*W/Hh)
        if cw>iw: cw=iw; ch=int(cw*Hh/W)
        cx,cy=center if center else (iw/2,ih/2)
        bx0=int(np.clip(cx-cw/2,0,iw-cw)); by0=int(np.clip(cy-ch/2,0,ih-ch)); box=(bx0,by0,bx0+cw,by0+ch)
    P=np.array(img.crop(box).resize((W,Hh),Image.LANCZOS)).astype(float)
    A[y0:y1,x0:x1]=A[y0:y1,x0:x1]*(1-al[...,None])+P*al[...,None]
comps.sort(key=lambda c:c[1][1].start)
photo=[c for c in comps if (c[1][0].stop-c[1][0].start)>380]
circ=[c for c in comps if 200<(c[1][0].stop-c[1][0].start)<=380]
extra=[c[0] for c in comps if (c[1][0].stop-c[1][0].start)<=200]
print('photos',len(photo),'circles',len(circ))
f1=Image.open(H+'threequarter_continue_key_first_success_f227.png').convert('RGB')
f2=Image.open(G+'composite_crop.png').convert('RGB')
f3=Image.open(H+'threequarter_hold_key_hold_end_f380.png').convert('RGB')
f4=Image.open(H+'crop_threequarter_undone_offburner_continue_f450.png').convert('RGB')
fill(*photo[0],f1,center=(560,520),hf=0.86)
fill([photo[1][0]]+extra,None,f2,center=(400,420),hf=0.72)
fill(*photo[2],f3,center=(560,520),hf=0.86)
for c in circ: fill(*c,f4,center=(260,250),hf=0.9)
pr,pg,pb=A[...,0],A[...,1],A[...,2]; A[(pr>190)&(pb>170)&(pr-pg>35)&(pb-pg>25)]=[255,255,255]
Image.fromarray(np.clip(A,0,255).astype(np.uint8)).save(sys.argv[1]); print('ok')

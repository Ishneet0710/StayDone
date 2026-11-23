import numpy as np, sys
from PIL import Image
from scipy import ndimage
H='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/hero/pi05_task16_trial1_mokapot/'
A=np.array(Image.open('fig2v2_ph.png').convert('RGB')).astype(float)
r,g,b=A[...,0],A[...,1],A[...,2]
core=(r>200)&(g<90)&(b>200); fringe=(r>140)&(b>140)&(r-g>50)&(b-g>50)
lab,n=ndimage.label(core); comps=[(i+1,sl) for i,sl in enumerate(ndimage.find_objects(lab)) if (lab[sl]==i+1).sum()>3000]
comps.sort(key=lambda c:(c[1][0].start//150,c[1][1].start)); print([(c[1][1].start,c[1][0].start) for c in comps])
def fill(lid,sl,img,center=None,hf=1.0):
    y0,y1,x0,x1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop; W,Hh=x1-x0,y1-y0
    m=(lab[y0:y1,x0:x1]==lid); m=m|(ndimage.binary_dilation(m,iterations=3)&fringe[y0:y1,x0:x1])
    mag=np.clip(((A[y0:y1,x0:x1,0]+A[y0:y1,x0:x1,2])/2-A[y0:y1,x0:x1,1]-40)/120,0,1)
    al=np.where(core[y0:y1,x0:x1],1.0,mag)*m
    iw,ih=img.size; ch=int(ih*hf); cw=int(ch*W/Hh)
    if cw>iw: cw=iw; ch=int(cw*Hh/W)
    cx,cy=center if center else (iw/2,ih/2)
    bx0=int(np.clip(cx-cw/2,0,iw-cw)); by0=int(np.clip(cy-ch/2,0,ih-ch))
    P=np.array(img.crop((bx0,by0,bx0+cw,by0+ch)).resize((W,Hh),Image.LANCZOS)).astype(float)
    A[y0:y1,x0:x1]=A[y0:y1,x0:x1]*(1-al[...,None])+P*al[...,None]
L=lambda f: Image.open(H+f).convert('RGB')
appr=L('extra_raw/threequarter_continue_f150.png') if __import__('os').path.exists(H+'extra_raw/threequarter_continue_f150.png') else L('crop_threequarter_approach_continue_f150.png')
succ=L('threequarter_continue_key_first_success_f227.png'); stop=L('threequarter_continue_key_staydone_stop_f280.png')
undo=L('threequarter_continue_key_undo_f440.png'); hold=L('threequarter_hold_key_hold_end_f380.png')
C=(560,520); HF=0.78
seq=[appr,succ,stop,undo, appr,succ, stop,hold]   # top row: 4 film + 2 cut; bottom: current, left-behind
for (lid,sl),img in zip(comps,seq): fill(lid,sl,img,center=C,hf=HF)
pr,pg,pb=A[...,0],A[...,1],A[...,2]; A[(pr>190)&(pb>170)&(pr-pg>35)&(pb-pg>25)]=[255,255,255]
Image.fromarray(np.clip(A,0,255).astype(np.uint8)).save(sys.argv[1]); print('ok',len(comps))

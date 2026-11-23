import numpy as np, sys
from PIL import Image, ImageFilter
from scipy import ndimage
D='/mnt/nas/ishneet/qplan/paper/latex/figures/assets/filmstrip/pi05_fresh_task746/'
base=Image.open('fig1_ph.png').convert('RGB'); A=np.array(base).astype(float)
r,g,b=A[...,0],A[...,1],A[...,2]
core=(r>200)&(g<90)&(b>200)
fringe=(r>140)&(b>140)&(r-g>50)&(b-g>50)          # anti-aliased magenta edges
lab,n=ndimage.label(core)
def slot_mask(ids):
    m=np.isin(lab,ids); m2=ndimage.binary_dilation(m,iterations=3)&fringe
    return m|m2
def crop_cover(img, W, H, cx, cy, scale):
    # crop a W:H window from img (1024^2) centred at (cx,cy) with height = scale*img_h, clamped
    iw,ih=img.size; ch=int(ih*scale); cw=int(ch*W/H)
    if cw>iw: cw=iw; ch=int(cw*H/W)
    x0=int(np.clip(cx-cw/2,0,iw-cw)); y0=int(np.clip(cy-ch/2,0,ih-ch))
    return img.crop((x0,y0,x0+cw,y0+ch)).resize((W,H),Image.LANCZOS)
def paste(ids, frame, cx, cy, scale):
    m=slot_mask(ids); ys,xs=np.where(m); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    fr=Image.open(D+frame).convert('RGB')
    patch=np.array(crop_cover(fr,x1-x0,y1-y0,cx,cy,scale)).astype(float)
    sub=m[y0:y1,x0:x1]
    # soft alpha at fringe: magenta-ness
    mag=np.clip(((A[y0:y1,x0:x1,0]+A[y0:y1,x0:x1,2])/2-A[y0:y1,x0:x1,1]-40)/120,0,1)
    alpha=np.where(core[y0:y1,x0:x1],1.0,mag)*sub
    A[y0:y1,x0:x1]=A[y0:y1,x0:x1]*(1-alpha[...,None])+patch*alpha[...,None]
# frames (1024x1024 agentview; pot near x~140,y~430; robot above)
paste([5],'staydone_att0_success_reached_s216.png', 330, 420, 0.62)   # left big: success reached
paste([2,3],'fixedcap_hold_end_s620.png', 300, 360, 0.50)            # top-right: knocked off
paste([7],'staydone_att0_staydone_hold_end_s370.png', 400, 380, 0.48) # bottom-right: still done
paste([1],'fixedcap_hold_end_s620.png', 170, 400, 0.30)              # zoom circle on fallen pot
paste([6],'staydone_att0_staydone_stop_s270.png', 260, 400, 0.55)    # panel (b) current frame
r2,g2,b2=A[...,0],A[...,1],A[...,2]
left=(r2>180)&(g2<120)&(b2>180)
A[ndimage.binary_dilation(left,iterations=2)]=[245,245,250]
Image.fromarray(np.clip(A,0,255).astype(np.uint8)).save(sys.argv[1] if len(sys.argv)>1 else 'fig1_comp.png')
print('ok')

# Fig 1 v4: post-edit of fig1_v3.png. Removes the middle->right arrow and draws a fork from the
# first arrow down and under the middle panel up into the StayDone panel, so the figure reads
# as two outcomes of one rollout (continue vs StayDone stop), not as a recovery. No new pixels in photos.
from PIL import Image, ImageDraw, ImageFont
im=Image.open('fig1_v3.png').convert('RGB'); W,H=im.size; EXT=78
out=Image.new('RGB',(W,H+EXT),'white'); out.paste(im,(0,0)); d=ImageDraw.Draw(out)
d.rectangle([1330,322,1374,358],fill='white')            # remove second arrow
blue=(2,67,158); lw=5; x0=582; yb=H+40; x1=1606
d.line([(x0,347),(x0,yb)],fill=blue,width=lw)            # drop from first arrow
d.line([(x0-2,yb),(x1+2,yb)],fill=blue,width=lw)          # run under middle panel
d.line([(x1,yb),(x1,H+10)],fill=blue,width=lw)            # rise to StayDone panel
d.polygon([(x1-13,H+14),(x1+13,H+14),(x1,H-6)],fill=blue)
d.ellipse([x0-6,341-6,x0+6,341+6],fill=(34,34,34))
f=ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Bold.otf',30)
t='same rollout: StayDone stops it before the undo'
tw=d.textlength(t,font=f); cx=(x0+x1)/2
d.rectangle([cx-tw/2-14,yb-22,cx+tw/2+14,yb+22],fill='white')
d.text((cx,yb),t,font=f,fill=blue,anchor='mm')
out.save('fig1_v4.png'); print(out.size)

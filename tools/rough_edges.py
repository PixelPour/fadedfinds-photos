import glob,cv2,numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw
R='/home/claude/fadedfinds-photos/'; out=[]
E=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
for f in sorted(glob.glob(R+'[0-3k]*/*.jpg')):
    if 'k23' in f: continue
    b=cv2.imread(f); s=1200/max(b.shape); b=cv2.resize(b,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    g=b.astype(int); bg=(g.min(2)>195)&(np.ptp(g,2)<9); bg=cv2.morphologyEx(bg.astype(np.uint8),cv2.MORPH_OPEN,E(4))
    lb,n=ndi.label(bg); 
    if n==0: continue
    sz=ndi.sum(bg,lb,range(1,n+1)); bg=np.isin(lb,1+np.where(sz>.01*bg.size)[0]); m=(~bg).astype(np.uint8)
    if bg.mean()<.05: continue
    p=cv2.copyMakeBorder(m,40,40,40,40,cv2.BORDER_REPLICATE)
    d=(cv2.morphologyEx(p,cv2.MORPH_CLOSE,E(9))!=p)|(cv2.morphologyEx(p,cv2.MORPH_OPEN,E(9))!=p); d=d[40:-40,40:-40]
    d=cv2.morphologyEx(d.astype(np.uint8),cv2.MORPH_OPEN,E(1)).astype(np.float32); h=cv2.boxFilter(d,-1,(181,181),normalize=False)
    y,x=np.unravel_index(h.argmax(),h.shape); out.append((h.max(),f[len(R):],x,y))
out.sort(reverse=True); print(len(out)); 
C=[]
for i,(v,f,x,y) in enumerate(out[:60]):
    im=Image.open(R+f).convert('RGB'); s=max(im.size)/1200; x,y=x*s,y*s; r=150*s; x=min(max(x,r),im.width-r);y=min(max(y,r),im.height-r)
    c=im.crop((int(x-r),int(y-r),int(x+r),int(y+r))).resize((300,300)).point(lambda v:min(255,int((v/255)**.7*255))); ImageDraw.Draw(c).text((3,3),f'{i} {f[:22]} {f.split("/")[1][:14]}',fill='red'); C.append(c); print(i,int(v),f)
for k in (0,30):
    S=Image.new('RGB',(6*303,5*303))
    for i,c in enumerate(C[k:k+30]): S.paste(c,(i%6*303,i//6*303))
    S.save(f'/tmp/r{k}.jpg')

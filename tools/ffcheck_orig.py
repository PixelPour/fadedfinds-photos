#!/usr/bin/env python3
"""Second check, run in the ORIGINAL photo's coordinates before compositing.
ffcheck_orig.py original.jpg mask.npy  (mask: 1=garment/tape, same size as original)
Builds colour models of garment (deep inside mask) and table (far outside mask), then looks in a
30px band either side of the cut edge for: garment-coloured pixels left OUTSIDE (cut off) and
table-coloured pixels left INSIDE (table remnant). Writes overlay to qa_out/<name>__orig.jpg."""
import sys,os,numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
def main(orig,maskp,out='qa_out'):
    F=np.asarray(Image.open(orig).convert('RGB')); M=np.load(maskp)>0.5
    lab=cv2.cvtColor(cv2.GaussianBlur(F,(0,0),2),cv2.COLOR_RGB2LAB).astype(np.float32)
    k=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    tape=(lab[...,2]-128>30)&(lab[...,0]>110)
    inside=(cv2.erode(M.astype(np.uint8),k(40))>0)&~tape
    outside=(cv2.erode((~M).astype(np.uint8),k(40))>0)&~tape
    def model(sel):
        X=lab[sel][::max(1,sel.sum()//40000)]
        crit=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,1.0)
        _,_,C=cv2.kmeans(X,8,None,crit,3,cv2.KMEANS_PP_CENTERS); return C
    Cg,Ct=model(inside),model(outside)
    def dist(C):
        d=np.min(np.stack([np.linalg.norm(lab-c,axis=2) for c in C],0),0); return d
    dg,dt=dist(Cg),dist(Ct)
    garmentlike=(dg+6<dt); tablelike=(dt+6<dg)
    band_out=(cv2.dilate(M.astype(np.uint8),k(30))>0)&~(cv2.dilate(M.astype(np.uint8),k(4))>0)&~tape
    band_in=(cv2.erode(M.astype(np.uint8),k(4))>0)&~(cv2.erode(M.astype(np.uint8),k(30))>0)&~tape
    cut=band_out&garmentlike; rem=band_in&tablelike
    def blobs(m,mina=400):
        m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,k(3))>0
        lb,n=ndi.label(m); r=[]
        for i in range(1,n+1):
            c=lb==i; a=int(c.sum())
            if a>=mina: ys,xs=np.where(c); r.append((int(xs.mean()),int(ys.mean()),a))
        return r
    C1,C2=blobs(cut),blobs(rem)
    o=F.copy(); o[cut]=(255,0,255); o[rem]=(255,0,0)
    os.makedirs(out,exist_ok=True)
    Image.fromarray(o).resize((F.shape[1]//3,F.shape[0]//3)).save(os.path.join(out,os.path.basename(maskp)+'__orig.jpg'))
    ok=not C1 and not C2
    print(('PASS ' if ok else 'FAIL ')+orig, '' if ok else {'garment_cut_off':C1,'table_left':C2})
    return ok
if __name__=='__main__': sys.exit(0 if main(sys.argv[1],sys.argv[2]) else 1)

#!/usr/bin/env python3
"""FadedFinds photo QA: flags bites/notches, gaps by the tape, spikes/jagged edges and
table/shadow left on the edge of a cut-out on the studio background.
usage: ffcheck.py img.jpg [...]  -> prints PASS/FAIL per image, writes <img>.qa.jpg overlays to ./qa_out"""
import sys,os,json,numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
WAVE_S=float(os.environ.get("WAVE_S","25"))
WAVE_T=float(os.environ.get('WAVE_T','5'))
STEP_T=float(os.environ.get('STEP_T','6'))
OUT=os.environ.get('QA_OUT','qa_out')
def disk(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def fg_mask(F):
    g=cv2.cvtColor(F,cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab=cv2.cvtColor(cv2.GaussianBlur(F,(0,0),1.0),cv2.COLOR_RGB2LAB).astype(np.float32)
    L=lab[...,0]*100/255; a=lab[...,1]-128; b=lab[...,2]-128
    mu=cv2.blur(g,(7,7)); sd=np.sqrt(np.maximum(cv2.blur(g*g,(7,7))-mu*mu,0))
    neutral=(np.abs(a)<3.5)&(b<2.5)&(b>-6)
    bg=neutral&(sd<3.2)&(L>55)
    bg=cv2.morphologyEx(bg.astype(np.uint8),cv2.MORPH_OPEN,disk(2))>0
    fg=~bg
    fg=cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_OPEN,disk(1))>0
    lb,n=ndi.label(fg)
    if n==0: return fg,L,a,b
    sz=ndi.sum(fg,lb,range(1,n+1)); keep=1+np.where(sz>=0.01*sz.max())[0]
    fg=np.isin(lb,keep); fg=ndi.binary_fill_holes(fg)
    return fg,L,a,b
def comps(m,minarea):
    lb,n=ndi.label(m); out=[]
    for i,sl in enumerate(ndi.find_objects(lb),1):
        ar=int((lb[sl]==i).sum())
        if ar>=minarea:
            ys,xs=np.where(lb[sl]==i); out.append((int(xs.mean()+sl[1].start),int(ys.mean()+sl[0].start),ar))
    return out
def check(path):
    F0=np.asarray(Image.open(path).convert('RGB'))
    s=1200/max(F0.shape[:2]); F=cv2.resize(F0,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s<1 else F0
    H,W=F.shape[:2]
    M,L,a,b=fg_mask(F)
    border=np.zeros_like(M); border[:3]=border[-3:]=True; border[:,:3]=border[:,-3:]=True
    nearb=cv2.dilate(border.astype(np.uint8),disk(28))>0
    # A bites / gaps (incl. beside tape)
    bites=(cv2.morphologyEx(M.astype(np.uint8),cv2.MORPH_CLOSE,disk(6))>0)&~M&~nearb
    A=comps(bites,30)
    tape=cv2.dilate(((b>30)&(L>45)).astype(np.uint8),disk(10))>0
    big=(cv2.morphologyEx(M.astype(np.uint8),cv2.MORPH_CLOSE,disk(13))>0)&~M&~nearb
    lb,n=ndi.label(big)
    for i in range(1,n+1):
        c=lb==i
        if c.sum()>=140 and not (c&tape).any():
            ys,xs=np.where(c); A.append((int(xs.mean()),int(ys.mean()),int(c.sum())))
    # B spikes / teeth
    spikes=M&~(cv2.morphologyEx(M.astype(np.uint8),cv2.MORPH_OPEN,disk(4))>0)&~nearb
    B=comps(spikes,30)
    # C roughness
    cs,_=cv2.findContours(M.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    rough=[]
    for c in cs:
        if len(c)<200: continue
        p=c[:,0,:].astype(np.float32)
        ps=np.stack([ndi.gaussian_filter1d(p[:,0],6,mode='wrap'),ndi.gaussian_filter1d(p[:,1],6,mode='wrap')],1)
        l1=np.linalg.norm(np.diff(p,axis=0,append=p[:1]),axis=1).sum(); l2=np.linalg.norm(np.diff(ps,axis=0,append=ps[:1]),axis=1).sum()
        rough.append(round(float(l1/l2),3))
    # E wavy / bitten edge: band-pass deviation of the contour (dents 20-150px long)
    tape_x=cv2.dilate(((b>30)&(L>45)).astype(np.uint8),disk(22))>0
    tape_far=cv2.dilate(((b>30)&(L>45)).astype(np.uint8),disk(70))>0
    wav=[]
    for c in cs:
        if len(c)<300: continue
        p=c[:,0,:].astype(np.float32)
        def sm(sg): return np.stack([ndi.gaussian_filter1d(p[:,0],sg,mode='wrap'),ndi.gaussian_filter1d(p[:,1],sg,mode='wrap')],1)
        p3,p25=sm(3),sm(WAVE_S)
        dev=np.linalg.norm(p3-p25,axis=1)
        xi=np.clip(p[:,0].astype(int),0,W-1); yi=np.clip(p[:,1].astype(int),0,H-1)
        excl=tape_x[yi,xi]|nearb[yi,xi]
        # exclude genuine corners: big turning angle at coarse scale
        d1=np.roll(p25,-30,0)-p25; d0=p25-np.roll(p25,30,0)
        ang=np.degrees(np.arccos(np.clip((d1*d0).sum(1)/(np.linalg.norm(d1,axis=1)*np.linalg.norm(d0,axis=1)+1e-6),-1,1)))
        cornerz=ndi.maximum_filter1d((ang>32).astype(np.uint8),61,mode='wrap')>0
        flag=(dev>WAVE_T)&~excl
        lb,n=ndi.label(flag)
        for i in range(1,n+1):
            idx=np.where(lb==i)[0]
            N=len(p); i0,i1=idx[0],idx[-1]
            u=p25[i0%N]-p25[(i0-45)%N]; v=p25[(i1+45)%N]-p25[i1%N]
            turn=np.degrees(np.arccos(np.clip((u*v).sum()/(np.linalg.norm(u)*np.linalg.norm(v)+1e-6),-1,1)))
            near_tape=tape_far[yi[idx],xi[idx]].any()
            if turn>40 and not near_tape: continue
            if len(idx)>=12: wav.append((int(p[idx,0].mean()),int(p[idx,1].mean()),int(len(idx)),round(float(dev[idx].max()),1)))
    # F step where the garment edge crosses the tape (gap/notch beside the tape)
    steps=[]
    T=cv2.morphologyEx(((b>30)&(L>45)).astype(np.uint8),cv2.MORPH_CLOSE,disk(5))
    lt,nt=ndi.label(T)
    if nt:
        szt=ndi.sum(T,lt,range(1,nt+1)); T=(lt==1+int(np.argmax(szt)))
        ty,tx=np.where(T); cen=np.array([tx.mean(),ty.mean()])
        X=np.stack([tx-cen[0],ty-cen[1]],1); w,V=np.linalg.eigh(X.T@X/len(X)); u=V[:,1]; nrm=V[:,0]
        G=(M&~(cv2.dilate(T.astype(np.uint8),disk(2))>0)).astype(np.uint8)
        cg,_=cv2.findContours(G,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        dT=ndi.distance_transform_edt(~T)
        ends={-1:[],1:[]}
        for c in cg:
            p=c[:,0,:].astype(np.float32); N=len(p)
            if N<60: continue
            xi=np.clip(p[:,0].astype(int),0,W-1); yi=np.clip(p[:,1].astype(int),0,H-1)
            near=dT[yi,xi]<6; onb=nearb[yi,xi]
            # contour runs along tape where near; the garment edge leaves the tape at transitions near->far
            for i in range(N):
                if near[i] and not near[(i+1)%N] or (not near[i] and near[(i+1)%N]):
                    dirn=1 if near[i] else -1
                    idx=[(i+dirn*k)%N for k in range(3,45)]
                    q=p[idx]
                    if onb[[j for j in idx]].any(): continue
                    if (dT[yi[idx],xi[idx]]<5).sum()>10: continue
                    Pq=q-cen; Aq=Pq@u; Dq=Pq@nrm
                    if np.ptp(Dq)<8: continue   # runs parallel to tape: not a crossing
                    k=np.polyfit(Dq,Aq,1); side=int(np.sign(Dq.mean()))
                    ends[side].append((float(np.polyval(k,0)),float(Aq[0])))
        if os.environ.get("QA_DEBUG"): print("ends",ends)
        for a1,r1 in ends[-1]:
            if not ends[1]: break
            a2,r2=min(ends[1],key=lambda e:abs(e[1]-r1))
            if abs(r2-r1)>80: continue
            gap=abs(a1-a2)
            if gap>STEP_T:
                q=cen+u*(a1+a2)/2; steps.append((int(q[0]),int(q[1]),round(gap,1)))
    # D dark fringe (table/shadow) along the edge
    er4=cv2.erode(M.astype(np.uint8),disk(3))>0; er14=cv2.erode(M.astype(np.uint8),disk(12))>0; er6=cv2.erode(M.astype(np.uint8),disk(6))>0
    E=M&~er4&~nearb; I=er6&~er14
    def bandmean(band):
        w=cv2.GaussianBlur(band.astype(np.float32),(0,0),8); v=cv2.GaussianBlur(L*band,(0,0),8)
        return v/np.maximum(w,1e-3)
    dL=bandmean(E)-bandmean(I)
    fringe=E&(dL<-14)
    D=comps(fringe,60)
    issues=len(A)+len(B)+len(D)+sum(r>1.25 for r in rough)
    res={'file':path,'pass':issues==0,'bites':A,'spikes':B,'dark_edge':D,'wavy':wav,'tape_step':steps,'roughness':rough}
    # overlay
    o=F.copy()
    e=(cv2.dilate(M.astype(np.uint8),np.ones((3,3)))>0)&~M; o[e]=(0,200,0)
    for (x,y,ar) in A: cv2.circle(o,(x,y),18,(255,0,255),3)
    for (x,y,ar) in B: cv2.circle(o,(x,y),18,(0,200,255),3)
    for (x,y,n_,m_) in wav: cv2.circle(o,(x,y),20,(255,140,0),3)
    for (x,y,g_) in steps: cv2.circle(o,(x,y),26,(255,255,0),4)
    for (x,y,ar) in D: cv2.circle(o,(x,y),22,(255,0,0),3)
    os.makedirs(OUT,exist_ok=True)
    Image.fromarray(o).save(os.path.join(OUT,os.path.basename(os.path.dirname(path))+'__'+os.path.basename(path)),quality=85)
    return res
if __name__=='__main__':
    allok=True
    for p in sys.argv[1:]:
        r=check(p); allok&=r['pass']
        print(('PASS ' if r['pass'] else 'FAIL ')+p, '' if r['pass'] else json.dumps({k:r[k] for k in ('bites','spikes','dark_edge')}))
    sys.exit(0 if allok else 1)

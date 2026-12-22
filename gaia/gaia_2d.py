"""Two-source fit to Gaia AF2..9 pixels. AL and AC free, no catalogue seed.
Fit to astrometric image windows, not calibrated Gaia photometry. Each CCD
gets a shared separable Moffat profile with core tilt and skew. Fitting
both AL signs is essential to avoid imposing a direction. No timing inputs
until after extraction. Usage: python3 gaia_2d.py > ../data/gaia_visits.txt (about 2 minutes).
"""
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
from gaia_scan import extract, direction, fit, angle, rms
from gaia_pixels import images
import sys

x,y=np.indices((18,12))
def two(z):
    z=z/z.sum()
    err=(z+.0004)**.5
    i,j=np.unravel_index(z.argmax(),z.shape)
    def residual(p):
        a,b,s,w,h,k,u,v,r,bg=p[:10]
        def point(X,Y):
            X=X+r*Y
            return (1+(X/s/(1+u*np.tanh(X)))**2)**(-h)*(1+(Y/w/(1+v*np.tanh(Y)))**2)**(-k)
        f=point(x-a,y-b)+bg
        if len(p)>10:
            dx,dy,ratio=p[10:]
            f+=ratio*point(x-a-dx,y-b-dy)
        return ((z-f/f.sum())/err).ravel()
    def trial(sign):
        p=[i,j,1.4,1.8,2,2,0,0,0,.0002]
        lo=[i-1.2,j-1.5,.65,.7,1.1,1.1,-.25,-.25,-.3,0]
        hi=[i+1.2,j+1.5,3,4,6,6,.25,.25,.3,.005]
        if sign:
            p.extend([2.8*sign,0,.18])
            lo.extend([1.3 if sign>0 else -4.8,-2.5,.002])
            hi.extend([4.8 if sign>0 else -1.3,2.5,.75])
        return least_squares(residual,p,bounds=(lo,hi),ftol=1e-6,max_nfev=40)
    null=trial(0)
    best=min(trial(1),trial(-1),key=lambda o:o.cost)
    return *best.x[-3:],best.cost/null.cost

def job(a):
    tid,t,theta,gate,scale,ccd,z=a
    dx,dy,ratio,cost=two(z)
    return tid,ccd,gate,dx*scale,dy*176.8,ratio,cost

def run(D,mode):
    chosen = set(D.id[D.m & ~D.b]) if mode=='flags' else set(D.id)
    jobs=[d for d in images(D) if d[0] in chosen]
    with Pool(5) as p:
        R=p.map(job,jobs,chunksize=3)
    print(mode,'windows',len(R))
    out=[]
    print('transit_id epoch phase theta AL AC ratio MAD cost_ratio nCCD nAgree')
    for tid in sorted(chosen):
        a=np.array([r[1:] for r in R if r[0]==tid])
        if not len(a): continue
        d=D[D.id==tid][0]
        ccd,gate,al,ac,ratio,cost=np.median(a,axis=0)
        ph=((d.t-1802.5-(d.t+2455197.5-2443144.5)*1.550519768e-8-3676.93790)/1.234931+.5)%1-.5
        scatter=np.median(abs(a[:,4]-ratio))
        print('%17d %9.4f %6.3f %7.2f %6.1f %6.1f %.4f %.3f %.3f %d %d'%(
            tid,d.t,ph,d.pa,al,ac,ratio,scatter,cost,len(a),sum(a[:,2]*al>0)))
        out.append([d.t,ph,d.pa,al,ac,ratio,scatter,cost,d.m and not d.b])
    return np.array(out)

def summary(a):
    theta=np.deg2rad(a[:,2])
    M=np.column_stack([np.sin(theta),np.cos(theta)])
    N=np.column_stack([-np.cos(theta),np.sin(theta)])
    for label,k in [('multipeak and unblended',a[:,8]>0),('two profiles reduce cost at least 75%',a[:,7]<.25)]:
        if not k.any():continue
        dx=fit(M[k],a[k,3])
        dy=fit(N[k],a[k,4])
        print(label,k.sum())
        print('AL-only separation, PA %.2f %.2f, rms %.2f mas'%(*angle(dx),rms(a[k,3]-M[k]@dx)))
        print('AC-only separation, PA %.2f %.2f, rms %.2f mas'%(*angle(dy),rms(a[k,4]-N[k]@dy)))
        for name,u in [('outside',(abs(a[:,1])>.11)&(abs(a[:,1])<.39)),('main core',abs(a[:,1])<.04)]:
            ratio=a[k&u,5]
            if len(ratio):
                print(name,len(ratio),'fraction min/p16/p50/p84/max',np.round(np.percentile(ratio/(1+ratio),[0,16,50,84,100]),4))

if __name__=='__main__':
    summary(run(extract(),sys.argv[1] if len(sys.argv)>1 else 'all'))

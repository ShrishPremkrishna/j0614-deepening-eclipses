"""Fit raw Gaia AF2..9 windows along scan. No SEA positions used for fitting.
AF1 has different AC binning and is not used. SEA is Gaia's source-environment analysis.
"""
from astropy.io import fits
import numpy as np
from scipy.optimize import least_squares
from gaia_scan import extract, angle, fit, raw
from multiprocessing import Pool
import sys

x = np.arange(18)
def solve(y,kind):
    # Sum across scan. One PSF shared between stars in a single CCD.
    y = y/y.sum()
    peak = y.argmax()
    a,b = max(0,peak-1), min(18,peak+2)
    x0 = x[a:b]@y[a:b]/y[a:b].sum()
    w = np.maximum(y,.004)**.5
    def resid(p):
        i,j,ratio,s,beta,floor = p
        def profile(d):
            if kind == "moffat":
                return (1+d*d/s**2)**(-beta)
            return np.exp(-.5*(d/s)**2) + beta/(1+(d/1.6)**2)
        f = profile(x-i) + ratio*profile(x-i-j)
        return (y-(f+floor)/(f+floor).sum())/w
    def one(sign):
        lo = [x0-.8,1.5 if sign>0 else -4.5,.005,.4,1.1 if kind=='moffat' else .001,0]
        hi = [x0+.8,4.5 if sign>0 else -1.5,.80,3. if kind=='moffat' else 1.2,6. if kind=='moffat' else .8,.03]
        p = [x0,sign*2.8,.18,1.4 if kind=='moffat' else .75,2. if kind=='moffat' else .15,.002]
        return least_squares(resid,p,bounds=(lo,hi),max_nfev=35)
    r = min((one(-1),one(1)),key=lambda o:o.cost)
    return r.x[1],r.x[2],r.cost

def job(a):
    tid,t,theta,gate,size,ccd,z,kind=a
    d,ratio,cost = solve(z.sum(axis=1),kind)
    return tid,t,theta,ccd,d*size,ratio,cost

def images(D):
    times = dict(zip(D.id,D.t))
    with fits.open(raw/'EPOCH_IMAGE') as h:
        for r in h[1].data:
            tid = int(r['transit_id'])
            if tid not in times: continue
            assert r['n_samp_ac'][1]==6 and r['n_samp_al'][1]==18
            for ccd,z in enumerate(r['af19_samples'][108:].reshape(8,18,12),2):
                theta = r['scan_pos_angle'][ccd]
                if not np.isfinite(z).all() or not np.isfinite(theta) or z.sum()<=0: continue
                assert r['n_samp_ac'][ccd]==12 and r['n_samp_al'][ccd]==18
                yield tid,times[tid],theta,r['gates'][ccd],r['sample_size_al'][ccd],ccd,z.astype(float)

def calculate(kind):
    D=extract()
    # In a subset, the 2 peaks can be separated from AL samples alone.
    # Select on IPD flags, not position, contrast, phase or fitted direction.
    chosen = set(D.id[D.m & ~D.b])
    jobs=[(*d,kind) for d in images(D) if d[0] in chosen]
    with Pool(5) as p:
        R=p.map(job,jobs,chunksize=4)
    print('windows',len(R))
    out=[]
    for tid in sorted(chosen):
        a = np.array([r[1:] for r in R if r[0]==tid])
        if not len(a): continue
        t,theta,ccd,sep,ratio,cost = np.median(a,axis=0)
        ph = ((t-1802.5-(t+2455197.5-2443144.5)*1.550519768e-8-3676.93790)/1.234931+.5)%1-.5
        scatter=np.median(abs(a[:,4]-ratio))
        print('%17d %9.4f %6.3f %7.2f %5.1f %.4f %.3f %d %d'%(
            tid,t,ph,theta,sep,ratio,scatter,len(a),sum(a[:,3]*sep>0)))
        out.append([t,ph,theta,sep,ratio,scatter])
    return np.array(out)

if __name__=="__main__":
    for kind in sys.argv[1:] or ['moffat','gauss']:
        print(kind, 'transit time phase PA ALsep ratio MAD nCCD sameSign',flush=True)
        a=calculate(kind)
        M=np.column_stack([np.sin(np.deg2rad(a[:,2])),np.cos(np.deg2rad(a[:,2]))])
        x0=fit(M,a[:,3])
        print('separation, PA %.2f %.2f, rms %.2f mas'%(*angle(x0),np.sqrt(np.mean((a[:,3]-M@x0)**2))))
        k=(abs(a[:,1])>.11)&(abs(a[:,1])<.39)
        print('outside eclipse fraction percentiles',np.round(np.percentile(a[k,4]/(1+a[k,4]),[16,50,84]),4))

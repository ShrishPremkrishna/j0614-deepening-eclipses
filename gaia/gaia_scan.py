"""Direction test that does not use the positions in Gaia's own source-environment table. Reads the Gaia DR4 epoch files in this folder."""
import csv
import numpy as np
from pathlib import Path
from collections import Counter

raw = Path(__file__).resolve().parent
def rows(name):
    with (raw/name).open() as f:
        return list(csv.DictReader(f))

def extract():
    records = rows('EPOCH_ASTROMETRY')
    flags = Counter()
    out = []
    for r in sorted(records, key=lambda r:int(r['transit_id'])):
        if not r['obs_time_bary_corr']:
            assert 'NaN' in r['centroid_pos_al']
            flags['missing'] += 1
            continue
        def med(k):
            # Use the astrometric field, exclude Sky Mapper. One point per transit.
            a = np.fromstring(r[k][1:-1], sep=',')[1:]
            return np.nanmedian(a)
        t = (med('obs_time_tcb') + float(r['obs_time_bary_corr']))/8.64e13
        if out and abs(t-out[-1][0]) < .0001:
            flags['repeat within 8.64 s'] += 1
            continue
        al, theta = med('centroid_pos_al'), med('scan_pos_angle')
        use = 'true' in r['used_by_agis_al']
        typ = (r['multipeak']=='true', r['blended']=='true', use)
        flags[typ] += 1
        out.append((t,int(r['transit_id']),al,theta,*typ,float(r['parallax_factor_al'])))
    print('rows',len(records),'kept',len(out),'(multipeak, blended, used)',flags)
    return np.rec.fromrecords(out,names='t,id,y,pa,m,b,u,pf')

def fit(A,y):
    return np.linalg.lstsq(A,y,rcond=None)[0]
def direction(D):
    return np.column_stack([np.sin(np.deg2rad(D.pa)),np.cos(np.deg2rad(D.pa))])
def angle(x):
    return np.linalg.norm(x), np.degrees(np.arctan2(*x))%360
def rms(x):
    return np.sqrt(np.mean(x*x))

def run(D):
    ref = np.array([-233.6,25.4])
    sel = D.m & ~D.b
    F = D[sel]
    A = direction(F)
    X = fit(A,F.y)
    print('AL selection based only on flags. Delta E,N',X.round(2),'separation, PA %.2f %.2f'%angle(X))
    print('AL RMS (mas) from zero, from SEA, from refit',np.round([rms(F.y),rms(F.y-A@ref),rms(F.y-A@X)],2))
    print('absolute AL range of selected vs all others')
    for s in (sel,~sel): print(np.round(np.percentile(abs(D.y[s]), [0,50,100]),2))
    # Remove complete groups, including both fields of view on the same visit.
    groups=np.cumsum(np.r_[1,np.diff(F.t)>2])
    tests=[]
    for g in np.unique(groups):
        k = groups==g
        x = fit(A[~k],F.y[~k])
        tests.append((*angle(x),rms(F.y[k]-A[k]@x)))
    print('leave out one of %d visit groups, min/max sep PA and held-out rms'%len(tests),
          np.round([np.min(tests,axis=0),np.max(tests,axis=0)],2))
    for k in (F.t<2500,F.t>=2500,F.y>0,F.y<0):
        x=fit(A[k],F.y[k])
        print('time or sign split',sum(k),'separation, PA %.2f %.2f'%angle(x))
    for p in rows('EPOCH_PHOTOMETRY'):
        i,=np.where(D.id==int(p['transit_id']))[0]
        print('photometric match',p['transit_id'],'time difference seconds %.1f G %s AL %.1f expected %.1f selected %s'%(
            (float(p['g_obs_time'])-D.t[i])*86400,p['g_mag'],D.y[i],direction(D)[i]@ref,sel[i]))
    print('used by AGIS',sum(D.u),'median |AL| mas',np.median(abs(D.y[D.u])).round(2))
if __name__=='__main__':
    run(extract())

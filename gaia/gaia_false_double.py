"""Try the original two-PSF fit on brightness-matched Gaia control stars.
Use visits whose scan runs more than 35 degrees from north-south. Run gaia_controls.py first. Usage: python3 gaia_false_double.py > ../data/gaia_control_stars.txt
Keep all the complete AF2-9
windows even when the second profile is a poor fit. One vote per transit.
"""
from gaia_2d import two
from gaia_controls import folder
from astropy.io import fits
from multiprocessing import Pool
from collections import defaultdict
from pathlib import Path
import numpy as np

def task(args):
    tid,al,ac,z=args
    dx,dy,ratio,cost=two(z)
    return tid,al*dx,ac*dy,ratio/(1+ratio),cost

def jobs(path,axes):
    with fits.open(path) as h:
        for r in h[1].data:
            tid=int(r['transit_id'])
            if tid not in axes: continue
            for j,z in enumerate(r['af19_samples'][108:].reshape(8,18,12),2):
                if not np.isfinite(z).all() or not np.isfinite(r['scan_pos_angle'][j]) or z.sum()<=0:continue
                yield tid,r['sample_size_al'][j],176.8,z.astype(float)

def score(sid,data):
    pa,al,ac,f,c=np.array(data).T
    p=np.radians(pa)
    line=np.column_stack([np.sin(p),np.cos(p)])@[-233.6,25.4]
    cross=np.column_stack([-np.cos(p),np.sin(p)])@[-233.6,25.4]
    ok=(abs(al-line)<25)&(abs(ac-cross)<50)
    print(sid,len(c),'%d %d %d %.3f %.3f %.3f %.3f %.3f'%(
        sum(line*al>0),sum(ok),sum(c<.25),np.median(c),min(c),np.median(f),min(f),max(f)),flush=True)

if __name__=='__main__':
    print('id n same_side close_both cost_below_quarter cost_median cost_min f_median f_min f_max')
    rows=[l.split() for l in (Path(__file__).resolve().parent.parent/'data'/'gaia_visits.txt').read_text().splitlines() if l.split()[0].isdigit()]
    score('target',[[float(r[3]),float(r[4]),float(r[5]),float(r[6])/(1+float(r[6])),float(r[8])] for r in rows if abs(np.sin(np.radians(float(r[3]))))>np.sin(np.radians(35))])
    with Pool(7) as pool:
        for path in sorted(folder.glob('*.fits')):
            with fits.open(path) as h: axes={int(r['transit_id']):float(np.nanmedian(r['scan_pos_angle'][1:])) for r in h[1].data}
            axes={t:p for t,p in axes.items() if abs(np.sin(np.radians(p)))>np.sin(np.radians(35))}
            results=defaultdict(list)
            for tid,*x in pool.imap(task,jobs(path,axes),chunksize=5):
                results[tid].append(x)
            score(path.stem,[[axes[t],*np.median(a,axis=0)] for t,a in results.items()])

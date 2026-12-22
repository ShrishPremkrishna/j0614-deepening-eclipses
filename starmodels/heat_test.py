"""Vary ellc heating, gravity and grid, fit to the same frozen folds. Run with ellc 1.9.1.
Both use heat_1=.25 by default. Compare within a code and rule only.
Example: OPENBLAS_NUM_THREADS=1 HEAT=resolved PY -I heat_test.py atm
"""
import os
import sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ellcfit as fit

h1 = float(os.getenv("PRIMARY", ".25"))
exact = os.getenv("EXACT") == "1"
method = os.getenv("HEAT","simple")
assert method in ("simple","resolved")
def curve(b, inc):
    r1, r2, q, J, h, u, v, g1, g2 = b
    def heat(coeff):
        return coeff if method == "simple" else [coeff, 1., .4]
    f = fit.ellc.lc(fit.XG, radius_1=r1, radius_2=r2, sbratio=J, incl=inc, q=q,
        gdc_1=g1, gdc_2=g2, shape_1="roche", shape_2="roche", grid_1=fit.GRID,
        grid_2=fit.GRID, ld_1="quad", ld_2="quad", ldc_1=[u, .2], ldc_2=[v, .2],
        verbose=0, exact_grav=exact, heat_1=heat(h1), heat_2=heat(h))
    return f/f.max() if np.all((f > 0) & (f < 3)) else None

def high_res(row):
    """Evaluate the identical fitted parameters at 32 points with the same
    weights. Refit only the sector normalizations."""
    grid = fit.GRID
    L = row[0]
    p = row[3:]
    vals = []
    for g in [grid,'very_fine']:
        fit.GRID = g
        out = []
        for i, (s, x, y, e, M) in enumerate(fit.DATA):
            light = L+p[13+i]
            m = (M@curve(p[:9], p[9+i]))*(1-light)+light
            m += p[17]*np.cos(2*np.pi*x)+p[18]*np.cos(4*np.pi*x)
            w = 1/e**2
            out.extend((y-m*((w*m)@y)/((w*m)@m))/e)
        vals.append(np.array(out))
    fit.GRID = grid
    return row[1]+vals[1]@vals[1]-vals[0]@vals[0]

def report(row):
    L, cost, rms = row[:3]
    p = row[3:]
    inside, outside = [], []
    for i, (s, x, y, e, M) in enumerate(fit.DATA):
        light = L+p[13+i]
        m = (M@curve(p[:9], p[9+i]))*(1-light)+light
        smooth = p[17]*np.cos(2*np.pi*x)+p[18]*np.cos(4*np.pi*x)
        w = 1/e**2
        def residual(model):
            return 1000*(y-model*((w*model)@y)/((w*model)@model))
        outer = (abs(x) > .115) & (abs(x) < .385)
        outside.extend(residual(m)[outer])
        inside.extend(residual(m+smooth)[~outer])
    print(f'{L:.2f} {cost:6.1f} {rms:.3f} {np.std(inside):.3f} {np.std(outside):.3f}',
          ' '.join(f'{a:.3f}' for a in np.r_[p[:9], p[11], p[17:]*1000]), f"{high_res(row):.2f}", flush=True)

if __name__ == '__main__':
    fit.WHAT = os.getenv("STAR","real")
    fit.DROP = []
    fit.RULE = sys.argv[1]
    fit.curve = curve
    fit.DATA = fit.setup()
    fit.DATA = [(s,x,y,np.hypot(e,.0004),M) for s,x,y,e,M in fit.DATA]
    ls = list(map(float,os.getenv("LS","0 .10 .15 .20 .25 .30 .35").split()))
    starts = list(map(int, os.getenv("ST","0 3").split()))
    print(fit.WHAT, fit.RULE, fit.GRID, method, "exact", exact, "primary", h1, "starts", starts, flush=True)
    print("L cost rms inner outer_unsmoothed r1 r2 q J heat2 u1 u2 g1 g2 i87 cos cos2 cost32", flush=True)
    with Pool(int(os.getenv("NP","4"))) as pool:
        rows = pool.map(fit.fit, [(L, k) for L in ls for k in starts], chunksize=1)
    for L in ls:
        report(min((r for r in rows if r[0] == L), key=lambda r:r[1]))

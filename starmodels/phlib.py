"""Library of PHOEBE curves for an emulator. Columns: q, r1, fill (r2 / Roche-lobe radius), T2/T1, incl, albedo of star 2, T1. Usage: phlib.py out.npz N seed"""
import sys, os, time, numpy as np
from multiprocessing import Pool
PH = np.r_[np.linspace(0, .11, 13), np.linspace(.135, .365, 7), np.linspace(.39, .5, 13)]
LO = np.array([.35, .275, .60, .61, 75.5, .3, 7000.]); HI = np.array([1.7, .335, .93, .70, 80.5, 1., 8300.])   # second pass; the first (phlib_a.npz: q .2-1.1, fill .80-.985) ran into its edges
def rl(q): return .49*q**(2/3)/(.6*q**(2/3)+np.log(1+q**(1/3)))
def init():
    global B
    import phoebe; phoebe.progressbars_off(); from phmodel import bundle; B = bundle(PH)
def one(a):
    from phmodel import lc
    q, r1, fill, tr, inc, alb, T1 = a; r2 = fill*rl(q)
    if not .26 < r2 < .34: return np.full(len(PH), np.nan)
    try:
        B.set_value("teff", component="primary", context="component", value=T1); B.set_value("irrad_frac_refl_bol", component="secondary", value=alb); B.set_value("irrad_frac_refl_bol", component="primary", value=1.)
        return lc(B, r1, r2, tr, q, inc)
    except Exception as e: return np.full(len(PH), np.nan)
if __name__ == "__main__":
    from scipy.stats import qmc
    N = int(sys.argv[2]); U = qmc.scale(qmc.Sobol(7, seed=int(sys.argv[3])).random(4*N), LO, HI); r2 = U[:, 2]*rl(U[:, 0]); U = U[(r2 > .27) & (r2 < .335)][:N]; Y = np.full((len(U), len(PH)), np.nan); t0 = time.time()
    with Pool(int(os.environ.get("NP", 7)), init) as p:
        for i, y in enumerate(p.imap(one, U, chunksize=4)):
            Y[i] = y
            if i % 100 == 99: np.savez(sys.argv[1], X=U[:i+1], Y=Y[:i+1], PH=PH, LO=LO, HI=HI); print(i+1, "%.0f s, failed %d" % (time.time()-t0, np.isnan(Y[:i+1, 0]).sum()), flush=True)
    np.savez(sys.argv[1], X=U, Y=Y, PH=PH, LO=LO, HI=HI); print("DONE", flush=True)

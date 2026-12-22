"""Library for a cool star that nearly or exactly fills its Roche lobe (Algol-type pair). fill = r2 / largest detached r2 (PHOEBE's own limit). Columns: q, r1, fill, T2/T1, incl, albedo 2, T1, gravity darkening 2. Usage: algol.py out.npz N seed"""
import sys, os, time, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from multiprocessing import Pool; from phlib import PH
LO = np.array([.28, .25, .90, .56, 77., .3, 7600., .08]); HI = np.array([.75, .345, .9995, .70, 90., 1., 10400., .40])
if os.environ.get("LOWQ"): LO[:2] = .13, .28; HI[:2] = .30, .39   # second run: lighter donors
def init():
    global B, rmax
    import phoebe; phoebe.progressbars_off(); from phmodel import bundle; B = bundle(PH, 1500); from phoebe.distortions.roche import roche_misaligned_critical_requiv
def crit(q):
    from phmodel import A0
    B.set_value("q", component="binary", value=q); return B.get_value("requiv_max", component="secondary", context="component")/A0
def one(a):
    from phmodel import lc
    q, r1, fill, tr, inc, alb, T1, g2 = a
    try:
        B.set_value("requiv", component="secondary", context="component", value=1.); r2 = fill*crit(q); B.set_value("teff", component="primary", context="component", value=T1); B.set_value("gravb_bol", component="secondary", value=g2); B.set_value("irrad_frac_refl_bol", component="secondary", value=alb); B.set_value("irrad_frac_refl_bol", component="primary", value=1.); return np.r_[r2, lc(B, r1, r2, tr, q, inc)]
    except Exception as e: return np.full(len(PH)+1, np.nan)
def draw(N, seed):
    from scipy.stats import qmc; from phlib import rl
    X = LO+(HI-LO)*qmc.Sobol(8, seed=seed).random(2**14); s = X[:, 1]+X[:, 2]*rl(X[:, 0]); return X[(s > .555) & (s < .64)][:N]
if __name__ == "__main__":
    X = draw(int(sys.argv[2]), int(sys.argv[3])); Y = np.full((len(X), len(PH)+1), np.nan); t0 = time.time()
    with Pool(int(os.environ.get("NP", 7)), init) as p:
        for i, y in enumerate(p.imap(one, X, chunksize=1)):
            Y[i] = y
            if i % 50 == 49: np.savez(sys.argv[1], X=X[:i+1], Y=Y[:i+1, 1:], r2=Y[:i+1, 0]); print(i+1, "%.0f s, failed %d" % (time.time()-t0, np.isnan(Y[:i+1, 0]).sum()), flush=True)
    np.savez(sys.argv[1], X=X, Y=Y[:, 1:], r2=Y[:, 0]); print("DONE", flush=True)

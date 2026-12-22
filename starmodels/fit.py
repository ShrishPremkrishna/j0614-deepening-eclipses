"""Fit all four TESS epochs with one pair of stars, tilt free to 90 deg. Profile over third light l3 and mass ratio q.
Usage: fit.py out.npy smooth_mmag T1mean T1sig [starts]. smooth_mmag: allowed error of the star model outside eclipse (shared cos and cos2 terms, gaussian width); 0 = star model exact.
LD=0.1 in the environment also lets both stars' limb darkening be wrong by that much (gaussian width). ERR=0.7 (mmag) replaces the error floor.
Columns of out: l3 q chi2 r1 r2 T2/T1 alb T1 i6 i33 i87 i111 d6 d33 d87 d111 s1 s2 u1 u2 (the last six: extra light per sector, smooth terms, limb-darkening errors)"""
import sys, os, numpy as np; from multiprocessing import Pool; from scipy.optimize import least_squares
from emu import *; SEC = (6, 33, 87, 111); CAD = {6: 1800., 33: 600., 87: 200., 111: 200.}; YR = np.array([2018.99, 2021.0, 2025.01, 2026.92])
LO = np.array([.235, .235, .55, .2, 6500.]+[74.5]*4+[-.04]*4+[-.02]*2+[-.5]*2); HI = np.array([.36, .35, .76, 1., 10800.]+[90.]*4+[.04]*4+[.02]*2+[.5]*2); SC = np.r_[.01, .01, .01, .1, 300., [.5]*4, [.008]*4, .003, .003, .1, .1]
def smear(x, cad, PH):
    "Exposure and phase-bin smearing with a cubic spline. LINES=1 joins the stored phases with straight lines instead, which is 4-5 mmag too bright at mid-eclipse."
    if not os.environ.get("LINES"): from joint_tools import smear_spline; return smear_spline(x, cad, PH)
    w = cad/86400/1.234931; M = np.zeros((len(x), len(PH)))
    for d in np.linspace(-.5, .5, 9)*w: p = np.abs((x+d+.5) % 1-.5); j = np.clip(np.searchsorted(PH, p)-1, 0, len(PH)-2); a = (p-PH[j])/(PH[j+1]-PH[j]); M[np.arange(len(x)), j] += (1-a)/9; M[np.arange(len(x)), j+1] += a/9
    return M
def dgeo(x, star):
    "change of the hidden light per unit limb-darkening coefficient; star 0 = hidden at phase 0, star 1 = hidden at phase 0.5"
    import emu; hold = emu.hidden.__defaults__; o = []
    for u in (.35, .55): emu.hidden.__defaults__ = (u,); o.append(geo(x))
    emu.hidden.__defaults__ = hold; near = PH < .25; return (o[1]-o[0])/.2*(near if star == 0 else ~near)
class Fit:
    def __init__(s, E, PH, D, smooth=0., T1=(7400., 250.), emerr=4e-4, ld=None):
        s.ld = float(os.environ.get('LD', 0)) if ld is None else ld
        s.E, s.sm, s.T1 = E, smooth*1e-3, T1; s.D = D; s.S = [smear(D[k][0], CAD[k], PH) for k in SEC]; s.er = [np.hypot(D[k][2], emerr) for k in SEC]; s.c = [np.c_[np.cos(2*np.pi*D[k][0]), np.cos(4*np.pi*D[k][0])] for k in SEC]
    def batch(s, P, q, l3):
        n = len(P); X = np.empty((4*n, 7)); X[:, 0] = np.repeat(q, 4) if np.ndim(q) else q
        for c, j in ((1, 0), (2, 1), (3, 2), (5, 3), (6, 4)): X[:, c] = np.repeat(P[:, j], 4)
        X[:, 4] = P[:, 5:9].ravel(); F = s.E(X).reshape(n, 4, -1); out = [P[:, 9:13]/.008, (P[:, 4:5]-s.T1[0])/s.T1[1], P[:, 13:15]/max(s.sm, 1e-6)]
        if s.ld:
            out.append(P[:, 15:17]/s.ld); g = X.reshape(n, 4, 7)[:, :1].repeat(4, 1).reshape(-1, 7).copy(); g[:, 4] = X[:, 4]; b = lambda T: 1/np.expm1(1.4388e4/.79/T); w2 = P[:, 1]**2*b(P[:, 2]*P[:, 4]); s1 = P[:, 0]**2*b(P[:, 4]); s1 = np.repeat(s1/(s1+w2), 4)[:, None]; F = F+(-(dgeo(g, 0)*np.repeat(P[:, 15], 4)[:, None])*s1-(dgeo(g, 1)*np.repeat(P[:, 16], 4)[:, None])*(1-s1)).reshape(n, 4, -1)
        else: out.append(P[:, 15:17]/1e-6)
        for k in range(4): L = (l3+P[:, 9+k])[:, None]; m = (F[:, k]@s.S[k].T)*(1-L)+L+P[:, 13:15]@s.c[k].T; y, e = s.D[SEC[k]][1], s.er[k]; w = 1/e**2; m = m*((m*y)@w/((m*m)@w))[:, None]; out.append((y-m)/e)
        return np.hstack(out)
    def go(s, q, l3, x0, nfev=60):
        f = lambda p: s.batch(p[None], q, l3)[0]
        def jac(p): h = SC*1e-2; h = np.where(p+h > HI, -h, h); R = s.batch(np.vstack([p, p+np.diag(h)]), q, l3); return ((R[1:]-R[0])/h[:, None]).T
        o = least_squares(f, np.clip(x0, LO+1e-6, HI-1e-6), jac, bounds=(LO, HI), x_scale=SC, max_nfev=nfev); return 2*o.cost, o.x
def starts(rng, q, n):
    for k in range(n): i0 = rng.choice([78, 80., 82., 84., 86.]); yield np.r_[min(rng.uniform(.27, .32), .95*rl(1/q)), min(rng.uniform(.28, .31), .95*rl(q)), rng.uniform(.62, .67), .8, 8000, i0+np.array([0, .4, 1.6, 2.3]), np.zeros(8)]
def folded():
    Z = np.load(W+"/folded.npz"); fl = os.environ.get("ERR"); return {s: (Z[f"x{s}"], Z[f"y{s}"], np.sqrt(np.maximum(Z[f"e{s}"]**2-.0015**2, 0)+(float(fl)*1e-3)**2) if fl else Z[f"e{s}"]) for s in SEC}
def job(a): l3, q = a; rng = np.random.default_rng(int(1e4*l3+100*q)); c, p = min((F.go(q, l3, x0) for x0 in starts(rng, q, NS)), key=lambda t: t[0]); return np.r_[l3, q, c, p]
if __name__ == "__main__":
    X, Y, PH = load(); E = Emu(X, Y); F = Fit(E, PH, folded(), float(sys.argv[2]), (float(sys.argv[3]), float(sys.argv[4]))); NS = int(sys.argv[5]) if len(sys.argv) > 5 else 4; jobs = [(l, q) for l in map(float, os.environ.get("L3", "0 .05 .1 .15 .2 .25 .3 .35 .4 .45").split()) for q in map(float, os.environ.get("QS", ".5 .7 .9 1.1 1.4 1.8 2.3 2.9").split())]
    with Pool(int(os.environ.get("NP", 7))) as p: T = np.array(p.map(job, jobs, chunksize=1))
    np.save(sys.argv[1], T); print("smooth %s mmag, T1 %s ± %s" % tuple(sys.argv[2:5]), "| best chi2 %.0f for 400 points" % T[:, 2].min())
    for l in np.unique(T[:, 0]):
        t = T[T[:, 0] == l]; b = t[t[:, 2].argmin()]; ci = np.cos(np.radians(b[8:12])); s = np.polyfit(YR-2023, ci, 1, w=[1, 1, 1, .5]); print("l3 %.2f chi2 by q:" % l, " ".join("%5.0f" % c for c in t[:, 2]), "| best q %.1f r1 %.3f r2 %.3f T2/T1 %.3f alb %.2f T1 %.0f tilt %.2f %.2f %.2f %.2f | gain S6-S87 %.2f | straight-line cos i = 0 in %.0f" % (*b[1:2], *b[3:12], b[10]-b[8], 2023-s[1]/s[0]))

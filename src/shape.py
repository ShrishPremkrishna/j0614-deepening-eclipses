"""Is the deepening a change of tilt, or only a change of extra light? If only diluting light changed, every sector's curve would be the 2025 curve scaled: F = a + b (F87 - 1). Fit that, then look at what is left near the eclipse edges, and compare with sector-to-sector systematics.
Error per phase bin: scatter of the individual orbits' residuals, so slow noise is included. Writes results/shape.json."""
from common import *
ecl = np.genfromtxt(OUT+"/eclipse_times.csv", delimiter=",", names=True); names = ecl.dtype.names; z = np.load(OUT+"/template.npy"); x0 = z[-1]; R = {}; from timing import RIP
def folded(s, nb=50):
    """mean curve in |phase| bins, one value per orbit first, so that errors come from orbit-to-orbit scatter"""
    t, f = tess(s); k = (ecl[names[0]] == s); q = np.polyfit(ecl["btjd_reference"][k], ecl["oc_s"][k]-x0*P0*86400, 1, w=1/np.hypot(ecl["err_s"][k], 9)); u = (t-T0-(np.polyval(q, t)+x0*P0*86400)/86400)/P0; orb = np.floor(u+.25); ph = (u+.25) % 1-.25; tt = t-t.mean(); A = np.c_[design(ph, 0, 25 if s != 6 else 15), *[g(2*np.pi*n*RIP*tt) for n in (1, 2) for g in (np.cos, np.sin)]]; c, r, w = robust(A, f); f = f-A[:, -4:]@c[-4:]; a = np.abs((ph+.5) % 1-.5); b = np.minimum((a*2*nb).astype(int), nb-1); O = np.full((len(np.unique(orb)), nb), np.nan)
    for i, o in enumerate(np.unique(orb)):
        g = w & (orb == o)
        if g.sum() < 20: continue
        m = np.bincount(b[g], f[g], nb); n = np.bincount(b[g], minlength=nb); lev = np.median((f[g]/(A[g, :-4]@c[:-4]))); v = np.where(n > 0, m/np.maximum(n, 1), np.nan)/lev; O[i] = v
    n = np.isfinite(O).sum(0); return (np.arange(nb)+.5)/(2*nb), np.nanmean(O, 0), np.nanstd(O, 0, ddof=1)/np.sqrt(np.maximum(n, 1))
def smear(s): d = np.linspace(-.5, .5, 21)*(CAD[s]**2-CAD[87]**2)**.5/86400/P0 if CAD[s] > CAD[87] else np.zeros(1); return d
x, y87, e87 = folded(87); q = np.load(OUT+"/template.npy")[:-1]; full = lambda p: (design(np.atleast_1d(p+x0), 0)@q)[0]; sub = np.linspace(-.5, .5, 11)*.01
T = {s: np.array([np.mean([.5*(full(a+b+d)+full(-(a+b+d))) for b in sub for d in smear(s)]) for a in x]) for s in SEC}
for s in (6, 33, 111):
    _, y, e = folded(s); ok = np.isfinite(y) & (e > 0); e = np.hypot(e, 2e-4); T0_ = T[s]*(1+(y87/T[87]-1)); A = np.c_[np.ones(len(x)), T0_-1]; Aw = (A/e[:, None])[ok]; c = np.linalg.lstsq(Aw, (y/e)[ok], rcond=None)[0]; r = y-A@c; er = np.hypot(e, np.hypot(e87, 0)*c[1]); chi = np.sum((r/er)[ok]**2); wing = ok & (x > .06) & (x < .12); core = ok & (x < .05); quad = ok & (np.abs(x-.25) < .06)
    lab = {k: (float(np.sum((r/er**2)[m])/np.sum(1/er[m]**2)), float(np.sum(1/er[m]**2)**-.5)) for k, m in (("core", core), ("wing", wing), ("quad", quad))}; R[f"s{s}"] = dict(scale=c[1]/c[0], chi2=chi, dof=int(ok.sum()-2), rms=float(np.sqrt(np.mean(r[ok]**2))), parts=lab, x=x, r=r, e=er); print("S%d scaled 2025 curve: chi2 %.0f for %d, rms %.2f ppt, " % (s, chi, ok.sum()-2, 1e3*R[f"s{s}"]["rms"]), {k: "%.2f±%.2f ppt" % (1e3*a, 1e3*b) for k, (a, b) in lab.items()})
# what the tilt models predict for the same statistic
M = table("model_curves.csv"); P = {}
for n in np.unique(M["name"]):
    g = lambda s: np.interp(x, M["phase"][(M["name"] == n) & (M["sector"] == s)], M["flux"][(M["name"] == n) & (M["sector"] == s)]); y0 = g(87); y0 = y0/y0[np.abs(x-.25) < .02].mean()
    for s in (6, 33, 111):
        y = g(s); y = y/y[np.abs(x-.25) < .02].mean(); e = np.array(R[f"s{s}"]["e"]); A = np.c_[np.ones(len(x)), y0-1]; c = np.linalg.lstsq(A/e[:, None], y/e, rcond=None)[0]; r = y-A@c; cc = float(np.sum(((np.array(R[f"s{s}"]["r"])-r)/e)[np.isfinite(R[f"s{s}"]["r"])]**2)); R[f"s{s}"].setdefault("tilt_chi2", []).append(cc); P.setdefault(s, []).append([float(np.sum((r/e**2)[m])/np.sum(1/e[m]**2)) for m in ((x < .05), (x > .06) & (x < .12), np.abs(x-.25) < .06)])
for s, v in P.items(): v = np.array(v); R[f"s{s}"]["tilt_pred"] = dict(core=[v[:, 0].min(), v[:, 0].max()], wing=[v[:, 1].min(), v[:, 1].max()], quad=[v[:, 2].min(), v[:, 2].max()]); print("tilt chi2", np.round(R[f"s{s}"]["tilt_chi2"]), end=" "); print("S%d tilt models predict (ppt)" % s, {k: np.round(1e3*np.array(b), 2).tolist() for k, b in R[f"s{s}"]["tilt_pred"].items()})
put("shape", R)

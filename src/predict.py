"""Every eclipse from 2027-01-01 to 2030-12-31: time and depth, with honest errors. Times: equal mix of the three timing models. Zero point: the mid-point of the primary eclipse itself (its axis of symmetry).
Depth: today's measured depth times a growth factor; the range covers (i) the straight-line trend and (ii) every accepted star model with its own ceiling and the sampled tilt histories. Writes results/predict.json, ephemeris_2027_2030.csv."""
from common import *; from astropy.time import Time
import warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(3); ch = np.load(OUT+"/timing_chain.npz"); T = get("timing"); dep = get("depth"); phy = get("physics"); dr = np.load(OUT+"/physics_draws.npz"); D, S = table("depth_vs_tilt.csv"), table("geometry_fits.csv"); R = {}
E = np.arange(int(np.ceil((Time("2027-01-01").tdb.jd-2457000-T0)/P0)), int(np.floor((Time("2031-01-01").tdb.jd-2457000-T0)/P0))+1); tt = T0+P0*E; X, Xm = [], {}
def track(t, n=500):
    A = np.c_[np.ones(len(t)), (t-1500)/1000]; o = {}
    for m in ("circ", "ecc", "circ+dyn"):
        c = ch[m]; c = c[rng.integers(0, len(c), n)]; J = LINFIT; r = []
        for q in c: p = q if "dyn" in m else q[:5]; l = J(p); r.append(A@rng.multivariate_normal(l[:2], COV*T[m]["scale"])+delay(t, *p))
        o[m] = np.array(r)
    return o
z = np.load(OUT+"/timing_points.npz"); u = [i for i in range(5)]; B = np.c_[np.ones(len(z["t"])), (z["t"]-1500)/1000, *[(z["lab"] == i)*1. for i in u]]*np.sqrt(z["w"])[:, None]; Bp = np.vstack([B, np.c_[np.zeros((5, 2)), np.eye(5)/120]]); PI = np.linalg.pinv(Bp); COV = np.linalg.inv(Bp.T@Bp)[:2, :2]
def LINFIT(p): return PI@np.r_[(z["y"]-delay(z["t"], *p))*np.sqrt(z["w"]), np.zeros(5)]
o = track(tt); A = np.vstack(list(o.values()))
# 10 s floor below: the unexplained scatter of single eclipses
oc, sd = A.mean(0), np.hypot(A.std(0), 10.); bjd = tt+oc/86400+2457000
R["sec_offset"] = float(np.average([T[f"s{s}_sec"]["oc"]-T[f"s{s}_pri"]["oc"] for s in SEC], weights=[1/(T[f"s{s}_sec"]["oc_e"]**2+T[f"s{s}_pri"]["oc_e"]**2) for s in SEC]))
l = [T[m] for m in ("circ", "ecc", "circ+dyn")]; mean = [LINFIT(np.median(ch[m], 0) if "dyn" in m else np.median(ch[m], 0)[:5])[:2] for m in ("circ", "ecc", "circ+dyn")]; lin = np.mean(mean, 0); R["T0_mean"] = float(2457000+T0+(lin[0]+lin[1]*(T0-1500)/1000)/86400); R["P_mean"] = float(P0*(1+lin[1]/1000/86400)); R["zero_shift_s"] = float(np.load(OUT+"/template.npy")[-1]*P0*86400)
cov = COV*1.4; R["P_err"] = float(np.sqrt(cov[1, 1])/1000/86400*P0); 
# depth growth factor relative to 2026.93 (sector 111 orbit 1)
y = year(tt); t1 = dep["tess"][3]["year"]; s1 = dep["tess"][3]["scale"]; lnr = 1+phy["rel_slope"]*(y-dep["tess"][2]["year"]); F = []
i = np.arange(4000); keys = {r["name"]: (D["i"][D["name"] == r["name"]], D["depth1"][D["name"] == r["name"]]) for r in S}
yy = np.array([2019., 2021., 2025., 2026.93, 2027.5, 2028.5, 2029.5, 2030.5, 2031., 2035., 2040.])
best = {c: S["cost"][S["code"] == c].min() for c in ("PHOEBE", "ellc")}; K_ = np.array([r["cost"] < best[r["code"]]+(4 if r["code"] == "PHOEBE" else 10) for r in S]); names = S["name"][K_]
for k in i:                                                     # each draw: its own star model, tilt anchored to that model's own 2025 value
    n = names[dr["sol"][k]]; q = np.argsort(keys[n][0]); I, d = keys[n][0][q], keys[n][1][q]; i0 = S["i87"][S["name"] == n][0]; f = lambda t: np.interp(np.minimum(i0+dr["rate"][k]*(t-2025.), 180-(i0+dr["rate"][k]*(t-2025.))), I, d); F.append(f(yy)/f(np.array([2025.])))
F = np.array(F); sT = dep["tess_depth_s87"]; model = {f"{a:.2f}": np.percentile(F[:, n], [2.5, 16, 50, 84, 97.5])*sT for n, a in enumerate(yy)}; R["tess_model"] = model; R["tess_line"] = {f"{a:.2f}": sT*(1+phy["rel_slope"]*(a-2025.)) for a in yy}
g0 = [r for r in dep["SNg"]["rows"] if 2024.5 < r[0] < 2025.5][0][1]; V0 = np.mean([r[1] for r in dep["SNV"]["rows"]]); R["g_2025"] = g0
lo, md, hi = (np.interp(y, yy, np.percentile(F[:, :], q, axis=0)) for q in (2.5, 50, 97.5)); line = 1+phy["rel_slope"]*(y-2025.); le = np.hypot(.01, phy["rel_slope_e"]*(y-2025.)); low = np.minimum(lo, line-2*le); high = np.maximum(hi, line+2*le); mid = .5*(md+line)
utc = Time(bjd, format="jd", scale="tdb").utc
with open(OUT+"/ephemeris_2027_2030.csv", "w") as h:
    h.write("# J061413+0728.6 = TYC 143-139-1. Mid-eclipse times are barycentric (BJD, TDB). utc_barycentric is the same instant in UTC and is NOT corrected for the light travel time to the Earth (up to 8.3 min).\n# depth = fraction of the quadrature light lost at mid-eclipse; ranges are ~95% and include the disagreement between star models. Third-star delay included.\ncycle,kind,bjd_tdb,err_s,delay_s,utc_barycentric,depth_tess,depth_tess_lo,depth_tess_hi,depth_g,depth_g_lo,depth_g_hi\n")
    mean_clock = 2457000+T0+P0*E+(lin[0]+lin[1]*(tt-1500)/1000)/86400
    for k in range(len(E)): h.write("%d,primary,%.5f,%.0f,%+.0f,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n" % (E[k], bjd[k], sd[k], (bjd[k]-mean_clock[k])*86400, utc[k].isot[:16], *(sT*np.array([mid[k], low[k], high[k]])), *(g0*np.array([mid[k], low[k], high[k]]))))
    for k in range(len(E)-1):
        b = .5*(bjd[k]+bjd[k+1])+R["sec_offset"]/86400; s2 = dep["tess_depth2_s87"]; h.write("%d.5,secondary,%.5f,%.0f,%+.0f,%s,%.3f,%.3f,%.3f,,,\n" % (E[k], b, np.hypot(sd[k], 10), .5*((bjd[k]-mean_clock[k])+(bjd[k+1]-mean_clock[k+1]))*86400, Time(b, format="jd", scale="tdb").utc.isot[:16], s2*mid[k], s2*low[k], s2*high[k]))
# the table in the paper: one night-time-in-Orion-season eclipse a month (Sep-Apr) + extremes of the cycle
sel = []
for Y in range(2027, 2031):
    for M in (1, 2, 3, 4, 9, 10, 11, 12): t = Time(f"{Y}-{M:02d}-15").tdb.jd; sel.append(int(np.argmin(np.abs(bjd-t))))
R["table"] = [dict(E=int(E[k]), utc=utc[k].iso[:16], bjd=float(bjd[k]), err=float(sd[k]), delay=float((bjd[k]-mean_clock[k])*86400), d=[float(sT*x) for x in (mid[k], low[k], high[k])], g=[float(g0*x) for x in (mid[k], low[k], high[k])]) for k in sel]
def slip(a, b): ia, ib = np.argmin(np.abs(bjd-a)), np.argmin(np.abs(bjd-b)); v = A[:, ib]-A[:, ia]; return dict(E=[int(E[ia]), int(E[ib])], bjd=[float(bjd[ia]), float(bjd[ib])], utc=[utc[ia].iso[:16], utc[ib].iso[:16]], mean=v.mean(), sd=v.std(), q=np.percentile(v, [2.5, 97.5]), per_model={m: [float((x[:, ib]-x[:, ia]).mean()), float((x[:, ib]-x[:, ia]).std())] for m, x in o.items()}, linear_only=float((mean_clock[ib]-mean_clock[ia]-(E[ib]-E[ia])*P0)*86400))
R["slip"] = slip(2461412.96, 2461504.34); d = np.array([(A[k]-A[k].mean()) for k in range(len(A))]); late = np.array([tt[(y > 2027) & (y < 2027.6)][np.argmax((a-(LM := np.polyval(np.polyfit(tt, a, 1), tt)))[(y > 2027) & (y < 2027.6)])] for a in A]); R["latest_2027"] = [float(np.median(late)+2457000), float(late.std())]; R["latest_utc"] = Time(np.median(late)+2457000, format="jd").iso[:10]
vr = []; t2 = np.arange(4383., 4383+365, 1.)
for m in ("circ", "ecc", "circ+dyn"):
    for q in ch[m][rng.integers(0, 4000, 300)]: p = q[:5]; v = np.gradient(delay(t2, *p), 86400.)*299792.458; vr.append(v)
vr = np.array(vr); R["rv"] = dict(t=t2+2457000, lo=np.percentile(vr, 16, axis=0), md=np.median(vr, 0), hi=np.percentile(vr, 84, axis=0)); neg = np.array([t2[np.argmin(v)] for v in vr]); pos = np.array([t2[np.argmax(v)] for v in vr]); R["rv_semi"] = np.percentile(.5*(vr.max(1)-vr.min(1)), [2.5, 16, 50, 84, 97.5])
np.savez(OUT+"/predict_tracks.npz", yy=yy, F=F, sT=sT); put("predict", R); print({k: (np.round(v, 5) if not isinstance(v, (dict, list, str)) else v) for k, v in R.items() if k not in ("table", "rv")}); [print(r["E"], r["utc"], "%.5f ± %.0f s delay %+.0f" % (r["bjd"], r["err"], r["delay"]), np.round(r["d"], 3), np.round(r["g"], 3)) for r in R["table"]]

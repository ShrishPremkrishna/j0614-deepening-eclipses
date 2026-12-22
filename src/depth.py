"""How deep the eclipses were, survey by survey. For each data set: one light curve per band (Fourier), and per season/block a free level and a free eclipse scale. Depth = 1 - F(mid-primary)/F(quadrature).
TESS: template from sector 87 smeared to each cadence (timing.py). Plates: scale of the TESS 2025 curve, with and without free smooth terms, block bootstrap over nights. Writes results/depth.json."""
from common import *
R = {}; tj = get("timing"); z = np.load(OUT+"/template.npy"); tpl, x0 = z[:-1], z[-1]; J = np.load(OUT+"/timing_chain.npz"); p = np.array(tj["circ"]["best"]); P5 = [p[0], p[1], 0, 0, p[2]]; L = J["lin_circ"]
clock = lambda t: delay(t, *P5)+L[0]+L[1]*(np.asarray(t)-1500)/1000                    # s, everything on TESS time
off = dict(zip(("ASAS3", "KELT", "KELTw", "SNV", "SNg"), L[2:])); D0 = lambda c, k=K: 1-(design([0.], 0, k)@c)[0]/(design([.25], 0, k)@c)[0]
D87 = float(1-(design([x0], 0)@tpl)[0]/(design([.25+x0], 0)@tpl)[0]); D87s = float(1-(design([.5+x0], 0)@tpl)[0]/(design([.25+x0], 0)@tpl)[0]); R["tess_depth_s87"] = D87; R["tess_depth2_s87"] = D87s; R["tess"] = []
for s in SEC: q = tj[f"s{s}_pri"]; w = tj[f"s{s}_sec"]; R["tess"].append(dict(sector=s, year=float(year(q["t"])), scale=q["depth"], stat=q["depth_e"], sec=w["depth"], sec_stat=w["depth_e"], n=q["n"])); print(R["tess"][-1])
def seasons(n, k):
    d = table(n+".csv"); t, F, g = d["btjd"], d["flux_rel"], d["group"]; ph = (t-T0-(clock(t)+off[n])/86400)/P0; H = design(ph, 0, k); G = {s: g == s for s in np.unique(g)}; a, z, e = {s: 1. for s in G}, {s: 1. for s in G}, {}; w = np.ones(len(t), bool)
    for _ in range(8):
        A = np.array([a[s] for s in g]); Z = np.array([z[s] for s in g]); c = np.linalg.lstsq(H[w], ((F/A-1)/Z+1)[w], rcond=None)[0]; m = H@c; r = np.zeros(len(t)); sg = np.zeros(len(t))
        for s, q in G.items(): B = np.c_[np.ones(q.sum()), m[q]-1]; b = q & w; u = np.linalg.lstsq(np.c_[np.ones(b.sum()), m[b]-1], F[b], rcond=None)[0]; r[q] = F[q]-B@u; sg[q] = max(1.4826*np.median(np.abs(r[q])), .004); a[s], z[s] = u[0], u[1]/u[0]; C = np.linalg.inv(np.c_[np.ones(b.sum()), m[b]-1].T@np.c_[np.ones(b.sum()), m[b]-1])*np.var(r[b]); e[s] = C[1, 1]**.5/u[0]
        w = np.abs(r) < 4*sg
    return t, F, ph % 1, g, G, c, z, e, w
for n, k in (("ASAS3", 8), ("KELT", 14), ("KELTw", 14), ("SNV", 14), ("SNg", 14)):
    t, F, ph, g, G, c, z, e, w = seasons(n, k); d0 = D0(c, k); yr = {s: float(year(t[q].mean())) for s, q in G.items()}; ys = sorted({int(s[-4:]) for s in G}); O = []
    for y in ys:
        S = [s for s in G if s.endswith(str(y))]; W = np.array([1/(e[s]**2+.01**2) for s in S]); v = np.array([z[s] for s in S]); m = (W*v).sum()/W.sum(); er = W.sum()**-.5; er *= max(1, np.sqrt(np.sum(W*(v-m)**2)/max(len(S)-1, 1))); O.append((float(np.mean([yr[s] for s in S])), float(m*d0), float(er*d0), len(S), int(sum(G[s].sum() for s in S))))
    O = np.array(O); W = 1/O[:, 2]**2; A = np.c_[np.ones(len(O)), O[:, 0]-O[:, 0].mean()]; C = np.linalg.inv(A.T@(A*W[:, None])); b = C@(A.T@(W*O[:, 1])); ch = np.sum(W*(O[:, 1]-A@b)**2)/max(len(O)-2, 1); R[n] = dict(rows=O, depth_mid=b[0], year_mid=O[:, 0].mean(), slope=b[1], slope_e=np.sqrt(C[1, 1]*max(ch, 1)), chi2nu=ch, rel_slope=b[1]/b[0], rel_slope_e=np.sqrt(C[1, 1]*max(ch, 1))/b[0], out_level_rms=None)
    print(n, np.round(O, 3).tolist(), "slope per yr %.4f ± %.4f, relative %.4f ± %.4f" % (b[1], R[n]["slope_e"], R[n]["rel_slope"], R[n]["rel_slope_e"]))
    if n == "SNg": SNG = c
    if n == "SNg":                                                # camera by camera, so no camera change can make the trend
        cams = sorted({s[3:-4] for s in G}); X = []
        for cam in cams:
            S = [s for s in G if s[3:-4] == cam]
            if len(S) < 3: continue
            x, v, u = np.array([yr[s] for s in S]), np.array([z[s] for s in S]), np.hypot([e[s] for s in S], .01); q = np.polyfit(x-x.mean(), v, 1, w=1/u, cov="unscaled"); X.append((q[0][0], q[1][0, 0]**.5, len(S))); print("   camera", cam, "relative slope %.4f ± %.4f (%d seasons)" % X[-1])
        X = np.array(X); W = 1/X[:, 1]**2; m = (W*X[:, 0]).sum()/W.sum(); R["SNg"]["cam_slope"] = m; R["SNg"]["cam_slope_e"] = W.sum()**-.5*max(1, np.sqrt((W*(X[:, 0]-m)**2).sum()/(len(X)-1))); R["SNg"]["cams"] = X; print("   within cameras: %.4f ± %.4f per yr" % (m, R["SNg"]["cam_slope_e"]))
# TESS: 1% per sector from the choice of aperture; 4% for sector 111, whose light between eclipses is 4% low for a reason we do not know
SE = {6: .01, 33: .01, 87: .01, 111: .04}; sc = np.array([(q["year"], q["scale"], SE[q["sector"]]) for q in R["tess"]])
for q in R["tess"]: q["err"] = SE[q["sector"]]
W = 1/sc[:, 2]**2; A = np.c_[np.ones(4), sc[:, 0]-2025.]; C = np.linalg.inv(A.T@(A*W[:, None])); b = C@(A.T@(W*sc[:, 1])); R["tess_slope"], R["tess_slope_e"] = b[1]/b[0], C[1, 1]**.5/b[0]; print("TESS slope %.4f ± %.4f per yr" % (R["tess_slope"], R["tess_slope_e"]))
# the same rate from ASAS-SN g using only points the archive marks as clean (quality 0)
d = table("SNg.csv"); X = []
for cam in sorted({g[3:-4] for g in d["group"]}):
    v = []
    for y in range(2018, 2027):
        k = (d["group"] == f"SNg{cam}{y}") & (d["quality"] == 0)
        if k.sum() < 30: continue
        t = d["btjd"][k]; ph = (t-T0-(clock(t)+off["SNg"])/86400)/P0; T_ = design(ph, 0, 14)@SNG; b_, r_, w_ = robust(np.c_[np.ones(k.sum()), T_-1], d["flux_rel"][k]); v.append((float(year(t.mean())), b_[1]/b_[0], np.hypot(.01, np.std(r_[w_])/np.std(T_[w_])/w_.sum()**.5)))
    v = np.array(v)
    if len(v) > 2: q, c_ = np.polyfit(v[:, 0]-v[:, 0].mean(), v[:, 1], 1, w=1/v[:, 2], cov="unscaled"); X.append((q[0], c_[0, 0]**.5))
X = np.array(X); w_ = 1/X[:, 1]**2; m = (w_*X[:, 0]).sum()/w_.sum(); R["SNg"]["clean_slope"], R["SNg"]["clean_slope_e"] = m, w_.sum()**-.5*max(1, np.sqrt((w_*(X[:, 0]-m)**2).sum()/(len(X)-1))); print("ASAS-SN g, quality 0 only: %.4f ± %.4f per yr, %d cameras" % (m, R["SNg"]["clean_slope_e"], len(X)))
# ASAS-3 against ASAS-SN in the same band (V), possible because no star brighter than G 16.4 lies within 60 arcsec
def mean(n): r = np.array(R[n]["rows"], float); w = 1/(r[:, 2]**2+.01**2); return (w*r[:, 1]).sum()/w.sum(), np.hypot(w.sum()**-.5, 0), r[:, 0].min(), r[:, 0].max()
def read(n, k):                                                # how much of a known depth the smooth curve of k harmonics keeps, at this survey's own times
    d_ = table(n+".csv"); p_ = (d_["btjd"]-T0)/P0-x0; f_ = lambda q: design(np.asarray(q)+x0, 0)@tpl; c_ = np.linalg.lstsq(design(p_, 0, k), f_(p_), rcond=None)[0]; return float(D0(c_, k)/D87)
a3, sv = mean("ASAS3"), mean("SNV"); ka, kv = read("ASAS3", 8), read("SNV", 14); R["smoothing"] = dict(asas3=ka, snv=kv); a3, sv = (a3[0]/ka, a3[1]/ka)+a3[2:], (sv[0]/kv, sv[1]/kv)+sv[2:]; nb = table("gaia_neighbours.csv"); g_ = nb["g_mag"][nb["sep_arcsec"] > 1]; R["same_band"] = dict(asas3=a3[0], asas3_e=a3[1], snv=sv[0], snv_e=sv[1], diff=sv[0]-a3[0], sigma=(sv[0]-a3[0])/np.hypot(a3[1], sv[1]), nb_brightest=float(g_.min()), nb_light=float(np.sum(10**(-.4*(g_-10.643))))); print("V band:", R["same_band"])
P = table("plates.csv"); ph = P["phase"]+x0; T = (design(ph, 0)@tpl); T = T/(design([.25+x0], 0)@tpl)[0]-1; rng = np.random.default_rng(5); R["plates"] = []
def fit(k, smooth):
    A = np.c_[np.ones(k.sum()), T[k]]
    if smooth: a = 2*np.pi*P["phase"][k]; A = np.c_[A, np.cos(a), np.cos(2*a), np.sin(a), np.sin(2*a)]
    return A, P["flux_rel"][k]
for lo, hi in ((1885, 1912), (1912, 1925), (1925, 1935), (1935, 1942), (1942, 1955), (1960, 1980), (1980, 1984), (1984, 1992), (1885, 1955), (1960, 1992)):
    k = (P["year"] >= lo) & (P["year"] < hi); row = dict(lo=lo, hi=hi, n=int(k.sum()), year=float(P["year"][k].mean())) if k.sum() else None
    if not row: continue
    for nm, sm in (("scale", 0), ("local", 1)):
        A, y = fit(k, sm); night = np.floor(P["jd_minus_2400000"][k]).astype(int); un, iv = np.unique(night, return_inverse=True); idx = [np.flatnonzero(iv == i) for i in range(len(un))]; f = lambda A, y: (lambda b: b[1]/b[0])(np.linalg.lstsq(A, y, rcond=None)[0]); b = []
        if len(un) < 25: row[nm] = f(A, y); row[nm+"_e"] = None; continue
        for _ in range(600): i = np.concatenate([idx[j] for j in rng.integers(0, len(un), len(un))]); b.append(f(A[i], y[i]))
        row[nm] = f(A, y); row[nm+"_e"] = 1.4826*np.median(np.abs(np.array(b)-np.median(b)))
    R["plates"].append(row); print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()})
# how small a dip could the early plates hide? A dip of Gaussian shape (sigma 0.03 cycle) at the expected phase, with smooth terms free; errors and power from resampling whole nights
k = P["year"] < 1955; a = 2*np.pi*P["phase"][k]; y = P["flux_rel"][k]; g_ = np.exp(-.5*(P["phase"][k]/.03)**2); A = np.c_[np.ones(k.sum()), g_, np.cos(a), np.cos(2*a), np.sin(a), np.sin(2*a)]; un, iv = np.unique(np.floor(P["jd_minus_2400000"][k]), return_inverse=True); idx = [np.flatnonzero(iv == i) for i in range(len(un))]; est = lambda A, y: -(lambda b: b[1]/b[0])(np.linalg.lstsq(A, y, rcond=None)[0]); dip = est(A, y); c0 = np.linalg.lstsq(A, y, rcond=None)[0]; flat = y-c0[1]*g_; B = {x: [] for x in (0., .02, .05, .10)}
for _ in range(1500):
    i = np.concatenate([idx[j] for j in rng.integers(0, len(un), len(un))])
    for x in B: B[x].append(est(A[i], (flat*(1-x*g_))[i]))
thr = np.percentile(B[0.], 95); core, quad = np.abs(P["phase"][k]) < .03, np.abs(np.abs(P["phase"][k])-.25) < .08; raw = 1-y[core].mean()/y[quad].mean(); rawe = np.hypot(y[core].std(ddof=1)/core.sum()**.5, y[quad].std(ddof=1)/quad.sum()**.5); R["early_dip"] = dict(raw=raw, raw_e=rawe, n_core=int(core.sum()), local=dip, local_e=np.std(B[0.]), power={str(x): float(np.mean(np.array(B[x]) > thr)) for x in (.02, .05, .10)}); print("early plates:", R["early_dip"])
# is the early dip where today's eclipse is? the same fit with the dip's position free
def at(x, i): g2 = np.exp(-.5*((P["phase"][k][i]-x)/.03)**2); B_ = np.c_[np.ones(len(i)), g2, np.cos(a[i]), np.cos(2*a[i]), np.sin(a[i]), np.sin(2*a[i])]; c_, s_, *_ = np.linalg.lstsq(B_, y[i], rcond=None); return s_[0], -c_[1]/c_[0]
grid = np.arange(-.10, .101, .005); full_ = np.arange(k.sum()); best = min((at(x, full_)[0], x, at(x, full_)[1]) for x in grid); bs = []
for _ in range(300): i = np.concatenate([idx[j] for j in rng.integers(0, len(un), len(un))]); bs.append(min((at(x, i)[0], x) for x in grid)[1])
R["early_dip"].update(free_phase=best[1], free_phase_e=1.4826*np.median(np.abs(np.array(bs)-np.median(bs))), free_depth=best[2]); print("early dip with free phase: %.3f ± %.3f cycle, depth %.3f" % (best[1], R["early_dip"]["free_phase_e"], best[2]))
# infrared: does the main eclipse deepen at 3.4-4.6 micron? steady curve + linear change of level, smooth terms and both eclipses; errors from resampling whole visits
W = table("neowise.csv"); f = .5*(W["w1"]+W["w2"]); x = (W["year"]-2019)/10; ph = W["phase"]; a = 2*np.pi*ph; ge = lambda c: np.exp(-.5*((np.abs((ph-c+.5) % 1-.5))/.04)**2); A = np.c_[np.ones(len(f)), *[np.cos(n*a) for n in range(1, 7)], x, x*np.cos(a), x*np.cos(2*a), -x*ge(0), -x*ge(.5)]; v = W["visit"]; uv = np.unique(v); ok = np.ones(len(f), bool)
for _ in range(4): c = np.linalg.lstsq(A[ok], f[ok], rcond=None)[0]; r = f-A@c; ok = np.abs(r) < 4*1.4826*np.median(np.abs(r[ok]))
J = [np.linalg.lstsq(A[ok & (v != u)], f[ok & (v != u)], rcond=None)[0][-2] for u in uv]; R["infrared"] = dict(slope=c[-2], slope_e=float(np.sqrt((len(uv)-1)/len(uv)*np.sum((np.array(J)-np.mean(J))**2))), n=int(ok.sum()), visits=len(uv)); print("infrared deepening per decade:", R["infrared"])
put("depth", R)

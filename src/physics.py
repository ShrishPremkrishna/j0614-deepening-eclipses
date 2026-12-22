"""Honest ranges. (A) tilt, its rate and the extra light: every accepted solution of two star codes, corrected by the errors those codes make on stars whose answer is known. (B) the pair's mass from the density and temperature of star 1 (MIST tracks): an estimate, not a measurement.
(C) the light the third star and Gaia's western source must add. (D) precession: what is implied for the third star and what cannot be dated. Writes results/physics.json and physics_draws.npz."""
from common import *
rng = np.random.default_rng(7); N = 200000; q95 = lambda x: np.percentile(x, [2.5, 16, 50, 84, 97.5]); R = {}
T, D, KA, KR, dep, tim = table("geometry_fits.csv"), table("depth_vs_tilt.csv"), table("known_answers.csv"), table("known_answers_reverse.csv"), get("depth"), get("timing")
# (A) ---------------------------------------------------------------- four equal branches: which code fitted, and which code the real star resembles
best = {c: T["cost"][T["code"] == c].min() for c in ("PHOEBE", "ellc")}; keep = np.array([r["cost"] < best[r["code"]]+(4 if r["code"] == "PHOEBE" else 10) for r in T]); S = T[keep]; dlog = []
for r in S: k = D["name"] == r["name"]; o = np.argsort(D["i"][k]); i, d = D["i"][k][o], D["depth1"][k][o]; dlog.append((np.interp(r["i111"], i, d)-np.interp(r["i6"], i, d))/np.interp(r["i87"], i, d)/(r["i111"]-r["i6"]))
dlog = np.array(dlog); gain = S["i87"]-S["i6"]; tie = KA["dcost"] < 4
errF = np.c_[(KA["fit_L"]-KA["true_L"]), KA["fit_i87"]-KA["true_i87"], (KA["fit_i87"]-KA["fit_i6"])/(KA["true_i87"]-KA["true_i6"])][tie]; cw = np.array([1/np.sum(KA["case"][tie] == c) for c in KA["case"][tie]]); cw /= cw.sum()
errR = np.c_[KR["fit_L"]-KR["true_L"], KR["fit_i87"]-KR["true_i87"], (KR["fit_i87"]-KR["fit_i6"])/(KR["true_i87"]-KR["true_i6"])]
w1, w2 = 1/dep["tess_slope_e"]**2, 1/dep["SNg"]["cam_slope_e"]**2; sl = (w1*dep["tess_slope"]+w2*dep["SNg"]["cam_slope"])/(w1+w2); sle = (w1+w2)**-.5; R["rel_slope"], R["rel_slope_e"] = sl, sle
R["known"] = dict(n=12, L_mean=float(np.sum(cw*errF[:, 0])), L_sd=float(np.sqrt(np.cov(errF[:, 0], aweights=cw))), i_mean=float(np.sum(cw*errF[:, 1])), i_min=errF[:, 1].min(), i_max=errF[:, 1].max(), g_mean=float(np.sum(cw*errF[:, 2])), g_min=errF[:, 2].min(), g_max=errF[:, 2].max(), rev_i=[errR[:, 1].min(), errR[:, 1].max()], rev_L=[errR[:, 0].min(), errR[:, 0].max()])
br = rng.integers(0, 4, N); ip, ie = np.flatnonzero(S["code"] == "PHOEBE"), np.flatnonzero(S["code"] == "ellc"); j = np.where(br < 2, rng.choice(ip, N), rng.choice(ie, N)); e = np.zeros((N, 3)); e[:, 2] = 1
e[br == 1] = errF[rng.choice(len(errF), np.sum(br == 1), p=cw)]; e[br == 3] = errR[rng.integers(0, len(errR), np.sum(br == 3))]
Lx, i25, gn, rate = S["L"][j]-e[:, 0], S["i87"][j]-e[:, 1], gain[j]/e[:, 2], rng.normal(sl, sle, N)/dlog[j]/e[:, 2]
R["L"], R["i25"], R["gain"], R["rate_obs"], R["i25_raw"], R["L_raw"] = q95(Lx), q95(i25), q95(gn), q95(rate), [S["i87"].min(), S["i87"].max()], [S["L"].min(), S["L"].max()]; R["n_sol"] = len(S); R["branches"] = {n: dict(L=q95(Lx[br == k]), i=q95(i25[br == k]), rate=q95(rate[br == k])) for k, n in enumerate(("PHOEBE, as fitted", "PHOEBE, corrected", "ellc, as fitted", "ellc, corrected"))}
R["gain_raw"] = [gain.min(), gain.max()]; R["dlog"] = [dlog.min(), dlog.max()]
# ceilings of the main eclipse in the TESS band
C = np.array([D["depth1"][D["name"] == n].max() for n in S["name"]]); now = dep["tess_depth_s87"]*dep["tess"][3]["scale"]; R["ceiling"] = [C.min(), np.median(C), C.max()]; R["depth_now"] = now; R["room"] = [C.min()/now-1, np.median(C)/now-1, C.max()/now-1]
# (B) ----------------------------------------------------------------
M = table("mist_ms.csv"); ms = np.unique(M["mass"]); lr = {m: M["log_r"][M["mass"] == m] for m in ms}; lt = {m: M["log_teff"][M["mass"] == m] for m in ms}
def m_of(rho, te):
    """mass whose main-sequence track passes density rho (Sun = 1) at temperature te"""
    t = []
    for m in ms: ld = np.log10(m)-3*lr[m]; o = np.argsort(ld); t.append(np.interp(np.log10(rho), ld[o], lt[m][o], left=np.nan, right=np.nan))
    t = np.array(t); k = np.isfinite(t) & (ms > 1.2); return np.interp(np.log10(te), t[k], ms[k], left=np.nan, right=np.nan)
n = 4000; js = j[:n]; r1, q = S["r1"][js]*rng.normal(1, .02, n), rng.uniform(.30, .72, n); te = rng.uniform(7900, 9500, n); rho = 1/((1+q)*r1**3*74.53*P0**2); m1 = np.array([m_of(a, b) for a, b in zip(rho, te)]); g = np.isfinite(m1); mp = (m1*(1+q))[g]; R["rho1"] = q95(rho); R["m1"] = q95(m1[g]); R["mpair"] = q95(mp); R["mass_ok"] = float(g.mean()); a_ = (74.53*P0**2*mp)**(1/3); R["a_rsun"] = q95(a_); R["K1K2"] = q95(2*np.pi*a_*695700/(P0*86400)); print("pair mass", np.round(R["mpair"], 2), "star 1", np.round(R["m1"], 2), "usable", g.mean())
# (D) ---------------------------------------------------------------- precession about the total angular momentum, circular orbits, quadrupole order
def period(M_, m3, cj, q=.5, P2=220.6):
    MT = M_+m3; mu = M_*q/(1+q)**2; G1 = mu*M_**(2/3)*P0**(1/3); G2 = M_*m3/MT*MT**(2/3)*P2**(1/3); G = np.sqrt(G1**2+G2**2+2*G1*G2*cj); return 4/3*P2**2/P0*MT/m3/365.25*G2/G/cj, G1/G2
ch = np.load(OUT+"/timing_chain.npz"); mix = np.vstack([ch[m] for m in ("circ", "ecc", "circ+dyn")]); Amu, Asd = np.mean(mix[:, 1]), np.std(mix[:, 1])
def propagate(Mp, NN=1200000):
    k = rng.integers(0, N, NN); i0 = i25[k]; r0 = rate[k]; Mq = rng.choice(Mp, NN)*rng.normal(1, .02, NN); m3 = rng.uniform(.3, 4, NN); cj = rng.uniform(-1, 1, NN); al = rng.uniform(0, 2*np.pi, NN); ci = np.cos(np.radians(i0)); si = np.sin(np.radians(i0)); sj = np.sqrt(1-cj**2)
    Pn, gg = period(Mq, m3, cj); be = np.arctan2(sj, gg+cj); c3 = ci*cj+si*sj*np.cos(al); GJ = np.sqrt(gg*gg+1+2*gg*cj); cI = np.clip((gg*ci+c3)/GJ, -1, 1); sI = np.sqrt(1-cI**2); ph = np.arccos(np.clip((ci-cI*np.cos(be))/(sI*np.sin(be)+1e-12), -1, 1))*np.sign(np.sin(al))
    a3 = ((Mq+m3)*(220.6/365.25)**2)**(1/3); A = a3*m3/(Mq+m3)*np.sqrt(1-c3**2)*AU_S; cosi = lambda t: cI*np.cos(be)+sI*np.sin(be)*np.cos(ph+2*np.pi*(t-2025)/Pn); fold = lambda c: np.degrees(np.arccos(np.clip(np.abs(c), 0, 1)))
    r = (np.degrees(np.arccos(np.clip(cosi(2027.), -1, 1)))-np.degrees(np.arccos(np.clip(cosi(2019.), -1, 1))))/8
    lw = -.5*((A-Amu)/Asd)**2; free = lw.copy(); s = .02                                 # r0 already carries the measurement error; s only smooths the match
    lw = lw-.5*((r-r0)/s)**2; w = np.exp(lw-lw.max()); w[np.abs(cj) < .03] = 0; ess = w.sum()**2/np.sum(w*w); x = rng.choice(NN, 40000, p=w/w.sum()); Y = np.arange(2025, 2400, .5); O = dict(m3=m3[x], M=Mq[x], jm=np.degrees(np.arccos(np.abs(cj[x]))), P=np.abs(Pn[x]), rate=r[x], i3=np.degrees(np.arccos(c3[x])), sol=j[k[x]], L=Lx[k[x]], i25=i0[x])
    I = np.empty((len(x), len(Y)), np.float32)
    for n_, t in enumerate(Y): I[:, n_] = fold((cI*np.cos(be))[x]+(sI*np.sin(be))[x]*np.cos(ph[x]+2*np.pi*(t-2025)/Pn[x]))
    O["peak"] = Y[np.argmax(np.diff(I, axis=1) < 0, 1)]; O["imax"] = I[np.arange(len(x)), np.argmax(np.diff(I, axis=1) < 0, 1)]
    O["traj"] = np.array([fold((cI*np.cos(be))[x[:4000]]+(sI*np.sin(be))[x[:4000]]*np.cos(ph[x[:4000]]+2*np.pi*(t-2025)/Pn[x[:4000]])) for t in np.r_[np.arange(1885, 2025, 5), np.arange(2025, 2061, 1)]]).T
    ww = np.exp(free-free.max()); y = rng.choice(NN, 40000, p=ww/ww.sum()); O["rate_free"] = r[y]; print("effective draws %.0f" % ess); return O
P = propagate(mp); R["m3"], R["mutual"], R["Pprec"], R["rate_now"], R["i3"], R["peak"], R["imax"] = (q95(P[k]) for k in ("m3", "jm", "P", "rate", "i3", "peak", "imax")); R["rate_free"] = q95(np.abs(P["rate_free"])); R["rate_free_share"] = float(np.mean(np.abs(P["rate_free"]) > R["rate_obs"][0]))
for lab, sc in (("light", .8), ("heavy", 1.5)): x = propagate(mp*sc, 600000); R["peak_"+lab], R["rate_"+lab], R["m3_"+lab] = q95(x["peak"]), q95(x["rate"]), q95(x["m3"])
fm = (mix[:, 1]/AU_S)**3/(mix[:, 0]/365.25)**2
def mmin(M_, f): m = np.linspace(.1, 6, 3000); return np.interp(f, m**3/(M_+m)**2, m)
R["m3_min"] = q95([mmin(a, b) for a, b in zip(rng.choice(mp, 4000), rng.choice(fm, 4000))])
K = 2*np.pi*mix[:, 1]*299792.458/(mix[:, 0]*86400)/np.sqrt(1-np.minimum(mix[:, 2]**2+mix[:, 3]**2, .9)); R["K_pair"] = q95(K)
# (C) ---------------------------------------------------------------- light, TESS band ~ Ic; the surface brightness of a dwarf of each temperature
W = table("dwarfs.csv"); o = np.argsort(W["teff"]); sb = lambda t: np.interp(t, W["teff"][o], (W["mi"]+5*np.log10(W["radius"]))[o]); om = np.argsort(W["mass"]); mi = lambda m: np.interp(m, W["mass"][om], W["mi"][om]); a = (74.53*P0**2*P["M"])**(1/3); ph = np.flatnonzero(S["code"] == "PHOEBE"); u = rng.choice(ph, len(a)); Lp = (S["r1"][u]*a)**2*10**(-.4*sb(S["T1"][u]))+(S["r2"][u]*a)**2*10**(-.4*sb(S["T1"][u]*S["t_ratio"][u])); l3 = 10**(-.4*mi(P["m3"])); west = rng.uniform(.128, .149, len(a)); nb = .02; f3 = (1-west-nb)*l3/(l3+Lp); tot = west+nb+f3
fmin = 10**(-.4*mi(rng.choice(np.array([mmin(x, y) for x, y in zip(rng.choice(mp, 4000), rng.choice(fm, 4000))]), len(a)))); f0 = (1-west-nb)*fmin/(fmin+Lp); R["f3"], R["L_budget"], R["L_budget_dark"], R["L_budget_min"] = q95(f3), q95(tot), [.148, .169], q95(west+nb+f0); R["west_share"] = [.128, .149]; R["neigh"] = nb
P.pop("peak_w", None); np.savez(OUT+"/physics_draws.npz", Lx=Lx[:40000], i25all=i25[:40000], rate_obs=rate[:40000], br=br[:40000], tot=tot, **{k: v for k, v in P.items()}); put("physics", R)
for k in ("L", "i25", "gain", "rate_obs", "rate_now", "m3_min", "m3", "mutual", "Pprec", "imax", "peak", "peak_light", "peak_heavy", "f3", "L_budget", "L_budget_min", "ceiling", "room", "K_pair", "K1K2", "rate_free", "known", "rel_slope", "rel_slope_e", "branches"): print(k, {a: (np.round(b, 3).tolist() if not isinstance(b, dict) else {c: np.round(d, 2).tolist() for c, d in b.items()}) for a, b in R[k].items()} if isinstance(R[k], dict) else np.round(R[k], 4).tolist())

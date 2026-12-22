"""Three small checks. (1) Brightness between eclipses, in TESS and season by season in ASAS-SN g, which fading extra light would change. (2) The ripple near 1.416 cycles per day. (3) The energy a magnetic cycle of the cooler star would need to shift the eclipse times (Applegate 1992, thin-shell form). Writes results/extras.json."""
from common import *; from timing import sector_fit; R = {}; T = get("timing"); q = {}
for s in SEC:
    d = table(f"tess_s{s}.csv"); t, f = d["btjd_tdb"], d["flux_e_per_s"]; ph = (t-T0-T[f"s{s}_pri"]["oc"]/86400)/P0 % 1; q[s] = float(np.median(f[np.abs(np.abs(ph-.5)-.25) < .05])); g, F = tess(s); E = np.genfromtxt(OUT+"/eclipse_times.csv", delimiter=",", names=True); z = E[(E["sector"] == s) & (E["btjd_reference"] > 0)]; p = np.polyfit(z["btjd_reference"], z["oc_s"], 1); ph = (g-T0-np.polyval(p, g)/86400)/P0; best = (1e9,); A0 = design(ph, CAD[s], 25 if s != 6 else 15); w = robust(A0, F)[2]
    for nu in np.arange(1.34, 1.50, .004):
        A = np.c_[A0, np.cos(2*np.pi*nu*g), np.sin(2*np.pi*nu*g)][w]; c = np.linalg.lstsq(A, F[w], rcond=None)[0]; x = np.sum((F[w]-A@c)**2)
        if x < best[0]: best = (x, nu, np.hypot(*c[-2:]))
    R[f"ripple{s}"] = dict(freq=best[1], amp=best[2]); print("S%d brightness between eclipses %.0f e/s; ripple %.3f per day, %.2f ppt" % (s, q[s], best[1], 1e3*best[2]))
v = np.array(list(q.values())); R["quad"] = q; R["quad_spread"] = float(v.max()/v.min()-1); R["quad_first3"] = float(v[:3].max()/v[:3].min()-1); R["quad_111"] = float(v[3]/v[2]-1); print("first three sectors agree within %.1f%%; sector 111 against 87: %+.1f%%" % (100*R["quad_first3"], 100*R["quad_111"]))
V = table("SNg_level.csv"); B = []
for c in np.unique(V["camera"]): k = V["camera"] == c; B.append(1e3*np.polyfit(V["season"][k], V["mag_quadrature"][k], 1, w=1/np.hypot(V["err"][k], .003))[0])
B = np.array(B); R["level_slope"], R["level_slope_e"], R["level_need"] = B.mean(), B.std(ddof=1)/len(B)**.5, 1085.7*get("physics")["rel_slope"]; R["level_rms"] = float(np.sqrt(np.mean([np.var(V["mag_quadrature"][V["camera"] == c]) for c in np.unique(V["camera"])]))); print("ASAS-SN g brightness between eclipses: %+.1f ± %.1f mmag per year; fading light needs %+.1f" % (R["level_slope"], R["level_slope_e"], R["level_need"]))
G, M, Rs, L = 6.674e-11, 1.989e30, 6.957e8, 3.828e26; P = P0*86400; Pm = T["mix"]["P2"][2]*86400; amp = T["mix"]["A"][2]; O = []
for m2, r2, T2, qq in ((1.2, 2.0, 5500, .6), (.6, 1.9, 5500, .35)):       # the two ends of what the cooler star may be
    a = 6.7*Rs; dP = 2*np.pi*amp/Pm*P; dJ = G*(m2*M)**2/(r2*Rs)*(a/(r2*Rs))**2*dP/(6*np.pi); I = 2/3*.1*m2*M*(r2*Rs)**2; O.append(dJ**2/I/(L*r2**2*(T2/5772)**4*Pm))
R["magnetic"] = [min(O), max(O)]; print("a magnetic cycle needs %.0f-%.0f times the cooler star's whole output" % tuple(R["magnetic"])); put("extras", R)

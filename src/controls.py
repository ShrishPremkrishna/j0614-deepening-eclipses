"""Do Harvard plates show eclipses at their true depth? Three known eclipsing binaries near the target, of similar brightness, on the same plates with the same cuts: depth on plates before 1955 against depth in ASAS-3 V.
They are the nearest catalogued ones (ASAS, V 10-11.2, amplitude 0.52-1.05 mag, period 0.65-6 d) that also have ASAS-3 light curves. Periods are searched within 0.0004 d on each data set; the target goes through the same search. Writes results/controls.json."""
from common import *
def scan(t, f, p, span=4e-4, nb=100):
    loss = 1-f; best = (-1e9,); step = p*p/(t.max()-t.min())/10
    for q in np.arange(p-span, p+span, step):
        j = np.floor((t/q % 1)*nb).astype(int) % nb; n = np.bincount(j, minlength=nb); s = np.bincount(j, loss, nb); w = lambda z: sum(np.roll(z, i) for i in range(-2, 3)); N_, S_ = w(n), w(s); z = (S_/np.maximum(N_, 1)-loss.mean())*np.sqrt(N_); i = z.argmax()
        if z[i] > best[0]: best = (z[i], q, (i+.5)/nb)
    ph = (t/best[1]-best[2]+.5) % 1-.5; c, o = np.abs(ph) < .025, (np.abs(ph) > .19) & (np.abs(ph) < .31); D = 1-f[c].mean()/f[o].mean(); return dict(period=best[1], depth=D, err=float(np.hypot(f[c].std(ddof=1)/c.sum()**.5, f[o].std(ddof=1)/o.sum()**.5)), n=len(t), n_core=int(c.sum()))
R = {}; P, A = table("controls_plates.csv"), table("controls_asas3.csv")
for s, p in (("062052+0307.8", .97756), ("060500+1233.1", .80914), ("055106+0926.6", .8832)):
    k, a = P["star"] == s, A["star"] == s; m = A["vmag"][a]; q = np.abs(m-np.median(m)) < 1.5; f = 10**(-.4*(m[q]-np.median(m[q]))); R[s] = dict(plates=scan(P["jd_minus_2400000"][k], P["flux_rel"][k], p), asas3=scan(A["hjd_minus_2450000"][a][q], f, p))
T = table("plates.csv"); k = T["year"] < 1955; d = table("ASAS3.csv"); R["target"] = dict(plates=scan(T["jd_minus_2400000"][k], T["flux_rel"][k], P0), asas3=scan(d["btjd"], d["flux_rel"], P0))
for s, r in R.items(): print("%-14s plates %.3f ± %.3f (P %.6f, n %d)   ASAS-3 %.3f ± %.3f (P %.6f, n %d)   ratio %.2f" % (s, *[r["plates"][x] for x in ("depth", "err", "period", "n")], *[r["asas3"][x] for x in ("depth", "err", "period", "n")], r["plates"]["depth"]/r["asas3"]["depth"]))
put("controls", R)

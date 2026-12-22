"""Collect the accepted light-curve solutions (made by the code in starmodels/) into data/geometry_fits.csv, and each one's eclipse depth against tilt into data/depth_vs_tilt.csv.
Run twice: python3 freeze_geometry.py phoebe ; <python with ellc> freeze_geometry.py ellc"""
import os, sys, numpy as np
SRC = os.path.dirname(os.path.abspath(__file__)); D = os.path.abspath(SRC+"/../data"); W = os.path.abspath(SRC+"/../starmodels"); sys.path.insert(0, W); os.chdir(W); code = sys.argv[1]; I = np.r_[np.arange(80, 89.6, .25), 89.9]; G, V = [], []
if code == "phoebe":
    import roche_test as rt; em = rt.algemu.Emu(*rt.algemu.load()); PH = rt.PH; H = None
    for l in open("roche_direct.log"):
        f = l.split()
        if f[0] == "star": H = f; continue
        if f[0] != "real" or f[2] not in ("add", "binary") or f[3] != "all": continue
        x = dict(zip(H, f)); g = lambda k: float(x[k]); name = f"PHOEBE-{x['mode']}-{x['L']}"; G.append((name, "PHOEBE", g("L"), g("dense"), *[g(k) for k in ("i1", "i2", "i3", "i4", "q", "r1")], float(em.r2([[g("q"), 0., g("fill")]])[0]), g("tr"), g("T1")))
        p = np.array([[g("q"), g("r1"), g("fill"), g("tr"), i, g("a2"), g("T1"), g("g2")] for i in I]); F = em(p); q = np.array([np.interp(.25, PH, y) for y in F])
        c1, c2 = g("c1"), g("c2"); m = lambda v: v if x["mode"] == "binary" else 1.      # the smooth terms are part of the fitted light curve
        for i, y, z in zip(I, F, q): f = lambda v, c, c_: (1-g("L"))*v+g("L")+(c1*c+c2*c_)*m(v); b = f(z, 0, -1); V.append((name, i, 1-f(y[0], 1, 1)/b, 1-f(y[-1], -1, 1)/b))
else:
    sys.argv = ["x", "x", "real", "atm"]; import ellcfit as E
    for tag in ("atm", "ours", "free"):
        T = np.load(f"ellc_{tag}.npy")
        for r in T[T[:, 1] < T[:, 1].min()+10]:
            L = r[0]; name = f"ellc-{tag}-{L:.2f}"; G.append((name, "ellc", L, r[1], *r[12:16], r[5], r[3], r[4], np.nan, np.nan))
            for i in I:
                c = E.curve(r[3:12], min(i, 89.9))
                if c is None: continue
                f = c*(1-L)+L+r[20]*np.cos(2*np.pi*E.XG)+r[21]*np.cos(4*np.pi*E.XG); z = np.interp(.25, E.XG, f); V.append((name, i, 1-f[0]/z, 1-f[-1]/z))
for fn, h, R in (("geometry_fits", "name,code,L,cost,i6,i33,i87,i111,q,r1,r2,t_ratio,T1", G), ("depth_vs_tilt", "name,i,depth1,depth2", V)):
    p = f"{D}/{fn}.csv"; old = [l for l in open(p).read().split("\n")[1:] if l and not l.startswith(("PHOEBE" if code == "phoebe" else "ellc")+"-")] if os.path.exists(p) else []
    new = [",".join(x if isinstance(x, str) else "%.5g" % x for x in r) for r in R]; open(p, "w").write("\n".join([h]+sorted(old+new, key=lambda l: l.split(",")[0]))+"\n"); print(fn, len(new), "new", len(old), "kept")

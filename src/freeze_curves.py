"""Full model light curves at each sector's tilt for every PHOEBE solution (data/model_curves.csv), used by shape.py to say what a change of tilt should look like."""
import os, sys, numpy as np
SRC = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(SRC+"/../starmodels"); sys.path.insert(0, W); os.chdir(W); import roche_test as rt; from scipy.interpolate import CubicSpline
em = rt.algemu.Emu(*rt.algemu.load()); out = open(SRC+"/../data/model_curves.csv", "w"); out.write("name,sector,phase,flux\n"); X = np.linspace(0, .5, 201)
for l in open("roche_direct.log"):
    f = l.split()
    if f[0] == "star": H = f; continue
    if f[0] != "real" or f[2] not in ("add", "binary") or f[3] != "all": continue
    x = dict(zip(H, f)); g = lambda k: float(x[k])
    for s, k in ((6, "i1"), (33, "i2"), (87, "i3"), (111, "i4")):
        y = em(np.array([[g("q"), g("r1"), g("fill"), g("tr"), g(k), g("a2"), g("T1"), g("g2")]]))[0]; y = CubicSpline(rt.PH, y)(X); m = y if x["mode"] == "binary" else 1.; y = (1-g("L"))*y+g("L")+(g("c1")*np.cos(2*np.pi*X)+g("c2")*np.cos(4*np.pi*X))*m
        out.writelines("PHOEBE-%s-%s,%d,%.4f,%.6f\n" % (x["mode"], x["L"], s, a, b) for a, b in zip(X, y))

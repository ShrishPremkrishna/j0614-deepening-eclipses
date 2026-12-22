"""Spot check with none of the pipeline's functions: mid-eclipse time (mirror symmetry) and depth, straight from raw TESS flux, against results/timing.json."""
import csv, json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rd = lambda f: np.array([[float(x) for x in r] for r in list(csv.reader(open(R+"/"+f)))[1:]])
P, T0 = 1.234931, 3676.93790; 
for s in (33, 87, 111):
    t, f = rd(f"data/tess_s{s}.csv").T; mids, dep = [], []
    for e in range(int((t.min()-T0)/P)-1, int((t.max()-T0)/P)+2):
        c = T0+e*P-85/86400; q = np.abs(t-c) < .055
        if q.sum() < .75*.11/np.median(np.diff(t)): continue
        x, y = t[q]-c, f[q]; best = min(np.linspace(-.006, .006, 241), key=lambda d: np.sum((np.interp(x-d, np.sort(d-x), y[np.argsort(d-x)])-y)[np.abs(x-d) < .045]**2)); mids.append((c+best-T0-e*P)*86400)
        o = (np.abs(np.abs(t-c)/P-.25) < .03); dep.append(1-np.median(y[np.abs(x-best) < .004])/np.median(f[o]) if o.sum() > 5 else np.nan)
    print("S%d mirror-symmetry mid-eclipse, O-C %.0f s (scatter %.0f, n=%d); raw depth %.4f" % (s, np.mean(mids), np.std(mids), len(mids), np.nanmedian(dep)))
j = json.load(open(R+"/results/timing.json")); print("pipeline O-C:", {s: round(j[f"s{s}_pri"]["oc"]) for s in (33, 87, 111)})

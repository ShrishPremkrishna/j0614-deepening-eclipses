"""Which other periods are still alive? Best chi2 of each timing model on a grid of outer periods, with a straight clock, a curved clock, and a free clock error for every survey season (60 s prior). Also what each surviving period says will happen in spring 2027. Writes results/alias.json."""
import timing as TM; from common import *; from scipy.optimize import least_squares; from multiprocessing import Pool
class J2(TM.Joint):
    def __init__(s, season=None, quad=False):
        z = np.load(OUT+"/timing_points.npz"); s.t, s.y, s.w, s.lab = z["t"], z["y"], z["w"], z["lab"]; x = (s.t-1500)/1000; c = [np.ones(len(x)), x]+([x*x] if quad else [])+[(s.lab == i)*1. for i in range(4)]; pr = [0]*(3 if quad else 2)+[1/120.]*4
        if season:
            sea = np.floor(year(s.t)-.55)
            for i in range(4):
                for y in np.unique(sea[s.lab == i]): c.append(((s.lab == i) & (sea == y))*1.); pr.append(1/season)
        s.B = np.array(c).T*np.sqrt(s.w)[:, None]; k = np.array(pr) > 0; P = np.diag(pr)[k]; s.Bp = np.vstack([s.B, P]); s.Q = np.linalg.qr(s.Bp)[0]; s.yp = np.r_[s.y*np.sqrt(s.w), np.zeros(k.sum())]
CASES = {"straight clock": {}, "curved clock": dict(quad=True), "clock error per season": dict(season=60.)}
ST = {"ecc": [(.1, .45), (.45, .1), (-.4, .2), (.2, -.4), (-.2, -.4)], "circ+dyn": [(.3, -.7), (.8, .8), (.3, 2.4), (.8, 2.4), (.5, 1.6)]}
def one(a):
    case, P = a; J = J2(**CASES[case]); best = (1e9,)
    for m in ("ecc", "circ+dyn"):
        for u in ST[m]:
            for tp in (.05, .3, .55, .8):
                f = (lambda q: J.res([P, q[0], q[2], q[3], q[1]])) if m == "ecc" else (lambda q: J.res([P, q[0], 0, 0, q[1], q[2], q[3]])); lo, hi = ([0, -2, -.92, -.92], [900, 3, .92, .92]) if m == "ecc" else ([0, -2, 0, -4], [900, 3, 1, 7])
                o = least_squares(f, [150, tp, *u], x_scale=[20, .1, .2, .2], bounds=(lo, hi), max_nfev=25); c = 2*o.cost
                if c < best[0]: best = (c, m, o.x.tolist())
    c, m, q = best; p = [P, q[0], q[2], q[3], q[1]] if m == "ecc" else [P, q[0], 0, 0, q[1], q[2], q[3]]; l = J.lin(p); x = np.array([4412.957, 4504.344]); y = l[1]*(x-1500)/1000+delay(x, *p)+(l[2]*((x-1500)/1000)**2 if CASES[case].get("quad") else 0); v = np.gradient(delay(np.arange(4383., 4748), *p), 86400.)*299792.458
    return dict(case=case, P=P, chi2=c, model=m, p=p, slip=y[1]-y[0], rv=.5*(v.max()-v.min()), n=len(J.t))
if __name__ == "__main__":
    grid = np.unique(np.round(np.r_[np.arange(160, 262, 2.), np.arange(166, 174, .5), np.arange(213, 227, .4), 169.6, 218.1, 220.6, 222.2], 2)); jobs = [(c, float(P)) for c in CASES for P in grid]; R = {}
    with Pool(int(os.getenv("NP", 7))) as pool: O = pool.map(one, jobs, chunksize=2)
    for c in CASES:
        o = [x for x in O if x["case"] == c]; b = min(o, key=lambda x: x["chi2"]); s2 = b["chi2"]/b["n"]; R[c] = dict(P=[x["P"] for x in o], dchi2=[(x["chi2"]-b["chi2"])/s2 for x in o], best=b, scale=s2, alias=[])
        for lo, hi in ((165, 175), (213, 217), (217, 219.2), (221.5, 223.6), (223.6, 227), (230, 262)): x = min((x for x in o if lo <= x["P"] <= hi), key=lambda x: x["chi2"]); R[c]["alias"].append(dict(P=x["P"], dchi2=(x["chi2"]-b["chi2"])/s2, slip=x["slip"], rv=x["rv"], model=x["model"], p=x["p"]))
        R[c]["exact"] = [dict(P=x["P"], dchi2=(x["chi2"]-b["chi2"])/s2, slip=x["slip"], rv=x["rv"], A=x["p"][1], model=x["model"]) for q in (169.6, 218.1, 222.2) for x in o if x["P"] == q]
        print(c, "exact", [(x["P"], round(x["dchi2"]), round(x["slip"]), round(x["rv"], 1)) for x in R[c]["exact"]])
        print(c, "best P %.2f chi2 %.1f slip %.0f rv %.1f |" % (b["P"], b["chi2"], b["slip"], b["rv"]), " ".join("%.1f d: +%.0f (slip %+.0f, rv %.0f, A %.0f)" % (a["P"], a["dchi2"], a["slip"], a["rv"], a["p"][1]) for a in R[c]["alias"]))
    put("alias", R)

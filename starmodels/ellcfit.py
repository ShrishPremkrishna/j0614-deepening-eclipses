"""Second light-curve code (ellc 1.9.1) on exactly the data the PHOEBE fits use (folded.npz; S111 = orbit 1 only), or on PHOEBE-made fakes. settings from an independent fit of the same star.
Run with a Python that has ellc: PY -I ellcfit.py out.npy WHAT RULE [DROP sectors]. WHAT: real | 2:k (truths2 fake k). RULE:
 ref   limb and gravity darkening fixed as the reference setting (.28 .40 quad .20, .70 .35), no smooth terms
 free  linear limb darkening, gravity darkening free
 ours  free, plus shared cos / cos2 smooth terms, 10 mmag gaussian
 atm   ours, but limb darkening held to the PHOEBE atmosphere values given in U0 within 0.1
Each sector: free scale, extra light may differ by 0.8% (gaussian). Rows: L chi2 rms(ppt) r1 r2 q J heat2 u1 u2 g1 g2 i6 i33 i87 i111 d.. s1 s2"""
import sys, os, time, numpy as np, ellc; from multiprocessing import Pool; from scipy.optimize import least_squares; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W); from joint_tools import smear_spline
SEC = (6, 33, 87, 111); CAD = {6: 1800., 33: 600., 87: 200., 111: 200.}; XG = np.unique(np.round(np.r_[np.arange(0, .1261, .003), np.arange(.126, .376, .0125), np.arange(.374, .5001, .003), .5], 6)); PH = np.r_[np.linspace(0, .11, 13), np.linspace(.135, .365, 7), np.linspace(.39, .5, 13)]
U0 = tuple(map(float, os.environ.get("U0", ".28 .40").split())); GRID = os.environ.get("GRID", "sparse"); HEAT = os.environ.get("HEAT", "simple")
def curve(b, inc):
    r1, r2, q, J, h, u, v, g1, g2 = b; kw = dict(heat_1=.25, heat_2=h) if HEAT == "simple" else dict(heat_1=[.3, 1, .4], heat_2=[h, 1, .4])
    try: f = ellc.lc(XG, radius_1=r1, radius_2=r2, sbratio=J, incl=inc, q=q, gdc_1=g1, gdc_2=g2, shape_1="roche", shape_2="roche", grid_1=GRID, grid_2=GRID, ld_1="quad", ld_2="quad", ldc_1=[u, .2], ldc_2=[v, .2], verbose=0, **kw)
    except Exception: return None
    return f/f.max() if np.all((f > 0) & (f < 3)) else None
#            r1   r2   q    J    h2   u1   u2   g1   g2
LO = np.r_[.14, .14, .12, .04, 0., .02, .02, .25, .08, [72.]*4, [-.04]*4, -.06, -.06]; HI = np.r_[.45, .45, 2.8, .7, 1.2, .70, .80, 1.25, .85, [89.99]*4, [.04]*4, .06, .06]
def setup():
    Z = np.load(W+"/folded.npz"); D = {s: (Z[f"x{s}"], Z[f"y{s}"], Z[f"e{s}"]) for s in SEC}
    if WHAT != "real":
        T = np.load(W+"/truths2.npz"); k = int(WHAT.split(":")[1]); rng = np.random.default_rng(77+k)
        for n, s in enumerate(SEC): x, y, e = D[s]; L = T["l3"][k]+rng.normal(0, .006); D[s] = (x, (smear_spline(x, CAD[s], PH)@T["Y"][k, n])*(1-L)+L, e)
    return [(s, x, y, e, smear_spline(x, CAD[s], XG)) for s, (x, y, e) in D.items() if str(s) not in DROP]
def fit(a):
    L, st = a; f0 = {"ref": [5, 6, 7, 8, 17, 18], "free": [17, 18], "ours": [], "atm": []}[RULE]; ns = {s: n for n, s in enumerate(SEC)}; use = [ns[d[0]] for d in DATA]; dead = [9+n for n in range(4) if n not in use]+[13+n for n in range(4) if n not in use]
    b = np.r_[[(.322, .272, .75), (.295, .30, .93), (.337, .25, .35), (.288, .311, .5)][st], .29, .35, U0 if RULE == "atm" else (.28, .40), .7, .35, [(82.5, 83.1, 84.8, 85.6), (81.9, 82.5, 84.0, 85.), (81.2, 81.8, 83.2, 84.), (83., 83.4, 85., 85.9)][st], np.zeros(6)]; act = [j for j in range(19) if j not in f0+dead]
    def res(p, one=None):
        c = b.copy(); c[act] = p; out = []
        for s, x, y, e, M in DATA:
            n = ns[s]
            if one is not None and one != n: out.append(None); continue
            m = curve(c[:9], c[9+n])
            if m is None: out.append(np.full(len(x), 30.)); continue
            q = L+c[13+n]; m = (M@m)*(1-q)+q+c[17]*np.cos(2*np.pi*x)+c[18]*np.cos(4*np.pi*x); w = 1/e**2; m = m*((w*m)@y)/((w*m)@m); out.append((y-m)/e)
        return out
    pr = lambda p: (lambda c: np.r_[c[13:17]/.008, c[17:19]/.010, ((c[5]-U0[0])/.1, (c[6]-U0[1])/.1) if RULE == "atm" else (0., 0.)])(np.r_[b][:0].tolist() or full(p))
    def full(p): c = b.copy(); c[act] = p; return c
    F = lambda p: np.concatenate(res(p)+[pr(p)])
    def J(p):
        r0 = res(p); q0 = pr(p); K = np.empty((sum(map(len, r0))+len(q0), len(p)))
        for i, j in enumerate(act):
            h = 3e-4 if j < 9 else (3e-3 if j < 13 else 1e-4); h = -h if p[i]+h > HI[j] else h; z = p.copy(); z[i] += h; one = (j-9) % 4 if 9 <= j < 17 else None; r = [a if a is not None else r0[k] for k, a in enumerate(res(z, one))]; K[:, i] = (np.concatenate(r+[pr(z)])-np.concatenate(r0+[q0]))/h
        return K
    sc = np.r_[.01, .01, .1, .02, .1, .1, .1, .2, .1, [.5]*4, [.008]*4, .005, .005][act]; o = least_squares(F, np.clip(b[act], LO[act]+1e-5, HI[act]-1e-5), J, bounds=(LO[act], HI[act]), x_scale=sc, max_nfev=30, ftol=1e-4); c = full(o.x); r = np.concatenate([a*d[3] for a, d in zip(res(o.x), DATA)]); return np.r_[L, 2*o.cost, 1e3*r.std(), c]
if __name__ == "__main__":
    WHAT, RULE = sys.argv[2:4]; DROP = sys.argv[4:]; DATA = setup(); t0 = time.time(); LS = list(map(float, os.environ.get("L3", "0 .05 .1 .15 .2 .25 .3 .35").split())); ST = list(map(int, os.environ.get("STARTS", "0 3").split()))
    with Pool(int(os.environ.get("NP", 4))) as p: R = np.array(p.map(fit, [(l, s) for l in LS for s in ST], chunksize=1))
    B = np.array([(lambda r: r[r[:, 1].argmin()])(R[R[:, 0] == l]) for l in LS]); np.save(sys.argv[1], B); b = B[B[:, 1].argmin()]
    print("ellc %s, rule %s%s, grid %s heat %s | %.0f s" % (WHAT, RULE, " without "+",".join(DROP) if DROP else "", GRID, HEAT, time.time()-t0)); print("   l3  ", " ".join("%5.2f" % l for l in LS)); print("   chi2", " ".join("%5.0f" % c for c in B[:, 1])); print("   rms ", " ".join("%5.2f" % c for c in B[:, 2]))
    print("   best l3 %.2f: r1 %.3f r2 %.3f q %.2f J %.3f heat %.2f u %.2f %.2f g %.2f %.2f tilt %.2f %.2f %.2f %.2f smooth %.1f %.1f mmag" % (b[0], *b[3:16], *1e3*b[20:22]))

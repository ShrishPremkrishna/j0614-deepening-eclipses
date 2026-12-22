"""How wrong can the tilt, its change and the uneclipsed light be when the star model is wrong? Twelve stars are made with ellc and fitted with the PHOEBE library, by the same rules as the real star.
Four copy the best fits to the real star with two settings of gravity darkening; eight are random draws (seed 11, fixed before any was fitted). No noise and no smooth terms are injected.
  make: <python with ellc> known_answers.py make FILE      fit: python3 known_answers.py fit FILE     -> data/known_answers.csv"""
import os, sys, numpy as np; from multiprocessing import Pool
SRC = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(SRC, "..", "starmodels"); sys.path.insert(0, W); FILE = os.path.abspath(sys.argv[2]); os.chdir(W); T = np.array([2018.99, 2021.0, 2025.01, 2026.92])
def egg(q): return .49*q**(2/3)/(.6*q**(2/3)+np.log(1+q**(1/3)))
def make():
    from joint_tools import smear_spline; import heat_test as h; h.exact, h.method, h.h1 = True, "resolved", .25; f = h.fit; f.GRID = "very_fine"; D = np.load("folded.npz"); rows = [np.loadtxt("heat_resolved_atm_wide.log", skiprows=2)[1], np.loadtxt("heat_resolved_atm_denseph3.log", skiprows=2)[4]]; C = []
    for r in rows:
        for g in (0, 1):
            b = r[5:14].copy(); b[7:] = b[7:] if g == 0 else (.7, .35)
            C.append((b, r[14]+np.array([-2., -1.6, 0, .85]), r[0]))
    rng = np.random.default_rng(11)
    while len(C) < 12:
        q = rng.uniform(.3, .6); b = np.array([rng.uniform(.285, .32), egg(q)*rng.uniform(.90, .985), q, rng.uniform(.2, .3), rng.uniform(.2, .5), rng.uniform(.2, .4), rng.uniform(.3, .45), rng.uniform(.3, 1.2), rng.uniform(.1, .8)]); i = rng.uniform(83.5, 86.5)+rng.uniform(1.4, 2.4)/6.02*(T-2025.01); L = rng.uniform(.15, .35)
        if h.curve(b, i[0]) is not None and h.curve(b, i[3]) is not None: C.append((b, i, L))
    Y = [np.stack([smear_spline(D[f"x{s}"], f.CAD[s], f.XG)@h.curve(b, i) for i, s in zip(inc, f.SEC)]) for b, inc, L in C]; np.savez(FILE, y=Y, b=[c[0] for c in C], inc=[c[1] for c in C], L=[c[2] for c in C]); print("made", len(Y))
def run(job):
    j, L, k = job; t = rt.Test("real", L, "add", "all"); off = np.array([.004, -.004, .002, -.002])+Z["L"][j]; t.y = Z["y"][j]*(1-off[:, None])+off[:, None]; q, r, f, tr, a, g = rt.seeds[k]
    p, c, n = t.fit(np.r_[q, r, f, tr, a, 8600, g, np.array([82.5, 83., 84.5, 85.4])+2*(L-.2), np.zeros(6)], model); return c, p
if __name__ == "__main__":
    if sys.argv[1] == "make": make(); sys.exit()
    import roche_test as rt; Z = dict(np.load(FILE)); model = rt.algemu.Emu(*rt.algemu.load()); LS = [.10, .15, .20, .25, .30, .35, .40]; out = open(os.path.join(SRC, "..", "data", "known_answers.csv"), "w"); out.write("case,true_L,true_i6,true_i33,true_i87,true_i111,true_q,fit_L,cost,fit_i6,fit_i33,fit_i87,fit_i111,fit_q,dcost\n")
    with Pool(int(os.getenv("NP", 6))) as pool:
        F = pool.map(run, [(j, L, k) for j in range(len(Z["L"])) for L in LS for k in range(4)], chunksize=1)
    for j in range(len(Z["L"])):
        B = [min(F[(j*len(LS)+n)*4:(j*len(LS)+n)*4+4], key=lambda v: v[0]) for n in range(len(LS))]; m = min(b[0] for b in B)
        for L, (c, p) in zip(LS, B): out.write(",".join(["%d" % j, "%.3f" % Z["L"][j], *["%.3f" % x for x in Z["inc"][j]], "%.3f" % Z["b"][j][2], "%.2f" % L, "%.2f" % c, *["%.3f" % x for x in p[7:11]], "%.3f" % p[0], "%.2f" % (c-m)])+"\n")
        k = int(np.argmin([b[0] for b in B])); p = B[k][1]; print("case %2d true L %.2f i87 %.2f gain %.2f | fit L %.2f i87 %.2f gain %.2f chi2 %.1f" % (j, Z["L"][j], Z["inc"][j][2], Z["inc"][j][2]-Z["inc"][j][0], LS[k], p[9], p[9]-p[7], m), flush=True)

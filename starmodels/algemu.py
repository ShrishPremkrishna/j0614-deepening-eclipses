"""Emulator of the lobe-filling library algol.npz (star 2 at 90-99.95% of PHOEBE's critical radius). Same recipe as emu.py, one more input (gravity darkening of star 2).
Inputs: q r1 fill T2/T1 incl alb2 T1 gravb2. Star 2's radius comes from the stored r2 (r2/fill = critical radius, a function of q alone), never from phlib.rl.
`python algemu.py k` prints the held-out error of fold k (0-4)."""
import sys, os, itertools, numpy as np; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, W)
import emu; from emu import geo, PH
A = np.array([np.log(.13), .25, .90, .56, 0., .3, 7600., .08]); B = np.array([np.log(.75), .39, 1., .70, np.cos(np.radians(77.)), 1., 10400., .40])
def load(names=("algol.npz", "algol_lowq.npz")):
    Z = [np.load(W+"/"+f) for f in names if os.path.exists(W+"/"+f)]; X, Y, r2 = (np.concatenate([z[k] for z in Z]) for k in ("X", "Y", "r2")); g = np.isfinite(Y).all(1) & np.isfinite(r2); return X[g], Y[g], r2[g]
def U(x): x = np.atleast_2d(x).astype(float).copy(); x[:, 0] = np.log(x[:, 0]); x[:, 4] = np.cos(np.radians(x[:, 4])); return 2*(x-A)/(B-A)-1
class Emu:
    def __init__(s, X, Y, r2, deg=3, gdeg=2, noise=2e-4):
        s.c = np.polyfit(np.log(X[:, 0]), r2/X[:, 2], 7); s.cerr = np.abs(np.polyval(s.c, np.log(X[:, 0]))-r2/X[:, 2]).max()
        s.T = [t for d in range(deg+1) for t in itertools.combinations_with_replacement(range(8), d)]; s.G = sum(len(t) <= gdeg for t in s.T); s.u = U(X); P = s.poly(s.u); h = geo(s.x7(X)); s.W = []; R = np.empty_like(Y)
        for j in range(len(PH)): Q = np.c_[P, P[:, :s.G]*h[:, j:j+1]] if (h[:, j] > 0).sum() > 80 else P; w = np.linalg.solve(Q.T@Q+np.eye(Q.shape[1])*1e-6*len(X), Q.T@Y[:, j]); s.W.append(w); R[:, j] = Y[:, j]-Q@w
        s.l = np.array([2.5, 1.2, 2.5, 3., 1., 5., 4., 5.]); s.sd = np.maximum(R.std(0), 1e-6); K = s.k(s.u, s.u); s.al = np.linalg.solve(K+np.eye(len(X))*max((noise/s.sd.mean())**2, 1e-3), R)
    def r2(s, x): x = np.atleast_2d(x); return x[:, 2]*np.polyval(s.c, np.log(x[:, 0]))
    def x7(s, x): x = np.atleast_2d(x); return np.c_[x[:, 0], x[:, 1], s.r2(x), x[:, 3], x[:, 4], x[:, 5], x[:, 6]]
    poly = emu.Emu.poly
    def k(s, a, b): a, b = a/s.l, b/s.l; r = np.sqrt(np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None]-2*a@b.T, 0))*3**.5; return (1+r)*np.exp(-r)
    def __call__(s, x):
        u = U(x); P = s.poly(u); h = geo(s.x7(x)); o = s.k(u, s.u)@s.al
        for j, w in enumerate(s.W): o[:, j] += P@w[:P.shape[1]]+(0 if len(w) == P.shape[1] else (P[:, :s.G]@w[P.shape[1]:])*h[:, j])
        return o
if __name__ == "__main__":
    X, Y, r2 = load(); n = len(X); f = np.random.default_rng(0).permutation(n) % 5 == int(sys.argv[1]); np.set_printoptions(precision=1, suppress=True, linewidth=220)
    for deg, gd in ((2, 2), (3, 2)):
        E = Emu(X[~f], Y[~f], r2[~f], deg, gd); d = 1e3*(E(X[f])-Y[f]); i = X[f, 4]; r = np.sqrt((d**2).mean(1)); print("fold %s, %d curves, degrees %d/%d: held-out rms %.2f mmag, median |error| %.2f, median curve rms %.2f, 90%% %.2f; critical radius misfit %.1e" % (sys.argv[1], n, deg, gd, d.std(), np.median(np.abs(d)), np.median(r), np.quantile(r, .9), E.cerr), "| by tilt 77-81-84-87-90:", np.array([d[(i >= a) & (i < b)].std() for a, b in ((77, 81), (81, 84), (84, 87), (87, 90))]), "| by phase", d.std(0)[::4], flush=True)

"""Emulator of the wide library. Backbone: light hidden when two limb-darkened, slightly squashed discs overlap (exact geometry, so grazing/total corners are right); smooth polynomials times that, then a Gaussian process.
Judged on curves it never saw: `python emu.py` prints the held-out error by phase and tilt."""
import sys, os, glob, itertools, numpy as np; W = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(W, ".."))
from phlib import rl, PH
def load(names=None):
    Z = [np.load(f) for f in (names or sorted(glob.glob(W+"/widelib*.npz")))]; X, Y = np.vstack([z["X"] for z in Z]), np.vstack([z["Y"] for z in Z]); g = np.isfinite(Y).all(1); return X[g], Y[g], Z[0]["PH"]
A = np.array([np.log(.35), .235, .235, .55, 0., .2, 6500.]); B = np.array([np.log(3.), .36, .35, .76, np.cos(np.radians(74.)), 1., 9800.])
def U(x): x = np.atleast_2d(x).astype(float).copy(); x[:, 0] = np.log(x[:, 0]); x[:, 4] = np.cos(np.radians(x[:, 4])); return 2*(x-A)/(B-A)-1
gx, gw = np.polynomial.legendre.leggauss(24); gx, gw = .5*(gx+1), .5*gw
def hidden(ra, rb, d, u=.45):
    """fraction of disc a (linear limb darkening u) covered by disc b at centre distance d; arrays of one shape"""
    lo, hi = np.clip(d-rb, 0, ra), np.minimum(ra, d+rb); s = np.sin(np.pi/2*gx); r = (lo[..., None]+(hi-lo)[..., None]*s); dr = (hi-lo)[..., None]*np.pi/2*np.cos(np.pi/2*gx)*gw; c = (r*r+(d*d-rb*rb)[..., None])/np.maximum(2*r*d[..., None], 1e-12); a = np.arccos(np.clip(c, -1, 1)); I = 1-u+u*np.sqrt(np.maximum(1-(r/ra[..., None])**2, 0)); t = (2*a*r*I*dr).sum(-1)
    # rings of a lying wholly inside b (when b covers the centre)
    k = np.clip(rb-d, 0, ra)/ra; full = lambda z: np.pi*((1-u)*z*z+u*2/3*(1-(1-z*z)**1.5)); return (np.where(rb > d, full(k)*ra**2, 0)+np.where(rb > d, 0*t, 0)+np.where(rb > d, ring(ra, rb, d, u), t))/(ra*ra*full(1.))
def ring(ra, rb, d, u):
    lo, hi = np.clip(rb-d, 0, ra), np.minimum(ra, d+rb); s = np.sin(np.pi/2*gx); r = lo[..., None]+(hi-lo)[..., None]*s; dr = (hi-lo)[..., None]*np.pi/2*np.cos(np.pi/2*gx)*gw; a = np.arccos(np.clip((r*r+(d*d-rb*rb)[..., None])/np.maximum(2*r*d[..., None], 1e-12), -1, 1)); return (2*a*r*(1-u+u*np.sqrt(np.maximum(1-(r/ra[..., None])**2, 0)))*dr).sum(-1)
def geo(x):
    x = np.atleast_2d(x); q, r1, r2, i = x[:, 0], x[:, 1], x[:, 2], np.radians(x[:, 4]); c2 = np.cos(i)**2; d2 = c2[:, None]+(np.sin(i)**2)[:, None]*np.sin(2*np.pi*PH)**2; v = c2[:, None]/np.maximum(d2, 1e-12); f = lambda r, q: (r*(1-.5*q*r**3))[:, None]+(r**4*(1+q))[:, None]*(1/6-.5*v); a, b = f(r1, q), f(r2, 1/q); d = np.sqrt(np.maximum(d2, 1e-10)); near = PH < .25
    return np.where(near, hidden(a, b, d), hidden(b, a, d))
class Emu:
    def __init__(s, X, Y, deg=3, gdeg=2, noise=2e-4):
        s.T = [t for d in range(deg+1) for t in itertools.combinations_with_replacement(range(7), d)]; s.G = sum(len(t) <= gdeg for t in s.T); s.u = U(X); P = s.poly(s.u); h = geo(X); s.W = []; R = np.empty_like(Y); L = np.eye(len(s.T))*1e-3
        for j in range(len(PH)): Q = np.c_[P, P[:, :s.G]*h[:, j:j+1]] if (h[:, j] > 0).sum() > 40 else P; rg = np.diag(np.r_[np.full(P.shape[1], 1e-4), np.full(Q.shape[1]-P.shape[1], 1e-4)]); w = np.linalg.solve(Q.T@Q+rg*len(X)/100, Q.T@Y[:, j]); s.W.append(w); R[:, j] = Y[:, j]-Q@w
        s.l = np.array([2.5, 1.2, 1.2, 3., 1., 5., 4.]); s.sd = np.maximum(R.std(0), 1e-6); K = s.k(s.u, s.u); s.al = np.linalg.solve(K+np.eye(len(X))*max((noise/s.sd.mean())**2, 1e-3), R)
    def poly(s, u):
        d = {(): np.ones(len(u))}
        for t in s.T:
            if t: d[t] = d[t[:-1]]*u[:, t[-1]]
        return np.array([d[t] for t in s.T]).T
    def k(s, a, b): a, b = a/s.l, b/s.l; r = np.sqrt(np.maximum((a*a).sum(1)[:, None]+(b*b).sum(1)[None]-2*a@b.T, 0))*3**.5; return (1+r)*np.exp(-r)
    def __call__(s, x):
        u = U(x); P = s.poly(u); h = geo(x); o = s.k(u, s.u)@s.al
        for j, w in enumerate(s.W): o[:, j] += P@w[:P.shape[1]]+(0 if len(w) == P.shape[1] else (P[:, :s.G]@w[P.shape[1]:])*h[:, j])
        return o
if __name__ == "__main__":
    X, Y, _ = load(); n = len(X); r = np.random.default_rng(0).permutation(n); te, tr = r[:n//6], r[n//6:]; np.set_printoptions(precision=1, suppress=True, linewidth=220)
    for deg, gd in ((2, 1), (2, 2), (3, 2), (3, 3)):
        E = Emu(X[tr], Y[tr], deg, gd); d = 1e3*(E(X[te])-Y[te]); print("%d curves, degrees %d/%d: held-out rms %.2f mmag, median |error| %.2f; by phase" % (n, deg, gd, d.std(), np.median(np.abs(d))), d.std(0)); i = X[te, 4]
        if gd == 2: [print("   tilt %d-%d: rms %.2f, worst %.1f mmag (%d curves)" % (a, b, d[q].std(), np.abs(d[q]).max(), q.sum())) for a, b in ((74, 78), (78, 82), (82, 86), (86, 90)) for q in [(i >= a) & (i < b)]]

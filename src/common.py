"""Shared constants, loaders and models. Times are BTJD = BJD(TDB) - 2457000 unless said otherwise."""
import os, sys, json, numpy as np
sys.stdout.reconfigure(line_buffering=True)
SRC = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(SRC, "..")); DATA = os.path.join(ROOT, "data"); OUT = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
for d in (OUT, FIG): os.makedirs(d, exist_ok=True)
P0, T0 = 1.234931, 3676.93790          # reference clock (days, BTJD of a primary eclipse)
AU_S = 499.004784                      # light time for 1 au, s
SEC = (6, 33, 87, 111); CAD = {6: 1800., 33: 600., 87: 200., 111: 200.}; K = 25
def table(name): return np.genfromtxt(os.path.join(DATA, name), delimiter=",", names=True, dtype=None, encoding=None)
def put(name, d): json.dump(d, open(os.path.join(OUT, name+".json"), "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
def get(name): return json.load(open(os.path.join(OUT, name+".json")))
year = lambda btjd: 2000+(np.asarray(btjd)+2457000-2451544.5)/365.25
def tess(s):
    """Raw aperture flux, each half of the sector divided by its own 80th percentile."""
    d = table(f"tess_s{s}.csv"); t, f = d["btjd_tdb"], d["flux_e_per_s"].copy(); assert t.max() < 4384.0
    late = np.arange(len(t)) > np.argmax(np.diff(t))
    for h in (late, ~late): f[h] /= np.percentile(f[h], 80)
    return t, f
def design(ph, cad=0., n=K):
    k = np.arange(1, n+1); a = 2*np.pi*np.outer(ph, k); w = np.sinc(k*cad/86400/P0); return np.c_[np.ones(len(ph)), np.cos(a)*w, np.sin(a)*w]
def robust(A, y, clip=4., it=5):
    w = np.ones(len(y), bool)
    for _ in range(it): c = np.linalg.lstsq(A[w], y[w], rcond=None)[0]; r = y-A@c; w = np.abs(r) < clip*1.4826*np.median(np.abs(r[w]))
    return c, r, w
def kepler(M, e):
    E = M+e*np.sin(M)
    for _ in range(9 if e < .6 else 40): E = E-(E-e*np.sin(E)-M)/(1-e*np.cos(E))
    return E
_X = np.linspace(0, 1, 721)
def delay(t, P2, A, h, k, tp, cosI=None, g=None, mr=.33):
    """delay_exact interpolated from 721 orbital phases (checked in timing.py)."""
    x = (np.asarray(t)/P2-tp) % 1; y = delay_exact((_X+tp)*P2-np.r_[np.zeros(720), 1e-7], P2, A, h, k, tp, cosI, g, mr); return np.interp(x, _X, y)
def delay_exact(t, P2, A, h, k, tp, cosI=None, g=None, mr=.33):
    """Light-travel delay (s) of the pair, A = a_pair sin(i2)/c; h, k = sqrt(e) cos, sin(omega); tp in units of P2. With cosI, g: plus the outer star's direct pull (Borkovits et al. 2015, quadrupole, circular inner orbit)."""
    e = min(h*h+k*k, .9); om = np.arctan2(k, h); l = 2*np.pi*((np.asarray(t)/P2-tp) % 1); E = kepler(l, e); y = A*((np.cos(E)-e)*np.sin(om)+np.sqrt(1-e*e)*np.sin(E)*np.cos(om))
    if cosI is None: return y
    v = np.arctan2(np.sqrt(1-e*e)*np.sin(E), np.cos(E)-e); M = (v-l+np.pi) % (2*np.pi)-np.pi+e*np.sin(v); S = np.sin(2*v+2*g)+e*np.sin(v+2*g)+e/3*np.sin(3*v+2*g)
    return y+1.5/(2*np.pi)*mr*P0**2/P2*(1-e*e)**-1.5*((cosI**2-1/3)*M+.5*(1-cosI**2)*S)*86400

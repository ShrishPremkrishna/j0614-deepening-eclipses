"""Eclipse times and the 220-day cycle. (1) one mid-time per TESS eclipse; (2) timing information in every ground-survey point through the slope of its own light curve; (3) joint fit and sampling of three timing models.
Writes results/timing.json, eclipse_times.csv, timing_chain.npz."""
import sys, numpy as np, emcee; from multiprocessing import Pool; from scipy.optimize import least_squares; from common import *
rng = np.random.default_rng(1)
RIP = 1.416                                                     # cycles/day, the unexplained ripple; removed before timing
def sector_fit(t, f, s, slope):
    ph = (t-T0-slope(t)/86400)/P0; tt = t-t.mean(); rip = np.c_[tuple(q(2*np.pi*n*RIP*tt) for n in (1, 2) for q in (np.cos, np.sin))]
    A = np.c_[design(ph, CAD[s], 25 if s != 6 else 15), rip]; c, r, w = robust(A, f); return c, rip@c[-4:], r, w
def eclipse_times():
    t, f = tess(87); sl = lambda x: 0*x
    for _ in range(4):                                          # template from S87 with its own drift taken out
        c, rip, _, _ = sector_fit(t, f, 87, sl); tpl = c[:51]; r = measure(t, f-rip, 87, tpl); p = np.polyfit(r[:, 1], r[:, 2], 1); sl = lambda x, p=p: np.polyval(p, x)-np.polyval(p, T0)*0
    # put the template's own zero at the bottom of the primary eclipse
    x = np.linspace(-.03, .03, 601); y = design(x)@tpl; z = np.polyfit(x, y, 4); x0 = x[np.argmin(np.polyval(z, x))]; out = []
    for s in SEC:
        t, f = tess(s); sl = lambda x: 0*x
        for _ in range(3): _, rip, _, _ = sector_fit(t, f, s, sl); r = measure(t, f-rip, s, tpl); p = np.polyfit(r[:, 1], r[:, 2], 1); sl = lambda x, p=p: np.polyval(p, x)
        r[:, 2] += x0*P0*86400; out.append(np.c_[np.full(len(r), s), r])
    return np.vstack(out), tpl, x0
def measure(t, f, s, tpl, hw=.14):
    cad = CAD[s]; out = []
    for kind, pc in ((0, 0.), (1, .5)):
        for e in np.unique(np.round((t-T0)/P0-pc)):
            m = T0+(e+pc)*P0; q = np.abs(t-m) < hw*P0
            if q.sum() < .80*2*hw*P0*86400/cad or (t[q] < m-.07*P0).sum() < 2 or (t[q] > m+.07*P0).sum() < 2: continue
            x = t[q]-m; fun = lambda p: f[q]-(p[1]+p[2]*x)*(1+p[3]*(design((t[q]-T0-p[0])/P0, cad)@tpl-1))
            o = least_squares(fun, [0, 1, 0, 1], x_scale=[1e-3, 1, .01, 1]); C = np.linalg.inv(o.jac.T@o.jac)*np.sum(o.fun**2)/(q.sum()-4)
            if abs(o.x[0]*86400) < 400: out.append((kind, m, o.x[0]*86400, C[0, 0]**.5*86400, o.x[3], C[3, 3]**.5))
    return np.array(out)
def survey(n, tau):
    """Per point: residual / slope -> a noisy O-C value. Returned binned in 2-day bins as (t, O-C, weight)."""
    d = table(n+".csv"); t, F, g = d["btjd"], d["flux_rel"], d["group"]; k = 14 if n != "ASAS3" else 8; ph = (t-T0-tau(t)/86400)/P0; H = design(ph, 0, k); G = {s: g == s for s in np.unique(g)}; a = np.ones(len(t)); z = np.ones(len(t)); w = np.ones(len(t), bool)
    for _ in range(8):
        c = np.linalg.lstsq(H[w], ((F/a-1)/z+1)[w], rcond=None)[0]; m = H@c; r = np.zeros(len(t)); sg = np.zeros(len(t))
        for q in G.values(): A = np.c_[np.ones(q.sum()), m[q]-1]; u = np.linalg.lstsq(A[w[q]], F[q][w[q]], rcond=None)[0]; a[q] = u[0]; z[q] = u[1]/u[0]; r[q] = F[q]-A@u; sg[q] = max(1.4826*np.median(np.abs(r[q])), .005)
        w = np.abs(r) < 4*sg
    kk = np.arange(1, k+1); an = 2*np.pi*np.outer(ph, kk); dF = -(np.c_[-np.sin(an)*kk, np.cos(an)*kk]@c[1:])*2*np.pi/P0*a*z/86400; W = (dF/sg)**2; V = r*dF/sg**2
    b = np.floor(t/2).astype(int); ub, i = np.unique(b[w], return_inverse=True); SW = np.bincount(i, W[w]); ST = np.bincount(i, (W*t)[w])/SW; return ST, np.bincount(i, V[w])/SW+tau(ST), SW, np.sum((r/sg)[w]**2)/w.sum(), int(w.sum())
NAMES = ("ASAS3", "KELT", "KELTw", "SNV", "SNg"); IDX = {"circ": [0, 1, 4], "ecc": [0, 1, 2, 3, 4], "circ+dyn": [0, 1, 4, 5, 6]}
class Joint:
    def __init__(s, T, ecl, only=None, linear=True):
        s.sv = {n: survey(n, T) for n in NAMES}; t, y, w, lab = [ecl[:, 2]], [ecl[:, 3]], [1/(ecl[:, 4]**2+np.where(ecl[:, 1] == 0, s.floor(ecl, 0), s.floor(ecl, 1))**2)], [np.full(len(ecl), -1)]
        for i, n in enumerate(NAMES): q = s.sv[n]; t.append(q[0]); y.append(q[1]); w.append(q[2]/max(q[3], 1)); lab.append(np.full(len(q[0]), i))
        s.t, s.y, s.w, s.lab = map(np.concatenate, (t, y, w, lab)); k = np.ones(len(s.t), bool) if only is None else np.isin(s.lab, only); s.t, s.y, s.w, s.lab = s.t[k], s.y[k], s.w[k], s.lab[k]
        s.use = [i for i in range(len(NAMES)) if (s.lab == i).any() and (s.lab == -1).any()]; z = (s.t-1500)/1000; c = [np.ones(len(z)), z]+([] if linear else [z*z])+[(s.lab == i)*1. for i in s.use]; s.B = np.array(c).T*np.sqrt(s.w)[:, None]; pr = np.zeros((len(s.use), s.B.shape[1]))
        for j in range(len(s.use)): pr[j, -len(s.use)+j] = 1/120.     # clock offsets are free within 120 s
        s.Bp = np.vstack([s.B, pr]); s.Q = np.linalg.qr(s.Bp)[0]; s.yp = np.r_[s.y*np.sqrt(s.w), np.zeros(len(s.use))]
    @staticmethod
    def floor(e, k):
        num = den = 0                                              # extra scatter of single eclipses about a straight line in each sector, beyond the formal errors (sector 6 is too coarse to tell)
        for x in (33, 87, 111):
            z = e[(e[:, 0] == x) & (e[:, 1] == k)]
            if len(z) > 3: r = z[:, 3]-np.polyval(np.polyfit(z[:, 2], z[:, 3], 1), z[:, 2]); num += np.sum(r**2)-(len(z)-2)*np.mean(z[:, 4]**2); den += len(z)-2
        return np.sqrt(max(num/den, 1.))
    def res(s, p): d = s.yp.copy(); d[:len(s.t)] -= delay(s.t, *p)*np.sqrt(s.w) if len(p) else 0; return d-s.Q@(s.Q.T@d)
    def lin(s, p): d = s.yp.copy(); d[:len(s.t)] -= delay(s.t, *p)*np.sqrt(s.w); return np.linalg.lstsq(s.Bp, d, rcond=None)[0]
    def full(s, m, q): p = np.zeros(7); p[IDX[m]] = q; return p if "dyn" in m else p[:5]
    def best(s, m):
        lo, hi = np.array([[200, 0, -.94, -.94, -2, 0, -4], [245, 500, .94, .94, 3, 1, 7]])[:, IDX[m]]; st = {"circ": [[220.5, 160, x] for x in (.1, .43, .76)], "ecc": [[220.5, 165, a, b, x] for x in (.1, .43, .76) for a, b in ((.3, .3), (-.3, -.3), (.1, .45))], "circ+dyn": [[220.5, 160, x, ci, g] for x in (.03, .06, .36) for ci in (.3, .8) for g in (-.7, .8, 2.4)]}[m]
        o = min((least_squares(lambda q: s.res(s.full(m, q)), x0, x_scale=np.array([1, 20, .2, .2, .1, .3, .5])[IDX[m]], bounds=(lo, hi)) for x0 in st), key=lambda o: o.cost); return 2*o.cost, o.x
def share(j, k): global J, NP; J, NP = j, k
def sample(m):
    """best fit and a seeded chain for one timing model"""
    seed = 10+list(IDX).index(m); rng = np.random.default_rng(seed); c, q = J.best(m); s2 = max(1., c/(NP-len(q)-6)); g0 = q[-1]
    def lp(q):
        p = J.full(m, q)
        if not (200 < p[0] < 245 and 0 < p[1] < 500 and p[2]**2+p[3]**2 < .85 and -1 < p[4] < 2): return -np.inf
        if len(p) > 5 and not (0 <= p[5] <= 1 and abs(p[6]-g0) < np.pi/2): return -np.inf
        return -.5*np.sum(J.res(p)**2)/s2
    x = q+rng.normal(size=(40, len(q)))*np.array([.15, 5, .04, .04, .01, .08, .15])[IDX[m]]
    if "dyn" in m: x[:, 3] = np.clip(x[:, 3], .02, .98)
    S = emcee.EnsembleSampler(40, len(q), lp, moves=[(emcee.moves.DEMove(), .7), (emcee.moves.StretchMove(), .3)]); S.random_state = np.random.RandomState(seed).get_state(); ns = 4000 if m != "circ" else 1500; S.run_mcmc(x, ns); a = float(np.max(S.get_autocorr_time(quiet=True))); f = S.get_chain(discard=ns//4, thin=10, flat=True)
    d = np.array([np.r_[J.full(m, z), np.zeros(7-len(J.full(m, z)))] for z in f[rng.integers(0, len(f), 4000)]]); return m, dict(chi2=c, best=q, scale=s2, bic=c/s2+len(q)*np.log(NP), autocorr=a, n_over_tau=ns*.75/a, q16_50_84=np.percentile(f, [16, 50, 84], axis=0)), d, J.lin(J.full(m, q))
if __name__ == "__main__":
    q = (220.5, 170, .4, .3, .2, .5, 1.); x = np.arange(-5000, 6000, .37); print("interpolated minus exact delay, max %.4f s" % np.abs(delay(x, *q)-delay_exact(x, *q)).max())
    ecl, tpl, x0 = eclipse_times(); np.savetxt(OUT+"/eclipse_times.csv", ecl, fmt=["%d", "%d", "%.5f", "%.2f", "%.2f", "%.4f", "%.4f"], delimiter=",", header="sector,kind(0=primary),btjd_reference,oc_s,err_s,depth_scale,depth_err", comments=""); np.save(OUT+"/template.npy", np.r_[tpl, x0])
    R = {"n_tess": len(ecl)}
    for s in SEC:
        for k, n in ((0, "pri"), (1, "sec")):
            z = ecl[(ecl[:, 0] == s) & (ecl[:, 1] == k)]; x = z[:, 2]-z[:, 2].mean(); fl = max(Joint.floor(ecl, k), 1); w = 1/(z[:, 4]**2+fl**2); A = np.c_[np.ones(len(x)), x]; C = np.linalg.inv(A.T@(A*w[:, None])); b = C@(A.T@(w*z[:, 3])); d = z[:, 5]; R[f"s{s}_{n}"] = dict(n=len(z), t=z[:, 2].mean(), oc=b[0], oc_e=C[0, 0]**.5, drift=b[1], drift_e=C[1, 1]**.5, scatter=np.std(z[:, 3]-A@b, ddof=2), depth=np.median(d), depth_e=np.std(d, ddof=1)/len(d)**.5)
            print(s, n, {a: round(float(v), 4) for a, v in R[f"s{s}_{n}"].items()})
    R["floor_pri"], R["floor_sec"] = Joint.floor(ecl, 0), Joint.floor(ecl, 1); tau = lambda t: 0*np.asarray(t)
    for it in range(3):                                            # surveys re-folded on the current best clock
        J = Joint(tau, ecl); c, q = J.best("circ"); p = J.full("circ", q); l = J.lin(p); tau = lambda t, p=p, l=l: delay(t, *p)+l[0]+l[1]*(np.asarray(t)-1500)/1000
        print("iteration", it, "chi2 %.1f" % c, np.round(q, 3), "offsets", np.round(l[2:], 0))
    J = Joint(tau, ecl); n = len(J.t); R.update(n_points=n, n_survey={k: v[4] for k, v in J.sv.items()}, chi2_none=float(np.sum(J.res([])**2))); r0 = Joint(tau, ecl, linear=False); R["chi2_none_quad"] = float(np.sum(r0.res([])**2)); R["chi2_circ_quad"] = r0.best("circ")[0]
    ch = {}
    with Pool(3, initializer=share, initargs=(J, n)) as pool:
        for m, r, c, l in pool.map(sample, list(IDX)): R[m] = r; ch[m] = c; ch["lin_"+m] = l; print(m, "chi2 %.1f scale %.3f tau %.0f" % (r["chi2"], r["scale"], r["autocorr"]), np.round(r["q16_50_84"], 3).tolist())
    ch["cov"] = np.linalg.inv(J.Bp.T@J.Bp); np.savez(OUT+"/timing_chain.npz", **ch); np.savez(OUT+"/timing_points.npz", t=J.t, y=J.y, w=J.w, lab=J.lab)
    mix = np.vstack([ch[m] for m in IDX]); fm = (mix[:, 1]/AU_S)**3/(mix[:, 0]/365.25)**2; e = ch["ecc"][:, 2]**2+ch["ecc"][:, 3]**2
    R["mix"] = dict(P2=np.percentile(mix[:, 0], [2.5, 16, 50, 84, 97.5]), A=np.percentile(mix[:, 1], [2.5, 16, 50, 84, 97.5]), fm=np.percentile(fm, [2.5, 16, 50, 84, 97.5]), e=np.percentile(e, [2.5, 16, 50, 84, 97.5]))
    # each data set alone, at the joint period: phase and size; and how special that period is to it
    per = np.exp(np.linspace(np.log(40), np.log(900), 1500)); P2 = R["mix"]["P2"][2]; R["alone"] = {}; pg = {"P": per}
    for i, n in ((0, "ASAS-3"), (1, "KELT east"), (2, "KELT west"), (3, "ASAS-SN V"), (4, "ASAS-SN g"), (-1, "TESS")):
        q = Joint(tau, ecl, only=[i]); w = np.sqrt(q.w); B = np.c_[np.ones(len(w)), q.t-q.t.mean()]*w[:, None]
        def drop(P): A = np.c_[B, np.sin(2*np.pi*q.t/P)*w, np.cos(2*np.pi*q.t/P)*w]; c = np.linalg.lstsq(A, q.y*w, rcond=None)[0]; C = np.linalg.pinv(A.T@A); return np.sum((q.y*w-A@c)**2), c, C
        b0 = np.sum((q.y*w-B@np.linalg.lstsq(B, q.y*w, rcond=None)[0])**2); c2, c, C = drop(P2); a = np.hypot(c[2], c[3]); ea = np.sqrt((c[2]**2*C[2, 2]+c[3]**2*C[3, 3])/a**2); ep = np.degrees(np.sqrt((c[3]**2*C[2, 2]+c[2]**2*C[3, 3])/a**4)); ds = np.array([b0-drop(P)[0] for P in per]); far = np.abs(np.log(per/P2)) > .06; pg[n] = ds
        R["alone"][n] = dict(amp=a, amp_e=ea, phase=np.degrees(np.arctan2(c[3], c[2])), phase_e=ep, dchi2=b0-c2, best_P=float(per[ds.argmax()]), best_other=ds[far].max(), share=np.mean(ds[far] >= b0-c2)); print(n, {k: round(float(v), 3) for k, v in R["alone"][n].items()})
    np.savez(OUT+"/periodograms.npz", **pg); put("timing", R); print({k: np.round(v, 4).tolist() for k, v in R["mix"].items()}, "none", R["chi2_none"], R["chi2_none_quad"], R["chi2_circ_quad"])

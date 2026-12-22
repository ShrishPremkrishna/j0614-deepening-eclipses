"""European plates (APPLAUSE DR4), scored by the rules in PLATES_PLAN.md, which were written before any magnitude was looked at.
  freeze: read the replies saved by get_plates.py in raw/plates -> data/plates_eu.csv, data/plates_eu_comp.csv     (no argument): score -> results/plates_eu.json"""
import sys, os, glob, numpy as np; from collections import defaultdict; from common import *
def freeze():
    from votab import read; from astropy.coordinates import SkyCoord, EarthLocation, get_body_barycentric; from astropy.time import Time; import astropy.units as u
    RAW = os.path.join(ROOT, "raw", "plates"); ex = defaultdict(list)
    for x in read(RAW+"/ap_exp.xml"): ex[x["plate_id"]].append(x)
    star = SkyCoord(93.55372*u.deg, 7.47814*u.deg).cartesian.xyz.value; fl = lambda s: float(s) if s else np.nan; out = open(DATA+"/plates_eu.csv", "w"); out.write("plate,scan,solution,archive,bjd_tdb,n_exp,exptime_s,natmag,natmag_err,range_flags,calib_flags\n"); n = 0
    for x in read(RAW+"/ap_target.xml"):
        E = ex[x["plate_id"]]; j = [fl(e["jd_mid"]) for e in E if e["jd_mid"]]
        if not j or min(j) < 2.4e6: continue
        t = Time(np.mean(j), format="jd", scale="utc"); r = get_body_barycentric("earth", t).xyz.to(u.lightsecond).value; b = t.tdb.jd+(r@star)/86400
        out.write(f'{x["plate_id"]},{x["scan_id"]},{x["solution_num"]},{x["archive_id"]},{b:.5f},{len(E)},{E[0]["exptime"] or "nan"},{x["natmag"] or "nan"},{x["natmag_error"] or "nan"},{x["phot_range_flags"]},{x["phot_calib_flags"]}\n'); n += 1
    out.close(); c = open(DATA+"/plates_eu_comp.csv", "w"); c.write("plate,scan,solution,star,natmag,bp_rp,range_flags\n"); m = 0
    for p in sorted(glob.glob(RAW+"/apc/*.xml")):
        for x in read(p):
            if x["gaiaedr3_id"] and x["natmag"]: c.write(f'{x["plate_id"]},{x["scan_id"]},{x["solution_num"]},g{x["gaiaedr3_id"]},{fl(x["natmag"]):.3f},{fl(x["gaiaedr3_bp_rp"]):.3f},{x["phot_range_flags"]}\n'); m += 1
    print("target rows", n, "comparison rows", m)
TGT = "g3325184060186731392"; BLOCK = {"I": (1929, 1940), "II": (1949, 1954), "III": (1961, 1967)}
def main():
    T = table("plates_eu.csv"); C = table("plates_eu_comp.csv"); tg = {}
    ok = T["range_flags"] == 0; ok &= np.isfinite(T["natmag"]) & np.isfinite(T["exptime_s"]) & (T["exptime_s"] > 0); key = lambda d, i: (int(d["plate"][i]), int(d["scan"][i]), int(d["solution"][i])); info = {}
    for i in np.flatnonzero(ok): tg[key(T, i)] = T["natmag"][i]; info[int(T["plate"][i])] = (int(T["archive"][i]), T["bjd_tdb"][i], T["exptime_s"][i], int(T["n_exp"][i]))
    st = defaultdict(dict)
    for i in range(len(C)):
        k = key(C, i)
        if k in tg and C["range_flags"][i] == 0: st[C["star"][i]][k] = C["natmag"][i]
    st[TGT] = tg; res = {}
    for arc in sorted({v[0] for v in info.values()}):
        ks = [k for k in tg if info[k[0]][0] == arc]; med = np.median([tg[k] for k in ks]); np_ = len(ks); comp = {s: d for s, d in st.items() if s != TGT and sum(k in d for k in ks) >= .6*np_ and abs(np.median([d[k] for k in ks if k in d])-med) < .8}
        if np_ < 5: print("archive", arc, "only", np_, "rows: listed, not used"); continue
        cm = {s: np.median([d[k] for k in ks if k in d]) for s, d in comp.items()}
        def corrected(s):
            d = st[s]; o = defaultdict(list)
            for k in ks:
                z = [comp[c][k]-cm[c] for c in comp if c != s and k in comp[c]]
                if k in d and len(z) >= 8: o[k[0]].append(d[k]-np.median(z))
            p = {a: np.mean(b) for a, b in o.items()}; m0 = np.median(list(p.values())) if p else 0; return {a: b-m0 for a, b in p.items()}
        res[arc] = dict(target=corrected(TGT), comp={s: corrected(s) for s in comp}); print("archive", arc, "rows", np_, "comparison stars", len(comp), "plates kept", len(res[arc]["target"]))
    tplz = np.load(OUT+"/template.npy"); tpl, x0 = tplz[:-1], tplz[-1]; q = design([.25+x0], 0)@tpl
    def rows(get):
        r = []
        for arc, d in res.items():
            p = get(d); v = np.array(list(p.values()))
            if len(v) < 4: continue
            sg = 1.4826*np.median(np.abs(v-np.median(v)))
            for a, m in p.items():
                if m < -4*sg: continue
                t = info[a][1]; ph = ((t-2457000-T0)/P0+.5) % 1-.5; r.append((2000+(t-2451545)/365.25, ph, 10**(-.4*m), info[a][2]*(1 if arc != 105 else 1), arc))
        return np.array(r)
    def score(r, lo, hi):
        b = (r[:, 0] >= lo) & (r[:, 0] < hi); a = np.abs(r[:, 1]); core, out = b & (a < .035), b & (a > .1) & (a < .4)
        if core.sum() < 1 or out.sum() < 4: return None
        o, c = r[out, 2], r[core, 2]; D = 1-c.mean()/o.mean(); s = o.std(ddof=1)/o.mean(); e = s*np.sqrt(1/core.sum()+1/out.sum()); mod = [1-float(np.mean(design(p+np.linspace(-.5, .5, 9)*x/86400/P0+x0, 0)@tpl)/q[0]) for p, x in r[core][:, [1, 3]]]; return dict(n_core=int(core.sum()), n_out=int(out.sum()), D=D, err=e, scatter=s, D_today=1.1*float(np.mean(mod)))
    r = rows(lambda d: d["target"]); np.savetxt(OUT+"/plates_eu_points.csv", r, fmt="%.4f", delimiter=",", header="year,phase,flux,exptime_s,archive", comments=""); out = {}
    for n, (lo, hi) in list(BLOCK.items())+[("all", (1929, 1967))]:
        s = score(r, lo, hi)
        if s is None: print(n, "not scorable"); continue
        s["ratio"], s["ratio_e"] = s["D"]/s["D_today"], s["err"]/s["D_today"]; b = (r[:, 0] >= lo) & (r[:, 0] < hi) & ((np.abs(r[:, 1]) < .035) | ((np.abs(r[:, 1]) > .1) & (np.abs(r[:, 1]) < .4))); f = r[b, 2]; rng = np.random.default_rng(0); D = []
        for _ in range(20000): g = rng.permutation(f); D.append(1-g[:s["n_core"]].mean()/g[s["n_core"]:].mean())
        s["perm_p"] = float(np.mean(np.array(D) >= s["D"])); cs = []
        for k in sorted({c for d in res.values() for c in d["comp"]}):
            z = rows(lambda d: d["comp"].get(k, {})); z = score(z, lo, hi) if len(z) else None
            if z and z["n_core"] >= .6*s["n_core"]: cs.append(z["D"])
        s.update(n_controls=len(cs), control_sd=np.std(cs) if len(cs) > 2 else np.nan, control_ge=float(np.mean(np.array(cs) >= s["D"])) if cs else np.nan); out[n] = s; print(n, {a: round(float(v), 3) for a, v in s.items()})
    put("plates_eu", out)
if __name__ == "__main__": freeze() if "freeze" in sys.argv else main()

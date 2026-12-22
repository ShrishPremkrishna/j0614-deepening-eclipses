"""Fakes that ask one question: can 15% of uneclipsed light (what Gaia's second star gives) be read as 30%, or no light at all as 15%, when star 2 fills its lobe or the heating is not as modelled? -> truths2.npz"""
import sys, os, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from multiprocessing import Pool; from phlib import PH
LOW = [79.6, 80.1, 81.4, 82.3]; MID = [82.7, 83.05, 84.65, 85.5]; HIGH = [83.13, 83.43, 85.07, 85.94]
# name: q r1 r2 (None = 0.995 of the lobe) T2/T1 alb T1 l3 tilts, extras
C = {"lobe-filling q .34, no light": (.34, .325, None, .67, .6, 9000., 0., LOW, {}), "lobe-filling q .34, 15%": (.34, .312, None, .66, .7, 9000., .15, MID, {}), "lobe-filling q .22, 15%": (.22, .335, None, .66, .6, 9000., .15, MID, {}), "lobe-filling q .5, 30%": (.5, .286, None, .65, .9, 8700., .30, HIGH, {}),
     "lobe-filling q .34, 15%, gravity darkening .08": (.34, .312, None, .66, .7, 9000., .15, MID, {"g2": .08}), "lobe-filling q .34, 15%, warm face on cool star": (.34, .312, None, .66, .7, 9000., .15, MID, {"spot": ("secondary", 1.06, 40., 0.)}), "lobe-filling q .34, 15%, stream spot on hot star": (.34, .312, None, .66, .7, 9000., .15, MID, {"spot": ("primary", 1.10, 15., 40.)}),
     "detached q .75, 15%": (.75, .320, .272, .66, .6, 8600., .15, MID, {}), "detached q .75, 15%, warm face on cool star": (.75, .320, .272, .66, .6, 8600., .15, MID, {"spot": ("secondary", 1.06, 40., 0.)})}
def one(a):
    k, i = a; import phoebe; phoebe.progressbars_off(); from phmodel import bundle, lc, A0; q, r1, r2, tr, alb, T1, l3, tl, x = C[k]; b = bundle(PH, 1500, T1); b.set_value("irrad_frac_refl_bol", component="secondary", value=alb); b.set_value("irrad_frac_refl_bol", component="primary", value=1.); b.set_value("gravb_bol", component="secondary", value=x.get("g2", .32))
    if r2 is None: b.set_value("requiv", component="secondary", context="component", value=1.); b.set_value("q", component="binary", value=q); r2 = .995*b.get_value("requiv_max", component="secondary", context="component")/A0
    if "spot" in x: c, t, r, lon = x["spot"]; b.add_feature("spot", component=c, feature="s1", relteff=t, radius=r, colat=90., long=lon)
    return lc(b, r1, r2, tr, q, tl[i])
if __name__ == "__main__":
    J = [(k, i) for k in C for i in range(4)]
    with Pool(int(os.environ.get("NP", 7))) as p: Y = np.array(p.map(one, J, chunksize=1)).reshape(len(C), 4, -1)
    np.savez("truths2.npz", Y=Y, names=list(C), l3=[C[k][6] for k in C], tilt=[C[k][7] for k in C]); print(Y[:, :, 0].round(3), "\nDONE")

"""Validate Roche fits with PHOEBE. No data from outside roche_test."""

import os
import sys
from multiprocessing import Pool
import numpy as np
from roche_test import Test, points, algemu, PH, CAD, SEC, smear_spline


def initialize():
    global coarse, fine
    import phoebe

    phoebe.progressbars_off()
    from phmodel import bundle

    coarse = bundle(PH, 1500)
    fine = bundle(grid, 3500)
    for b in (coarse, fine):
        b.set_value("irrad_frac_refl_bol", component="primary", value=1.0)


grid = np.unique(np.round(np.r_[PH, np.linspace(0, 0.5, 101)], 10))


def direct(p, b):
    from phmodel import lc, A0

    q, r1, fill, tr, alb, T1, g2 = p[:7]
    b.set_value("requiv", component="secondary", context="component", value=1.0)
    b.set_value("q", component="binary", value=q)
    r2 = (
        fill
        * b.get_value("requiv_max", component="secondary", context="component")
        / A0
    )
    b.set_value("teff", component="primary", context="component", value=T1)
    b.set_value("gravb_bol", component="secondary", value=g2)
    b.set_value("irrad_frac_refl_bol", component="secondary", value=alb)
    return np.stack([lc(b, r1, r2, tr, q, i) for i in p[7:11]])


def report(key):
    star, L, mode, mask = key
    t = Test(star, L, mode, mask)
    rows = jobs[key]
    costs = [row[0] for row in rows]
    c, p = min(rows, key=lambda r: r[0])

    def score(p, curve):
        r = t.objective(p[None], curve[None])
        return np.sum(r * r)

    trials = []
    for j in range(int(os.getenv("ROUNDS", 3))):
        y = direct(p, coarse)
        cur = np.einsum("skj,sj->sk", t.smear, y)
        trials.append((score(p, cur), p, cur))
        if j + 1 < int(os.getenv("ROUNDS", 3)):
            delta = y - model(points(p[None]))
            p = t.fit(p, model, delta, nfev=16)[0]
    c0, p, cur = min(trials, key=lambda x: x[0])
    f = direct(p, fine)
    # Isolate mesh error from phase sampling and normalization.
    small = f[:, np.searchsorted(grid, np.round(PH, 10))]
    small /= small.max(1)[:, None]
    c1 = score(p, np.einsum("skj,sj->sk", t.smear, small))
    sm = np.stack([smear_spline(x, CAD[s], grid) @ y for x, s, y in zip(t.x, SEC, f)])
    c2 = score(p, sm)
    r, r0 = t.residual(p[None], sm[None])

    def rms(a):
        return np.sqrt(np.mean(a * a)) * 1000

    metrics = [
        c,
        max(costs),
        trials[0][0],
        c0,
        c1,
        c2,
        rms(sm - cur),
        rms(r[0][~t.outer]),
        rms(r[0][t.outer]),
        rms(r0[0][t.outer]),
        rms(r[0][t.outer & (t.x < 0.25)]),
        rms(r[0][t.outer & (t.x > 0.25)]),
    ]
    return (
        " ".join(map(str, key))
        + " "
        + " ".join(f"{v:.4f}" for v in metrics)
        + " "
        + " ".join(f"{v:.9g}" for v in p)
    )


if __name__ == "__main__":
    jobs = {}
    for line in open(sys.argv[1]).readlines()[1:]:
        s, l, m, b, k, c, n, *p = line.split()
        if s != "real" and m != "add":
            continue
        if float(l) not in map(float, os.getenv("LS", ".15 .20 .25 .30 .35").split()):
            continue
        if s != "real" and float(l) not in (0.15, 0.30, 0.35):
            continue
        jobs.setdefault((s, float(l), m, b), []).append((float(c), np.array(p, float)))
    model = algemu.Emu(*algemu.load())
    print(
        "star L mode mask best worst initial refined mesh dense delta inner outer rawOuter early late q r1 fill tr a2 T1 g2 i1 i2 i3 i4 d1 d2 d3 d4 c1 c2",
        flush=True,
    )
    with Pool(int(os.getenv("NP", 6)), initialize) as pool:
        for row in pool.imap(report, jobs, chunksize=1):
            print(row, flush=True)

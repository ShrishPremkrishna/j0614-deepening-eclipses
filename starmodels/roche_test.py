"""Does physics or the visibility of smooth corrections drive the extra light?
Roche library, free continuous q and filling, independent albedo and gravity
darkening on star 2, fixed atmosphere limb profiles. Only frozen inputs.
"""

import os
from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares
import algemu
from fit import PH, SEC, CAD, folded
from joint_tools import smear_spline

# q,r1,fill,T2/T1,a2,T1,g2, 4 tilts, 4 offsets, 2 cosines
lo = np.r_[
    0.21, 0.28, 0.90, 0.56, 0.30, 7600, 0.08, [77.0] * 4, [-0.04] * 4, [-0.06] * 2
]
hi = np.r_[
    0.74, 0.345, 0.9995, 0.70, 1.0, 10400, 0.40, [89.95] * 4, [0.04] * 4, [0.06] * 2
]
scale = np.r_[
    0.05, 0.01, 0.015, 0.015, 0.1, 300.0, 0.1, [0.5] * 4, [0.008] * 4, [0.006] * 2
]
seeds = [
    (0.31, 0.324, 0.992, 0.66, 0.55, 0.30),
    (0.47, 0.296, 0.98, 0.64, 0.95, 0.10),
    (0.67, 0.282, 0.915, 0.68, 0.7, 0.38),
    (0.40, 0.308, 0.94, 0.62, 0.4, 0.22),
]


def data(star):
    d = folded()
    if star != "real":
        key, k = map(int, star.split(":"))
        fake = np.load(f"truths{key}.npz")
        rng = np.random.default_rng(77 + k)
        for i, s in enumerate(SEC):
            x, y, err = d[s]
            L = fake["l3"][k] + rng.normal(0, 0.006)
            d[s] = x, (1 - L) * (smear_spline(x, CAD[s], PH) @ fake["Y"][k, i]) + L, err
    return d


def points(p):
    # same physical binary at each tilt
    return np.column_stack(
        [
            np.repeat(p[:, :4], 4, axis=0),
            p[:, 7:11].ravel(),
            np.repeat(p[:, 4:7], 4, axis=0),
        ]
    )


class Test:
    def __init__(self, star, light, mode, mask):
        self.star, self.light, self.mode, self.mask = star, light, mode, mask
        self.d = data(star)
        self.x, self.y, self.e = (np.stack(a) for a in zip(*self.d.values()))
        self.e = np.hypot(self.e, 0.0004)
        self.outer = (self.x > 0.115) & (self.x < 0.385)
        self.keep = {
            "all": np.ones_like(self.outer),
            "inner": ~self.outer,
            "wings": (self.x > 0.04) & (self.x < 0.46),
        }[mask]
        self.w = self.keep / self.e**2
        self.smear = np.array(
            [smear_spline(x, CAD[s], PH) for s, (x, y, e) in self.d.items()]
        )
        self.cos = np.array([np.cos(2 * k * np.pi * self.x) for k in (1, 2)])

    def residual(self, p, curves):
        # Scale on training phases only. Correct either combined flux (add)
        # or binary flux before dilution (binary). L refers to unperturbed maximum.
        L = (self.light + p[:, 11:15])[..., None]
        base = curves * (1 - L) + L
        harm = (p[:, 15:] @ self.cos.reshape(2, -1)).reshape(base.shape)
        if self.mode == "binary":
            harm = harm * curves * (1 - L) / (1 - self.light)
        elif self.mode == "none":
            harm = np.zeros_like(base)
        else:
            assert self.mode == "add"

        def normalized(m):
            return (
                self.y
                - m
                * ((self.y * self.w * m).sum(2) / (self.w * m * m).sum(2))[..., None]
            )

        return normalized(base + harm), normalized(base)

    def objective(self, p, curves):
        r, _ = self.residual(p, curves)
        return np.column_stack(
            [
                (p[:, 5] - 8500) / 600,
                p[:, 11:15] / 0.008,
                p[:, 15:] / 0.010,
                (r / self.e)[:, self.keep],
            ]
        )

    def fit(self, start, emulator, delta=0, nfev=50):
        def batch(p):
            c = emulator(points(p)).reshape(len(p), 4, -1) + delta
            return self.objective(p, np.einsum("skj,nsj->nsk", self.smear, c))

        def jac(x):
            h = np.where(x + scale * 0.001 > hi, -1, 1) * scale * 0.001
            r = batch(np.vstack([x, x + np.diag(h)]))
            return ((r[1:] - r[0]) / h[:, None]).T

        o = least_squares(
            lambda x: batch(x[None])[0],
            start,
            jac,
            bounds=(lo, hi),
            x_scale=scale,
            max_nfev=nfev,
            ftol=2e-6,
        )
        return o.x, 2 * o.cost, o.nfev


def run(job):
    star, L, mode, mask, k = job
    q, r, f, tr, a, g = seeds[k]
    start = np.r_[
        q,
        r,
        f,
        tr,
        a,
        8600,
        g,
        np.array([82.5, 83.0, 84.5, 85.4]) + 2 * (L - 0.2),
        np.zeros(6),
    ]
    test = Test(star, L, mode, mask)
    p, c, n = test.fit(start, model)
    return [star, L, mode, mask, k, c, n, *p]


if __name__ == "__main__":
    model = algemu.Emu(*algemu.load())
    ls = list(map(float, os.getenv("LS", ".15 .20 .25 .30 .35").split()))
    jobs = [
        (s, l, m, b, i)
        for s in os.getenv("STARS", "real 2:1 2:3 3:0 3:2").split()
        for m in os.getenv("MODES", "add binary none").split()
        for b in os.getenv("MASKS", "all inner").split()
        if s == "real" or (b == "all" and m != "none")
        for l in ls
        for i in range(int(os.getenv("STARTS", 4)))
    ]
    print(
        "star L mode mask k cost n q r1 fill tr a2 T1 g2 i1 i2 i3 i4 d1 d2 d3 d4 c1 c2",
        flush=True,
    )
    with Pool(int(os.getenv("NP", 6))) as pool:
        for row in pool.imap(run, jobs, chunksize=1):
            print(*row, flush=True)

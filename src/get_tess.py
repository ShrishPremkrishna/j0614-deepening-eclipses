"""TESS image cutouts -> data/tess_s*.csv. Usage: get_tess.py SECTOR FILE.fits   (cutout from https://mast.stsci.edu/tesscut, 13 x 13 pixels at RA 93.55372 Dec +7.47814)
Aperture 2.5 pixels, background from an annulus of 4.5-6.5 pixels. The cutout's own time correction is for the detector, not for the star, so it is removed and recomputed for the star (Earth's centre; TESS is within 1.3 s of it)."""
import sys, warnings, numpy as np; warnings.filterwarnings("ignore"); from common import *
from astropy.io import fits; from astropy.wcs import WCS; from astropy.time import Time; from astropy.coordinates import SkyCoord, get_body_barycentric; import astropy.units as u
s, p = int(sys.argv[1]), sys.argv[2]; h = fits.open(p); d = h[1].data; F = d["FLUX"].astype(float); t = d["TIME"].astype(float); tc = d["TIMECORR"].astype(float); ok = (d["QUALITY"] == 0) & np.isfinite(t) & (t > 0) & (np.nansum(F, (1, 2)) > 0); F, t = F[ok], (t-tc)[ok]
n = SkyCoord(93.55372*u.deg, 7.47814*u.deg).cartesian.xyz.value; t = t+(n@get_body_barycentric("earth", Time(t+2457000, format="jd", scale="tdb")).xyz.to(u.lightsecond).value)/86400
x, y = WCS(h[2].header).all_world2pix(93.55372, 7.47814, 0); Y, X = np.mgrid[:F.shape[1], :F.shape[2]]; r = np.hypot(X-x, Y-y); f = (F[:, r < 2.5]-np.nanpercentile(F[:, (r > 4.5) & (r < 6.5)], 25, axis=1)[:, None]).sum(1)
np.savetxt(DATA+f"/tess_s{s}.csv", np.c_[t, f], fmt=["%.7f", "%.3f"], delimiter=",", header="btjd_tdb,flux_e_per_s", comments=""); print(len(t), "points", t.min(), t.max())

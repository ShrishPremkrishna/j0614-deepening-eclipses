"""Exposure (and phase-bin) smearing with a cubic spline that is flat at phase 0 and 0.5, in place of straight lines between stored phases."""
import numpy as np; from scipy.interpolate import CubicSpline
def smear_spline(x, cad, PH, width=.005, k=11):
    spl = CubicSpline(PH, np.eye(len(PH)), bc_type="clamped"); w = cad/86400/1.234931; u = (np.arange(k)+.5)/k-.5; M = np.zeros((len(x), len(PH)))
    for a in u*w:
        for b in (u*width if width else [0.]): M += spl(np.abs((x+a+b+.5) % 1-.5))
    return M/(k*(k if width else 1))

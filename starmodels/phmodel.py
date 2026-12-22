"""PHOEBE light curve of the eclipsing pair: lc(params) at fixed phases, exposure-smeared. Lengths scaled to a (sma fixed): only shapes matter."""
import numpy as np, phoebe, logging, warnings
warnings.filterwarnings("ignore"); logging.getLogger("PHOEBE").setLevel(logging.CRITICAL); phoebe.interactive_checks_off() if hasattr(phoebe, "interactive_checks_off") else None
A0 = 6.7   # Rsun; pair of ~2.6 Msun. Radii are quoted as fractions of a.
def bundle(phs, ntri=1500, T1=7400.):
    b = phoebe.default_binary(); b["period@binary"] = 1.234931; b["sma@binary"] = A0; b["teff@primary"] = T1
    b.add_dataset("lc", compute_phases=phs, passband="TESS:T", dataset="tess"); b.set_value_all("ld_mode", "interp"); b.set_value_all("atm", "ck2004"); b.set_value_all("ntriangles", ntri); b.set_value("pblum_mode", "component-coupled"); b.set_value_all("irrad_method", "horvat"); b.set_value_all("gravb_bol", .32)
    b.set_value("gravb_bol", component="primary", value=1.); return b
def lc(b, r1, r2, tr, q, inc, l3=0.):
    b.set_value("q", component="binary", value=q); b.set_value("requiv", component="primary", context="component", value=r1*A0); b.set_value("requiv", component="secondary", context="component", value=r2*A0)
    b.set_value("teff", component="secondary", context="component", value=tr*b.get_value("teff", component="primary", context="component")); b.set_value("incl", component="binary", context="component", value=inc)
    b.run_compute(model="mod1", overwrite=True); f = b.get_value("fluxes", context="model"); return f*(1-l3)/np.max(f)+l3

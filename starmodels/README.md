# The star models behind the tilt

The tilt, its rate and the uneclipsed light rest on fits made with two light-curve codes. **Their results are shipped as finished files and `./run.sh` does not redo them.** `./run.sh fits` does, in about 6 minutes on 8 cores.

| Step | Command (in this folder) | Result |
|---|---|---|
| ellc fits, three sets of rules | `python ellcfit.py ellc_atm.npy real atm` (also `ours`, `free`) | `ellc_*.npy`, under a minute each |
| PHOEBE fits, first pass on a library of curves | `STARS=real MODES="add binary" MASKS=all python roche_test.py > starts.log` | seconds |
| PHOEBE fits, second pass with PHOEBE itself | `python roche_check.py starts.log > roche_direct.log` | about 4 minutes |
| the library: 1600 PHOEBE curves | `python algol.py algol.npz 1000 21`, then `LOWQ=1 python algol.py algol_lowq.npz 600 22` | many hours; other seeds give a different but equivalent library |

What we checked before this version: the `ours` and `free` ellc fits come back identical. The `atm` fit had used limb-darkening values we could not trace, so it was redone with the defaults in the code and replaced. All ten PHOEBE solutions for the real star were recomputed and agree with the shipped log to the last digit printed. The log also holds fits to artificial stars. `./run.sh fits` overwrites the log and leaves those out; nothing in the paper reads them.

`folded.npz` holds the four folded TESS curves used by every fit (sector 111: first half only). `truths2.npz` and the `heat_*.log` files feed the test on artificial stars (`./run.sh deep`).

**ellc** 1.9.1 comes from PyPI (`pip install ellc==1.9.1`) as source code only, so installing it needs a Fortran compiler. Ours was built with GNU Fortran 13.3. **PHOEBE** is version 2.5.4.

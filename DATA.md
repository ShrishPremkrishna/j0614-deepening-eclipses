# Where the data come from
Position: RA 93.55372, Dec +7.47814 (J2000). BTJD = BJD(TDB) − 2457000.

| File | Contents | Source | How to get it again |
|---|---|---|---|
| `tess_s6/33/87/111.csv` | our photometry from TESS images; sector 111 is its first half only | MAST, TESScut | download a 13×13 cutout, then `src/get_tess.py SECTOR FILE.fits` |
| `ASAS3.csv` | V magnitudes, grades A and B, 3-pixel aperture, times moved to TDB | ASAS-3 catalogue, 061413+0728.6 | asas3 light-curve page |
| `KELT.csv`, `KELTw.csv` | object KELT_S05_lc_021139_V01_east: its east file, and its west file KELT_S05_lc_020109_V01_west, raw light curves | NASA Exoplanet Archive, KELT | table `kelttimeseries`, or the bulk-download script for field S05; both files lie in the folder `KELT2/014/199/99`. The west file named 021139 belongs to another star |
| `SNV.csv`, `SNg.csv` | V and g, detections with error < 0.05 mag; g with the archive's quality number | ASAS-SN Sky Patrol | query the position; release 85548276addd484b was used |
| `SNg_level.csv` | median g brightness between eclipses, by camera and season | the same light curves | |
| `plates.csv` | 1619 blue magnitudes, 1889–1989, as relative flux | Harvard DASCH DR7, APASS calibration | DASCH light-curve service; cuts: no reject flag, local rms < 0.3 mag, limit > 12.3 mag, time good to 0.02 d |
| `plates_eu.csv`, `plates_eu_comp.csv` | the star and comparison stars on 92 plates | APPLAUSE DR4 (CC0) | `src/get_plates.py`, then `src/plates_eu.py freeze` |
| `neowise.csv` | 225 pairs of 3.4 and 4.6 µm fluxes, corrected with field stars | NEOWISE-R single exposures, IRSA | query within 3″; quality flags 0000, AA |
| `controls_plates.csv`, `controls_asas3.csv` | three known eclipsing binaries, same cuts as `plates.csv` | DASCH DR7 and ASAS-3 | the same services, by the names in the file |
| `gaia_visits.txt`, `gaia_control_stars.txt` | two-star fits to each Gaia DR4 epoch image, and the same fits to seven nearby stars | Gaia archive, DR4 source 3325184060189802880 | the epoch files are in `gaia/`; `cd gaia; python gaia_2d.py`. For the seven stars, `gaia_controls.py`, then `gaia_false_double.py` |
| `gaia_environment.csv` | the two stars in DR4's table `gaia_source_environment`, found by parent source 3325184060189803008 | Gaia archive | query that table |
| `gaia_neighbours.csv` | DR3 stars brighter than G = 18 within 60 arcsec | Gaia DR3 | VizieR I/355 |
| `tess_time_correction.csv` | cutout time correction minus the one for this star | our calculation | compare TIMECORR with `src/get_tess.py` |
| `mist_ms.csv` | main-sequence part of solar-composition tracks | MIST v1.2, no rotation | mist.science |
| `dwarfs.csv` | colours and sizes of dwarf stars | E. Mamajek's table, version 2022.04.16 | Pecaut & Mamajek (2013) and updates |
| `geometry_fits.csv`, `depth_vs_tilt.csv`, `model_curves.csv`, `known_answers*.csv` | our star-model results | `starmodels/` | `./run.sh fits` for the fits, `./run.sh deep` for the artificial stars |

## Terms
| Source | Terms as we understand them |
|---|---|
| APPLAUSE | CC0; please acknowledge, DOI 10.17876/plate/dr.4 |
| TESS, NEOWISE, KELT (NASA archives) | public; acknowledge as in the paper |
| Gaia | free to use with credit: ESA/Gaia/DPAC |
| ASAS-SN Sky Patrol | public; cite the papers and release named in the paper |
| ASAS-3, DASCH | public; cite as in the paper; no formal licence stated that we found |
| MIST tracks, Mamajek's dwarf table | small excerpts from mist.science and from E. Mamajek's page at the University of Rochester; no licence stated; cite Dotter (2016), Choi et al. (2016), Pecaut & Mamajek (2013) |

Fluxes from the ground surveys are divided by each camera's or season's own level. Please cite the original surveys, listed in the paper, if you use these tables.

# Where the data come from
Position: RA 93.55372, Dec +7.47814 (J2000). BTJD = BJD(TDB) − 2457000.

| File | Contents | Source | How to get it again |
|---|---|---|---|
| `tess_s6/33/87/111.csv` | our photometry from TESS images; sector 111 is its first half only | MAST, TESScut | download a 13×13 cutout, then `src/get_tess.py SECTOR FILE.fits` |
| `ASAS3.csv` | V magnitudes, grades A and B, 3-pixel aperture, times moved to TDB | ASAS-3 catalogue, 061413+0728.6 | asas3 light-curve page |
| `KELT.csv` | object KELT_S05_lc_021139, east file, raw light curve | NASA Exoplanet Archive | download the table; the west file is constant and not used |
| `SNV.csv`, `SNg.csv` | V and g, detections with error < 0.05 mag | ASAS-SN Sky Patrol | query the position; release 85548276addd484b was used |
| `SNg_level.csv` | median g brightness between eclipses, by camera and season | the same light curves | |
| `plates.csv` | 1619 blue magnitudes, 1889–1989, as relative flux | Harvard DASCH DR7, APASS calibration | DASCH light-curve service; cuts: no reject flag, local rms < 0.3 mag, limit > 12.3 mag, time good to 0.02 d |
| `plates_eu.csv`, `plates_eu_comp.csv` | the star and comparison stars on 92 plates | APPLAUSE DR4 (CC0) | `src/get_plates.py`, then `src/plates_eu.py freeze` |
| `neowise.csv` | 225 pairs of 3.4 and 4.6 µm fluxes, corrected with field stars | NEOWISE-R single exposures, IRSA | query within 3″; quality flags 0000, AA |
| `gaia_visits.txt`, `gaia_control_stars.txt` | two-star fits to each Gaia DR4 epoch image, and the same fits to seven nearby stars | Gaia archive, DR4 source 3325184060189802880 | DataLink product EPOCH_IMAGE |
| `mist_ms.csv` | main-sequence part of solar-composition tracks | MIST v1.2, no rotation | mist.science |
| `dwarfs.csv` | colours and sizes of dwarf stars | E. Mamajek's table, version 2022.04.16 | Pecaut & Mamajek (2013) and updates |
| `geometry_fits.csv`, `depth_vs_tilt.csv`, `model_curves.csv`, `known_answers*.csv` | our star-model results | `starmodels/` | `./run.sh deep` |

Fluxes from the ground surveys are divided by each camera's or season's own level. Please cite the original surveys, listed in the paper, if you use these tables.

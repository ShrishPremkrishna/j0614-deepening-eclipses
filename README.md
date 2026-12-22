# A bright star whose eclipses are deepening

**Shrish Premkrishna** · December 2026

[Read the paper](main.pdf) · [Eclipse times and depths, 2027–2030](results/ephemeris_2027_2030.csv) · [Objections and answers](OBJECTIONS.md) · [File checksums](SHA256SUMS)

ASAS J061413+0728.6 is a pair of stars in Orion, magnitude 10.65, that pass in front of each other every 1.2349 days. Today each main eclipse removes half the light. On Harvard photographs taken before 1955 there is nothing like that. The orbit of the pair is being tipped toward us, probably by a third star that circles it every 220 days.

| Claim | Standing |
|---|---|
| The eclipses are deepening, by about 1.2% of their depth per year | proven, by two instruments independently |
| Fading stray light is not the cause | proven for 2018–2025, by the changing shape of the light curve and the steady brightness between eclipses |
| The cause is a change of tilt | very likely; the only explanation we know that fits |
| They were much shallower before 1955 | very likely |
| Eclipse times run early and late on a 220-day cycle, because of a third star | likely; 222.2 days is not safely excluded |
| The third star does the tilting | likely |
| There were once no eclipses; when they will be deepest; all masses | unproven |

We found no spectrum of this star. A few over one season would settle the third star: the pair's mean velocity should swing by about ±17 km/s over 220 days.

We found no earlier report of the change, the timing cycle or the third star. The star was detected as variable in data from 2002 and has been a catalogued eclipsing binary since 2005, and a table posted by A. Zahorodnii in November 2026 already contains its deeper eclipses in TESS without remarking on them. The paper lists what was searched and what was not.

**AI agents did this work**, from choosing the star to writing the text, under the author's direction. Other AI agents tried to refute it. One of them reviewed a first version against data it fetched itself, and this version includes its corrections. **No human expert has reviewed it.**

## Repeat it
```sh
pip install -r requirements.txt      # Python 3.12
TECTONIC=/path/to/tectonic ./run.sh  # about 8 minutes on 8 cores
```
Check the download with `sha256sum -c SHA256SUMS`. This rebuilds every number, figure and the PDF from the tables in `data/`. It does not redo two earlier steps: the star-model fits, which are shipped as finished results (`./run.sh fits` redoes them and overwrites `starmodels/roche_direct.log`; see `starmodels/README.md`), and the making of the tables from archive files, which `DATA.md` describes. `./run.sh paper` redoes only the numbers, figures and PDF; it needs one full `./run.sh` first, because some intermediate files are not shipped. [DATA.md](DATA.md) says where each table comes from and how to fetch the originals. Sampling uses fixed seeds: two builds from clean copies gave identical numbers. Other package versions can change the last digit.

| Folder | Contents |
|---|---|
| `src/` | one script per step, in the order `run.sh` calls them |
| `starmodels/` | the light-curve fits with PHOEBE and ellc, their model library and their logs |
| `gaia/` | the two-star fits to Gaia's images, with the image files |
| `data/`, `results/` | inputs; every number, eclipse time and table the paper uses |
| `PLATES_PLAN.md` | rules for the European plates, written before any brightness was read (on our own account; nothing public proves the date) |
| `BLIND_TEST.md` | what we forecast for November–December 2026 and what happened, misses included; the dates rest on our own account |

## Licences
Paper and figures: [CC BY 4.0](LICENSE-PAPER.txt). Code: [MIT](LICENSE-CODE.txt). The tables in `data/` come from public archives and keep those archives' terms.

# European plates (APPLAUSE DR4): rules fixed before any brightness was looked at
Written on 22 December 2026. Unchanged since, except for this line.
**Why.** Harvard has only 32 usable plates of J0614 between 1954 and 1975, all after 1962. APPLAUSE DR4 has 104 measurements on 92 plates: Bamberg northern patrol 1931–1964 (archive 208), Bamberg southern stations 1964.8–1966.1 (206), Bonn and Hamburg AG 1929–30 and 1962–63 (105, 106), Hamburg 1918, 1938, 1978 (101, 110), Tartu 1949 (301). Only dates, phases, flags and quoted errors have been looked at.
**Known in advance.** Quoted errors are 0.12–0.5 mag. Exposures are mostly 30–60 min (0.017–0.034 cycle). Few plates fall in eclipse, so this can see a deep eclipse, not a shallow one.

1. Phase: BJD(TDB) 2460676.93790 + 1.234931 E, no fitting of phase. Plate mid-times are corrected to the barycentre. Use exposure mid-time; two-exposure plates (105) use the mean of both.
2. Magnitude: `natmag`, one value per plate (mean over scans and solutions). Zero point per plate from comparison stars on the same scan: Gaia BP-RP 0.0–0.9, `natmag` within 0.8 mag of the target's median in that archive, within 1.5 degrees, seen on at least 60% of that archive's plates. Subtract the median of (star − its own archive median). A plate needs at least 8 comparison stars.
3. Drop: no calibrated magnitude, no exposure time, `phot_range_flags` > 0. Keep everything else. A plate more than 4 robust sigma from its archive's median **on the bright side** is dropped; nothing is dropped for being faint.
4. Blocks: **I** 1929–1939, **II** 1949–1953, **III** 1961–1966. 1918 and 1978 are listed, not used.
5. Statistic: core = |phase| < 0.035; outside = 0.10 < |phase| < 0.40 and near-secondary points (|phase| > 0.46) left out. Deficit D = 1 − mean core flux / mean outside flux. Error from the scatter of the outside points divided by sqrt(n core), added to the error of the outside mean. Also from a permutation test: shuffle phases 20,000 times.
6. Compare with: (a) no eclipse; (b) today's eclipse: the TESS 2025 curve averaged over each plate's own exposure, times 1.1 for blue light. Report the ratio D/D_today with its error for each block.
7. Smooth variation as measured on Harvard plates (2–3% in cos) is not removed; it can fake D of about 0.04 at most, and I say so.
8. Controls: the same statistic for every comparison star at the target's phases, giving the false-alarm spread; and catalogued eclipsing binaries of similar brightness if any are on the plates.
9. Whatever comes out is reported. If block III gives D/D_today below 0.5 at 2 sigma, the present depth was not yet there in the 1960s. If the error is above 0.35, the block is called uninformative.

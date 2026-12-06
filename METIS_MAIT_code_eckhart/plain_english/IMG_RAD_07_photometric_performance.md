# IMG-RAD-07: Photometric performance

Scripts: `IMG_RAD_07_photometric_performance_SIM.py`, `IMG_RAD_07_photometric_performance_ANALYSIS.py`
(analysis stages in `modules/backbone_img_rad_07_phot.py`; the spectral-response
machinery is in `modules/rsrf_common.py`)

## The requirements

| ID | In words | Status |
|---|---|---|
| METIS-2883 | The calibration light is evenly spread over the field, within ±3% peak-to-valley | simulated + analysed |
| METIS-3300 | The flat-field brightness can be set to 15 levels, each known to 0.3%, and the illumination pattern stays the same (within 0.5%) at every level | simulated + analysed |
| METIS-3291 | The relative spectral response (RSRF) can be measured and corrected to 3% | simulated; analysis *characterises* it, but doesn't judge the 3% yet |
| METIS-2594 | Calibration flux levels cover those of science observations | stub |
| METIS-2595, METIS-3301 | Relative photometric accuracy, distortion | not simulated |

## What is a flat field?

A **flat** is a picture of an evenly lit field (WCU mask `open`). In practice, some
parts of the frame come out a little brighter than others. The flat records that
pattern, so it can be divided out of science images.

```
  a flat, with a ±3% pattern exaggerated:
   ┌────────────────────┐
   │░░░░▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓▓│     ░ 0.97 × mean
   │░░░▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓▓│     ▒ 1.00 × mean
   │░░▒▒▒▒▒▒▒▒▒▒▒▒▓▓▓▓▓▓│     ▓ 1.03 × mean
   └────────────────────┘
```

## What the SIM does

All injections are applied to the *signal*, i.e. the illuminated frame minus a dark.
A different, independent dark is stored as `BACKGROUND`, so the noise stays realistic.

**METIS-2883, homogeneity:**
- an evenly lit WCU flat;
- a smooth pattern (a tilt plus a bowl shape) is multiplied in, so that the largest
  deviation from the mean is the injected value (e.g. 2% for the pass case, 4% for
  the fail case).

**METIS-3300, flux steps:**
- the BB aperture stays fixed; the brightness is stepped by changing ND filter × DIT
  in 15 equal steps (1/15, 2/15, ..., 15/15 of the maximum);
- the maximum is set just below saturation;
- per case, two errors are injected:
  - a **flux error**: each step is off from its nominal level by ± the injected
    amount;
  - a **pattern change**: the illumination pattern drifts gradually from step to step.

```
  flux │                       ●  ← each step slightly off
       │                   ●       the straight line
       │               ●           (flux error)
       │           ●
       │       ●
       │   ●
       └──────────────────────── step 1 ... 15
```

**METIS-3291, spectral response (RSRF):**
- uses the long-slit spectroscopy modes (L, M, N), where each detector row is one
  wavelength;
- builds a reference spectral response from the measured spectrum, divided by:
  - a perfect black body,
  - times a "filter ripple" placeholder;
- per case, multiplies in an extra wiggle in wavelength of a known size (inside or
  outside 3%);
- writes the wavelength solution and the model spectra to an `RSRF` table in the
  file;
- FYI plot to `sim_plots/`.

## What the ANALYSIS does

Flats are measured on the background-subtracted frame, inside the illuminated area
(edges excluded). They are averaged over **square blocks** of pixels, so single-pixel
noise doesn't masquerade as a pattern.

**METIS-2883:**
- divide each block by the mean of all blocks;
- the largest deviation from 1 must stay within 3%, allowing for noise.

**METIS-3300:**
- **Number of steps:** there must be exactly 15 distinct, increasing exposure levels.
- **Flux knowledge:** for each step, flux ÷ exposure (ND transmission × DIT) should be
  constant. The largest deviation from the average must stay within 0.3%.
- **Pattern constancy:** each step's normalised block map, divided by the average map
  over all steps, should be 1 everywhere. The largest deviation must stay within 0.5%
  (0.3% goal also logged).
- **Verdict:** FAIL if any part fails, PASS if all pass, otherwise INCONCLUSIVE.

**METIS-3291:**
- add up the slit's columns in each row, to get the measured spectrum;
- divide by the model (black body × ripple) from the file's `RSRF` table;
- report the statistics of the result: median, spread, peak-to-valley;
- write it to a FITS table, and plot it.

The verdict is NOT EVALUATED until the 3% precision check is decided on.

Every run's verdict is compared with the injected truth, and a summary table is logged.

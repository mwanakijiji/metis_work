# Plain-English guide to the SIM and ANALYSIS scripts

This folder explains, without code, what each test's scripts in `main_scripts/` do. It
has one file per test: each test has a `*_SIM.py` script and, usually, an
`*_ANALYSIS.py` script.

| Test | What it checks | SIM | ANALYSIS |
|---|---|---|---|
| [IMG-OPT-01](IMG_OPT_01_field_of_view.md) | Size of the field of view | yes | yes |
| [IMG-OPT-02](IMG_OPT_02_distortion.md) | Pixel scale and geometric distortion | reference frames only | PSF positions only (checks are stubs) |
| [IMG-OPT-03](IMG_OPT_03_psf_quality.md) | Image quality (Strehl ratio) over the field | yes | yes |
| [IMG-OPT-04](IMG_OPT_04_in_field_stray_light.md) | Stray light and ghosts from a source inside the field | yes | yes |
| [IMG-OPT-05](IMG_OPT_05_optomechanical_stability.md) | Mechanical stability (how much the image wanders) | yes (pupil jitter) | yes |
| [IMG-OPT-06](IMG_OPT_06_out_of_field_stray_light.md) | Light leaking in from sources outside the field | yes | yes |
| [IMG-OPT-07](IMG_OPT_07_pupil_imaging.md) | Pupil imaging | stub | none |
| [IMG-RAD-07](IMG_RAD_07_photometric_performance.md) | Flat fields, flux steps, spectral response | yes | yes |
| [IMG-RAD-08](IMG_RAD_08_point_vs_extended_slope.md) | Colour (spectral slope) of point vs. extended sources | yes | not written yet (empty file) |
| [IMG-RAD-09](IMG_RAD_09_nominal_background.md) | Point-source sensitivity in a 10000 s exposure | yes | yes |
| [IMG-RAD-11](IMG_RAD_11_background_systematics_chopper.md) | Background subtraction with the chopper (chop throw, residual background) | yes (chopping emulated by moving the pinhole) | yes |
| [LSS-RAD-12](LSS_RAD_12_imaging_filter_transmission.md) | Imager filter transmission (using the long slit) | yes | yes |

## The big picture

Every test answers the same question: "if METIS behaves like *this*, would our analysis
say PASS or FAIL?" To answer it, we first fake the data, then analyse it:

```
   SIM script                         FITS files                    ANALYSIS script
 ┌──────────────────┐            ┌───────────────────┐          ┌─────────────────────┐
 │ scenario config: │  ScopeSim  │ one file per case │          │ measure the quantity│
 │ the requirement, ├───────────►│ + the "truth" we  ├─────────►│ compare with limit  ├──► PASS / FAIL /
 │ its limit, and   │  (WCU)     │   put in, written │          │ check against the   │    INCONCLUSIVE
 │ cases either side│            │   in the header   │          │ truth (if simulated)│
 └──────────────────┘            └───────────────────┘          └─────────────────────┘
```

- **SIM** (simulation): uses ScopeSim, the METIS instrument simulator, to make
  realistic detector frames. Where the requirement is about a quantity (say, Strehl
  ratio ≥ 0.8), the SIM writes a "pass" case that is safely on the good side of the
  limit and a "fail" case that is safely on the bad side, by *injecting* a known amount
  of the effect into the frame.
- **ANALYSIS**: reads the frames as if they were real lab data, measures the quantity,
  and decides PASS or FAIL. Because the SIM wrote down the truth in each file's header
  (the `EXPECTED` card), the analysis can check that it got the right answer.

When real lab data arrive, the same ANALYSIS script runs on them; there is just no
"truth" to compare with.

## Where the light comes from: the WCU

All simulations use the **Warm Calibration Unit (WCU)**, the lab light source that
feeds METIS during assembly and testing (no telescope, no sky):

```
  black body ──► BB aperture ──► integrating sphere ──► focal-plane mask ──► METIS ──► detector
  (800-1000 K)   0 = closed       (makes the light       open (flat light)    (CFO,
                 1 = fully open    uniform)              pinhole (one spot)    imager)
                                                         grid (many spots)
```

- **Black body (BB)**: a hot source. Its *aperture* sets how much of its light gets in.
  Closing the aperture gives a "dark": what the detector sees from the warm instrument
  and the sphere alone.
- **Focal-plane mask**: decides what the image looks like. `open` gives an evenly lit
  frame (a flat), `pinhole_lm` / `pinhole_n` give one point source in the middle, and
  `grid_lm` gives a grid of point sources across the field.
- **Pupil-plane mask** (e.g. `PPS-CFO2`): a cold stop. It sets the shape of the point
  spread function (PSF), the image of a point source.
- **Filters and ND filters**: the filter picks the wavelength band (e.g. `Lp`, `N2`).
  An ND (neutral density) filter dims everything, so bright sources don't saturate.

## What is in every simulated FITS file

```
  primary header : instrument set-up, requirement, case, injected value, EXPECTED, ...
  BCKGD_SUBTED   : RAW_READOUT − BACKGROUND   (what the analyses usually measure)
  RAW_READOUT    : the illuminated frame, with the injection
  BACKGROUND     : an independent dark (BB aperture closed)
  (+ extras, e.g. TRUTH_LABELS, WAVELENGTH_MAP, RSRF)
```

The background is a *separate* dark exposure, not the one used to build the
injection. Subtracting it therefore leaves realistic noise, as it would in the lab.

Every SIM also makes sure the detector doesn't saturate. Before writing anything, it
checks the brightest pixel of a test frame. If that pixel is above 80% of saturation,
it shortens the integration time (DIT).

## Verdicts: PASS, FAIL, INCONCLUSIVE, NOT EVALUATED

Measurements are noisy, so most analyses don't just compare a number with the limit.
They also ask whether the difference is bigger than the noise (usually 3 sigma):

```
          measured value ± 3σ
  ────────────[=====●=====]──────────|──────────────►
   clearly below the limit:          limit
   PASS
  ──────────────────────────[=====●==|==]────────────►
   straddles the limit: INCONCLUSIVE
  ───────────────────────────────────|──[=====●=====]►
   clearly above the limit: FAIL
```

**INCONCLUSIVE** means the data aren't good enough to decide either way. **NOT
EVALUATED** means the check isn't implemented yet, or doesn't apply to these data.

## Running a test

From `main_scripts/` (inside the container, or the `metis` conda environment):

```bash
python IMG_OPT_06_METIS_AIT_out_of_field_SIM.py        # writes data/IMG_OPT_06_.../
python IMG_OPT_06_METIS_AIT_out_of_field_ANALYSIS.py   # writes results/... and logs/...
```

Outputs:
- simulated data go to `data/`;
- plots made by the simulation go to `sim_plots/`;
- analysis plots go to `results/`;
- the log of each run, which ends with the PASS/FAIL table, goes to `logs/`.

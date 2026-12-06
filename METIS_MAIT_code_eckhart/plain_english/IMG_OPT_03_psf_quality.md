# IMG-OPT-03: PSF image quality (Strehl ratio)

Scripts: `IMG_OPT_03_METIS_AIT_img_cal_psf_quality_SIM.py`, `IMG_OPT_03_METIS_AIT_img_cal_psf_quality_ANALYSIS.py`
(analysis stages in `modules/backbone_img_03_psf_quality.py`, Strehl estimators in
`modules/strehl_fcns.py`)

## The requirements

| ID | In words |
|---|---|
| METIS-1408 | Diffraction-limited images (Strehl ≥ 80%) at wavelengths > 3 µm, in all modes, over the whole field |
| METIS-1409 | The instrument's wavefront error is small enough for Strehl > 0.8 at 3 µm, over the whole field |
| METIS-2864 | The WCU + CFO + IMG-LM light path has Strehl > 80% at 3.3 µm everywhere in the field |
| METIS-3503 | The PSF shape can be measured across the whole field with the WCU (no number; not simulated) |

## What is a Strehl ratio?

A perfect optical system concentrates a point source into the sharpest possible spot,
set by diffraction. Imperfections spread light out of the core into a wider halo. The
**Strehl ratio** is the peak of the real spot divided by the peak of the perfect spot,
for the same total light. It is 1.0 for perfect optics, and lower as the optics get
worse.

```
  brightness
     │      ▲                 ── perfect PSF (diffraction limit)
     │     ╱ ╲                ·· real PSF: same total light, but a lower
     │    ╱···╲                  peak and more light in the wings
     │   ╱·   ·╲
     │  ╱·     ·╲             Strehl = (real peak) / (perfect peak)
     │·╱·       ·╲·
     └──────────────────── distance from centre
```

## What the SIM does

1. **Set-up:** it builds the WCU light path with the pinhole grid, so there are many
   PSFs across the field, for the cameras in the scenario config.
2. **Injecting a lower Strehl:** the SIM moves part of the light from the PSFs into a
   halo. The halo is the image blurred with a wide Gaussian. Mixing a bit of it in
   lowers the peaks while keeping the total light the same. The mix is chosen so that
   the brightest PSF's peak drops by exactly the factor needed for the injected
   Strehl.
3. **Cases:** each requirement gets a case that clearly passes (Strehl above 0.8) and
   one that clearly fails (and one close to the limit, if configured).
4. **Reference frames:** the scenario entry `TABLE-4-1` also writes unmodified frames
   for the instrument set-ups listed in Table 4-1 of E-REP-MPIA-1203.

## What the ANALYSIS does

For each frame:

1. **Find all PSFs:** first a rough position for each, from a list of guessed
   positions.
2. **Per PSF:**
   - cut out a small square around it;
   - resample it onto a finer grid ("oversample");
   - fit a 2D Gaussian to find the exact centre.
3. **Estimate the Strehl ratio,** in one or more ways:
   - fit a model of a perfect PSF (the diffraction pattern of the pupil shape, with
     its central obstruction) to the data, with the size fixed or free;
   - the ESO definition: (peak ÷ total) of the data, divided by (peak ÷ total) of the
     perfect model.
4. **Plot:** the Strehl of every PSF across the field.
5. **Verdicts:**
   - **METIS-1408 / 1409:** every PSF must have Strehl ≥ 0.8.
     - One PSF below → FAIL.
     - Only part of the grid analysed → INCONCLUSIVE ("entire field" not shown).
   - **METIS-2864:** the same check, for LM data only.
   - **METIS-3503:** PASS if every PSF in the grid could be measured.
6. **Overall verdict,** and a check against the expected outcome for simulated data.

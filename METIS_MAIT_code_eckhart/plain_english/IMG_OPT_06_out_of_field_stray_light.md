# IMG-OPT-06: Out-of-field stray light

Scripts: `IMG_OPT_06_METIS_AIT_out_of_field_SIM.py`, `IMG_OPT_06_METIS_AIT_out_of_field_ANALYSIS.py`
(analysis stages in `modules/backbone_img_opt_06_out_of_field.py`; the parts shared
with IMG-OPT-04 are in `modules/stray_light_common.py`)

## The requirements

| ID | In words |
|---|---|
| METIS-3114 | Calibrations aren't affected by outside light from normal observatory operations (verified at the observatory; not simulated) |
| METIS-5838 | Light from sources just *outside* the field of view, scattered onto the detector, must be attenuated by at least a factor 10⁴ (L, M and N) |
| METIS-9522 | Artefacts and ghosts below 3 × the background noise for their size (as in IMG-OPT-04) |

## The idea

A bright source just outside the field shouldn't be visible on the detector. Any light
from it that gets scattered in shows up as a faint glow, usually strongest along the
edge nearest the source. The **attenuation** compares how bright the source is with how
bright its scattered glow is:

```
   attenuation = (peak brightness of the source) / (peak brightness of its scattered light)

             out-of-field
    ☀ ─ ─ ►  source
   ┌───────────────────────────────┐
   │▓▓▒▒░░                         │    ▓▒░ = scattered glow, fading away
   │▓▓▒▒░░          ●              │          from the edge nearest the source
   │▓▓▒▒░░                         │    ●   = an in-field PSF, to give the
   └───────────────────────────────┘          "source peak" for comparison
```

## What the SIM does

ScopeSim's WCU pinhole is always centred, so a real out-of-field source can't be
simulated. The SIM works around this:

1. **Reference PSF:** a PSF in the middle of the detector. Its peak stands for the
   brightness of the (unattenuated) source.
2. **Fake glow:** a synthetic scattered-light glow is added, fading exponentially from
   one detector edge, plus a faint uniform floor. It is scaled so that PSF peak ÷ glow
   peak equals the injected attenuation.
3. **Cases:** a pass case (attenuation better than 10⁴) and a fail case (worse).
4. **Deep exposures:** many co-added integrations, so that a glow 10⁴ times fainter
   than the PSF is measurable at all.
5. **Two independent darks:** written as `BACKGROUND` and `BACKGROUND_2`. Their
   difference is a "null frame" (pure noise), which the analysis uses to measure the
   noise honestly.

## What the ANALYSIS does

Shared with IMG-OPT-04:
1. **Find the PSF,** in two passes: a rough position, then a fit.
2. **Mask** the PSF and its wings.

Specific to IMG-OPT-06:

3. **METIS-5838, attenuation:**
   - smooth the image with a box filter, to beat down pixel noise;
   - ignore everything within 30 λ/D of the PSF, so its wings aren't mistaken for
     scattered light;
   - find the brightest remaining (smoothed) spot: the peak of the glow;
   - measure the noise of the smoothed *null frame*;
   - verdict:

   ```
     glow peak > 5 × noise ?
       ├─ yes: attenuation = PSF peak / glow peak        → PASS if ≥ 10⁴, else FAIL
       └─ no : glow not detected; we only know
               attenuation > PSF peak / (5 × noise)      → PASS if that lower limit ≥ 10⁴,
                                                           else INCONCLUSIVE
   ```
   A frame that simply isn't deep enough can't pass by accident: it comes out
   INCONCLUSIVE.
4. **METIS-9522:** find blobs of stray light (several methods, with a weighted vote)
   and compare each blob's total light with 3 × the noise for its area, exactly as in
   IMG-OPT-04.
5. **Overall:**
   - PASS if both pass;
   - INCONCLUSIVE if METIS-5838 is inconclusive and METIS-9522 passes;
   - FAIL otherwise.

   For simulated data, METIS-5838 is checked against the injected truth.

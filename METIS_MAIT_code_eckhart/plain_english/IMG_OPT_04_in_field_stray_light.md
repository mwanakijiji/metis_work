# IMG-OPT-04: In-field stray light and ghosts

Scripts: `IMG_OPT_04_METIS_AIT_img_stray_light_SIM.py`, `IMG_OPT_04_METIS_AIT_img_stray_light_ANALYSIS.py`
(analysis stages in `modules/backbone_img_opt_04_stray_light.py`; the parts shared
with IMG-OPT-06 are in `modules/stray_light_common.py`)

## The requirements

| ID | In words |
|---|---|
| METIS-1189 | Stray light from a source in the field is fainter than 0.1% of that source's peak brightness, in the imager's focal planes |
| METIS-1429 | ...and fainter than 0.04% of the peak on the IMG-LM and IMG-N detectors |
| METIS-9522 | After calibration, every artefact or ghost holds less light than 3 × the background noise for its size (a point-like ghost below the point-source detection limit, an extended one below the surface-brightness limit) |

## The idea

A bright star in the field should produce only its own image. Reflections and scattering
inside the instrument can add faint extra light elsewhere: ghosts, glints, smudges.
The test images one bright point source and looks for anything else on the detector.

```
   ┌───────────────────────────────┐
   │       ░░                      │     ●  = the real source (PSF)
   │      ░░░░        ▒            │     ░▒ = stray light / ghosts
   │                 ▒▒▒           │
   │            ●                  │     For each blob:
   │                         ░░    │      - its brightest pixel vs. the PSF peak
   │   ▒▒                    ░░░   │        (METIS-1189/1429)
   │                               │      - its total light vs. the noise over an
   └───────────────────────────────┘        area of the same size (METIS-9522)
```

## What the SIM does

1. **The source:** one WCU pinhole PSF in the middle of the detector.
2. **Artefacts:** fake blobs of random shape, the same in every case, are added to the
   illuminated frame. They stand in for real ghosts and scattered light.
3. **Brightness of the blobs, per requirement:**
   - **METIS-1189/1429:** each blob's peak is a set fraction of the PSF peak. The
     pass case is below 0.04%, the fail case above.
   - **METIS-9522:** each blob's total light is a set multiple of "3 × the noise of a
     sum over that many pixels". The pass case is below 1×, the fail case above.
4. **Truth map:** the true blob outlines are stored in a `TRUTH_LABELS` extension, so
   the analysis's blob-finding can be checked.

## What the ANALYSIS does

The first four steps are shared with IMG-OPT-06:

1. **Find the real PSF,** in two passes: a rough position, then an oversampled fit.
2. **Mask the PSF:** blank out everything within a set number of λ/D (the PSF's
   natural size) of its centre, so that its wings aren't counted as stray light.
3. **Clean up:** fill the masked hole with the background level, and smooth away
   pixel noise (total-variation denoising, which keeps sharp edges).
4. **Find the blobs ("segmentation"):** several independent methods are tried:
   - a simple brightness threshold;
   - circle-finding;
   - active contours;
   - watershed;
   - k-means clustering;
   - mean-shift clustering.

   Each method votes, with a weight set per data file. A pixel counts as stray light
   if enough methods (by weight) agree. That makes the result less sensitive to the
   quirks of any one method.

   ```
     method A:  ▒▒▒      method B:  ▒▒▒▒     method C:   ▒▒       vote ⇒  ▒▒▒
                ▒▒▒                 ▒▒▒                  ▒▒               ▒▒▒
   ```

Then the steps specific to IMG-OPT-04:

5. **Measure each blob:**
   - its peak brightness;
   - its total light;
   - its size (the radius of a circle of the same area);
   - its brightness as a function of size (FYI plot).
6. **Verdicts:**
   - **METIS-1189/1429:** every blob's peak must be below 0.04% of the PSF peak (the
     stricter of the two limits).
   - **METIS-9522:** every blob's total light must be below 3 × the noise of a sum
     over the same area. The noise is measured from the image's own background, in
     boxes of the blob's size. That way, correlated noise between neighbouring pixels
     is included, which the simple "per-pixel noise × √area" would miss.

   No blobs at all → PASS.

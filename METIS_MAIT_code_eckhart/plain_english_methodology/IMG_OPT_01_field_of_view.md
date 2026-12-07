# IMG-OPT-01: Field of view

Scripts: `IMG_OPT_01_METIS_AIT_img_cal_fov_SIM.py`, `IMG_OPT_01_METIS_AIT_img_cal_fov_ANALYSIS.py`
(analysis stages in `modules/backbone_img_opt_01_fov.py`)

## The requirement

**METIS-1095:** the imager's field of view (FoV) must be:
- 10.0 arcsec (+1.0 / −0.0) for the LM camera;
- 13.47 arcsec (+0.50 / −0.99) for the N camera.

> ⚠️ Provisional: we still need more information about the optical distortion. Both
> scripts print a warning in the log and on the plots.

## The idea

The size of the field on the sky is:

```
  FoV [arcsec] = pixel scale [arcsec per pixel] × number of illuminated pixels
```

The number of illuminated pixels is known from the detector. The pixel scale has to be
measured. To do that, a single point source (the WCU pinhole) is moved by a known
angle, and we see how many pixels its image moves:

```
        detector
  ┌──────────────────────┐
  │                      │      The pinhole is put at the four corners of a
  │    ●2 ─────── ●3     │      square ("dithers"). The corners are a known
  │    │           │     │      angle apart (2 × dither offset, in arcsec).
  │    │           │     │
  │    ●1 ─────── ●4     │      pixel scale = known separation [arcsec]
  │                      │                    ÷ measured separation [pixels]
  └──────────────────────┘
```

## What the SIM does

1. **Set-up:** it builds the WCU light path with the pinhole mask, for each camera
   (LM and N).
2. **Dithers:** for each case it shifts the pinhole to the four corners of the square,
   and reads out one detector frame at each position. That gives four FITS files per
   case, `..._dither1.fits` to `..._dither4.fits`.
3. **Injecting a FoV:** the SIM can't change METIS's real pixel scale. Instead, it
   changes how far the pinhole actually moves, while the analysis still assumes the
   nominal offset. If the pinhole moves less than the analysis thinks, the analysis
   computes a larger pixel scale, and so a larger FoV. The movement is scaled so that
   the FoV the analysis will compute equals the injected value.
4. **Cases:** one that clearly passes, and one that clearly fails on each side of the
   allowed range (FoV too small, FoV too large).
5. **FYI plots** (`sim_plots/IMG_OPT_01_.../`):
   - the four dithers added together;
   - zoom-ins on each pinhole;
   - the FoV the analysis would get compared with the injected one.

## What the ANALYSIS does

For each case (four dither files):

1. **Find each pinhole, in two passes:**
   - a rough centre near a guessed position (from the config file);
   - then a precise centre from fitting a 2D Gaussian to a zoom-in of the spot.
2. **Pixel scale:** take each side of the square of four positions, and divide its
   known length in arcsec by its measured length in pixels. That gives a pixel scale
   per side.
3. **FoV:** multiply each side's pixel scale by the number of illuminated pixels, in x
   and in y, and average over the sides.
4. **Verdict:** PASS if both the x and the y FoV are inside the allowed range, FAIL
   otherwise. For simulated data, the verdict is compared with the expected one.

**Outputs:**
- plots of the dithers with the fitted positions, and of the FoV from each side, in
  `results/`;
- the verdict in the log.

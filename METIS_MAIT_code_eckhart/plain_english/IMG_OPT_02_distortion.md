# IMG-OPT-02: Pixel scale and geometric distortion

Scripts: `IMG_OPT_02_METIS_AIT_img_cal_distortion_SIM.py`, `IMG_OPT_02_METIS_AIT_img_cal_distortion_ANALYSIS.py`
(analysis stages in `modules/backbone_img_opt_02_distortion.py`)

## The requirements

| ID | In words |
|---|---|
| METIS-1097 | Pixel scale 5.47 ± 0.26 mas/pixel (LM) and 6.79 +0.25/−0.50 mas/pixel (N) |
| METIS-3502 | After calibration, distortion removed to better than 0.5 mas over the whole field |
| METIS-8222 | The LM detector's centre is offset from the optical axis by 175 ± 25 mas, across the detector's stripes |
| METIS-9920 | Image scale and distortion stay constant (to 1e-3 in L/M, 2e-3 in N), even after changing observing mode |

> ⚠️ Waiting for more information on the expected distortion. **No requirement is
> actually tested yet:** both scripts warn about this in the log, and on every plot.

## The idea

Distortion means the image is slightly stretched or warped, so a regular grid of
point sources does not land on a perfectly regular grid of pixels:

```
   what goes in (WCU grid mask)      what the detector might see (exaggerated)

    ●   ●   ●   ●   ●                  ●   ●   ●   ●    ●
    ●   ●   ●   ●   ●                 ●   ●   ●   ●   ●
    ●   ●   ●   ●   ●                 ●   ●   ●   ●   ●
    ●   ●   ●   ●   ●                  ●   ●   ●   ●    ●
```

Measuring where every spot lands, and comparing with where it should land, gives:
- the pixel scale;
- the distortion map;
- the detector offset;
- and, by repeating the test, the stability.

## What the SIM does

- **One frame per LM filter:** for each LM filter it builds the WCU light path with
  the pinhole-grid mask (`grid_lm`) and the PPS-CFO2 pupil mask.
- **Reference frames:** it writes one ordinary frame per filter
  (`IMG_OPT_02_GRID-FRAMES_<filter>_reference.fits`), with no injection.
- **Exposure:** the ND filter and integration time per filter were tuned so the spots
  are bright but not saturated. The SIM shortens the integration time further if
  needed.
- **Requirements switched off:** the four requirements are in the scenario config, but
  set to "don't simulate" until the distortion model is known.

## What the ANALYSIS does

For each grid frame:

1. **Locate every spot, in two passes:**
   - a rough position near a guess from a config file;
   - then a zoom-in on each spot, oversampled (resampled onto a finer pixel grid), and
     fitted with a 2D Gaussian for a precise centre.

   As a by-product it can also estimate each spot's Strehl ratio (as in IMG-OPT-03).
2. **Save:** the per-spot results and a summary plot over the detector.
3. **Requirement checks:** one function per requirement exists, but each is still a
   placeholder ("stub") that returns INCONCLUSIVE. The overall result is therefore
   INCONCLUSIVE for now.

**Still to do:**
- compute the pixel scale from the spot spacing;
- fit a distortion model and look at the residuals;
- find the detector centre relative to the optical axis;
- compare repeated measurements.

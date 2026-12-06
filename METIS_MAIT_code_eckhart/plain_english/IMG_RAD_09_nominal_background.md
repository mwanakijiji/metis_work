# IMG-RAD-09: Nominal background behaviour

Scripts: `IMG_RAD_09_nominal_background_behavior_SIM.py`, `IMG_RAD_09_nominal_background_behavior_ANALYSIS.py`
(measurement code in `modules/backbone_img_rad_09_nom.py`, shared by both)

## The requirement

(ID TBD) Verify the **point-source sensitivity** in a 10000-second exposure: how faint
a point source can be and still be detected.

## The idea

Sensitivity is set by noise. A point source's light is measured by adding up the
pixels in a small circle (an *aperture*) around it. So the relevant noise is "how much
does such a sum scatter when there is no source?". To measure that, place many
apertures on empty parts of the frame, add up each, and look at the spread of the sums:

```
   ┌──────────────────────────────┐
   │ ○  ○  ○  ○  ○  ○  ○  ○  ○  ○ │    ○ = apertures on empty background
   │ ○  ○  ○  ○  ○  ○  ○  ○  ○  ○ │    ● = the point source (WCU pinhole),
   │ ○  ○  ○  ○ (●)  ○  ○  ○  ○ ○ │        with a keep-out zone around it
   │ ○  ○  ○  ○  ○  ○  ○  ○  ○  ○ │
   └──────────────────────────────┘
        number of        ▲
        apertures        │      ▄█▄
                         │    ▄█████▄       spread of the sums
                         │  ▄█████████▄     = 1-sigma point-source noise
                         └─────────────────► aperture sum
```

## What the SIM does

1. **Set-ups:** one per band and pupil mask:
   - `Lp` and `Mp` on the LM detector, each with pupil masks PPS-CFO2, PPS-LM and
     SPM-LM;
   - `N2` on the N detector, with SPM-N.

   Each mask has its own PSF shape.
2. **The exposure:** one readout of 10000 s total of the WCU pinhole: one point
   source in the middle of the frame, on top of the normal WCU and instrument
   background. The integration time per frame is kept below saturation, and the
   number of frames makes up the 10000 s.
3. **Nothing injected, nothing subtracted:** the measurement uses the raw readout
   itself, because the question is about the noise of a real exposure. A separate
   dark is still written as `BACKGROUND`, for the standard file layout, but it isn't
   used.
4. **Header:**
   - the noise the SIM itself measures;
   - the source position and its keep-out radius;
   - the source's flux and signal-to-noise.

## What the ANALYSIS does

1. **Choose where to measure:** the illuminated part of the raw frame, minus a
   keep-out zone around the point source (a set number of λ/D).
2. **Place apertures** on a regular grid over that area. The aperture radius is a set
   number of λ/D, so it scales with wavelength. Each aperture is added up.
3. **Measure the spread** of the sums around their median, using a robust estimator
   (1.4826 × the median absolute deviation, which ignores outliers). Using the median
   removes the background level itself; only its fluctuations count.
4. **Convert to physical units:** divide by the integration time, then multiply by a
   counts-to-flux calibration. **The calibration is a placeholder** (1, i.e. the
   result stays in counts per second) until the real one is known. **The limit is a
   placeholder too.**
5. **Verdict:** the noise must not exceed the limit. The uncertainty of the noise
   estimate itself, which shrinks with more apertures, is taken into account.
6. **For information:** the point source's flux and signal-to-noise; a histogram plot
   of the aperture sums with the fitted noise and the limit; and a summary table.

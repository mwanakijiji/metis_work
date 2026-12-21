# IMG-RAD-11: Background subtraction with chopper

Scripts: `IMG_RAD_11_background_systematics_w_chopper_SIM.py`, `IMG_RAD_11_background_systematics_w_chopper_ANALYSIS.py`
(analysis stages in `modules/backbone_img_rad_11_bckgrd.py`)

## Goal and requirements

**Goal:** check that subtracting the background by **chopping** works robustly, and
compare it with taking dedicated background frames with the WCU aperture closed.

| ID | In words | How it's judged |
|---|---|---|
| METIS-1098 | The internal chopper can offset the image with an "amplitude" (distance from the centre) and a "throw" (distance between consecutive positions) of at least 5" | the smallest measured throw must be ≥ 4.9" (5.0" with a 0.1" tolerance) |
| METIS-5481 | The thermal background can be measured and subtracted | the background left after subtracting chopped frames must be ≤ 0.1% of the background (a **placeholder** limit) |

## The idea

In the thermal infrared, the background is far brighter than the sources. **Chopping**
quickly switches the image between positions. Subtracting a frame at one position from
a frame at another removes the background but keeps the source, which shows up once
positive and once negative:

```
   chop position A           chop position B              A − B
   ┌─────────────┐           ┌─────────────┐           ┌─────────────┐
   │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │             │
   │▒▒▒●▒▒▒▒▒▒▒▒▒│     −     │▒▒▒▒▒▒▒▒●▒▒▒▒│     =     │   +    −    │
   │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │             │
   └─────────────┘           └─────────────┘           └─────────────┘
   source + background       source moved,              + and − PSF,
                             same background            background ≈ 0
```

The test uses four chop positions at the corners of a square, compared in consecutive
pairs:

```
        2 ●───────────● 1        throw     = side of the square (5")
          │           │          amplitude = centre to corner (5" / √2 = 3.54")
          │     +     │
          │  centre   │          pairs: 1−2, 2−3, 3−4, 4−1
        3 ●───────────● 4
```

## What the SIM does

ScopeSim has a chop/nod effect, but it only produces the final, already-subtracted
image. The test needs one frame per chop position, so the SIM **moves the WCU pinhole**
to each chop position instead, and reads out one independent frame at each.

Set-ups:
- `Lp` on the LM detector: pinhole_lm, PPS-CFO2;
- `N2` on the N detector: pinhole_n, SPM-N.

**METIS-1098, frames with the PSF:**
- for each case, the pinhole goes around a square whose side is the injected throw:
  - pass: 5.5";
  - near: 5.0" (passes, because of the 0.1" tolerance);
  - fail: 4.0";
- files: `IMG_RAD_11_METIS-1098_<set-up>_<case>_chop1.fits` to `..._chop4.fits`;
- `BACKGROUND`: a separate frame with the BB aperture closed (the "dedicated
  background").

**METIS-5481, frames without the PSF:**
- the WCU black-body aperture is closed (WCU-BB-APER-MASK CLOSED), so the pinhole only
  sees the 300 K integrating sphere, just like the mask around it, and no PSF appears;
- the thermal background from the WCU, CFO and imager is still there;
- one frame per chop position.

Why not an opaque wheel position?
- The WCU focal-plane mask wheel has no opaque position in the IRDB.
- The imager's filter and ND wheels have a `closed` position, but it sits *after* the
  warm optics, so it would block the very background we want to measure.

**The limitation, and the injection:** in ScopeSim the background is identical at
every chop position. In the real instrument, the chopper changes the light path
slightly, and so the background. To test that the analysis can catch this, the SIM
adds a slight **background tilt** (a gentle left-to-right ramp) to the frame at chop
position 2:
- the tilt is scaled so that the analysis will measure exactly the injected residual;
- pass case: 0.03% of the background; fail case: 0.3%.

## What the ANALYSIS does

The frames are compared in consecutive pairs: 1−2, 2−3, 3−4, 4−1.

**METIS-1098:**
1. **Chopped background subtraction:** subtract the raw frames of each pair. That
   leaves a positive PSF (position i) and a negative PSF (position j), on a background
   around zero.
2. **Find both PSFs:** start at the brightest and darkest spots, then refine with a 2D
   Gaussian fit. Each position is found twice (as + in one pair and − in the next), and
   the two estimates are averaged.
3. **Throw:** the distance between consecutive positions, in pixels × the detector's
   pixel scale = arcsec.
4. **Verdict:** the smallest throw must be ≥ 4.9", allowing for noise.
5. **For information:**
   - the amplitude;
   - how much background is left in each chop difference, compared with the
     dedicated-background method (frame minus closed-aperture background), as the
     test goal asks.

**METIS-5481:**
1. **Background level:** the median of each frame over the active region of the array
   (the reference-pixel border excluded).
2. **Residual:** subtract the frames of each pair, split the difference into 256 × 256
   pixel blocks, and take the median of each block. Using blocks makes a gradient
   visible, which a single median over the whole frame would average away.

   ```
      difference with an injected tilt (block medians):
      ┌───┬───┬───┬───┐
      │ − │ − │ + │ + │      residual = largest |block median|
      │ − │ − │ + │ + │                 ÷ background level
      │ − │ − │ + │ + │
      └───┴───┴───┴───┘
   ```
3. **Verdict:** the largest residual over all pairs must be ≤ 0.1% of the background
   (placeholder), allowing for noise.

**Outputs:**
- one plot per run, in `results/IMG_RAD_11_background_systematics_analysis_results/`:
  - METIS-1098: the pair differences with the + and − PSFs marked;
  - METIS-5481: the block-residual maps;
- a characterization FITS file and README per run;
- the verdicts, and a summary table compared with the injected truth, in the log.

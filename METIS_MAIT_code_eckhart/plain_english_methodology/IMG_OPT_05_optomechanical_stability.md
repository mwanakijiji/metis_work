# IMG-OPT-05: Optomechanical stability

Scripts: `IMG_OPT_05_optomechanical_stability_SIM.py`, `IMG_OPT_05_optomechanical_stability_ANALYSIS.py`
(analysis stages in `modules/backbone_img_opt_05_optomech_stability.py`)

## The requirements

**METIS-5422:** the coronagraph mask (vortex phase mask) in the CFO-FP2 focal plane
must stay still relative to the imager detectors. The allowed wobble, as an RMS on the
sky, is:

| Timescale | IMG-LM detector (L, M) | IMG-N detector (N) |
|---|---|---|
| 10 s to 10 min (goal: up to 1 h) | 0.2 mas | 0.5 mas |
| below 10 s | 1 mas | 2.5 mas |

**METIS-1230:** on-sky flux calibration needed no more than once per hour. *Not
simulated yet (stub).*

## The idea

The test uses **pupil imaging**: METIS makes an image of its pupil, a sharp-edged disk,
on the detector. If something in the light path moves, that disk moves. Take a
sequence of frames over a given timescale, measure the disk's centre in each, and see
how much it wanders.

```
   frame 1      frame 2      frame 3   ...           centres, zoomed in:
   ┌───────┐   ┌───────┐   ┌───────┐                     ·  ·
   │  ███  │   │  ███  │   │   ███ │                   ·  ✚  ·    ✚ = mean position
   │ █████ │   │ █████ │   │  █████│                     · ·      RMS = typical
   │  ███  │   │  ███  │   │   ███ │                               distance of the
   └───────┘   └───────┘   └───────┘                               dots from ✚
```

## What the SIM does

ScopeSim can't do pupil imaging yet, so the SIM builds the frames itself:

1. **The disk:** a sharp, uniform disk (the pupil image), with realistic photon
   noise, is added to genuine ScopeSim dark frames. Those supply the background and
   the detector noise.
2. **Bands:** L (`Lp`) and M (`Mp`) on the LM detector, and N (`N2`) on the N
   detector.
3. **Sequences:** for each timescale in the config (in seconds), each case (pass or
   fail) and each band, it writes **10 frames** spread evenly over the timescale, each
   with its own timestamp (`DATE-OBS`).
4. **Jitter:** from frame to frame the disk jumps by random offsets. The offsets are
   scaled so that their RMS is exactly the injected value, in mas on the sky. The
   different pixel scales of the two detectors are taken into account (LM 5.47, N 6.79
   mas per pixel). So the same wobble in mas is a smaller shift in pixels on the N
   detector.
5. **Truth in the header:** each file records its true disk centre and offset.
6. **Plots:** FYI plots of the jitter tracks go to `sim_plots/`.

## What the ANALYSIS does

For each sequence:

1. **Load the frames,** sorted by their timestamps.
2. **Find the disk's centre in each frame:**
   - a first guess from the bright pixels (their centre, and the radius from their
     area);
   - then, repeatedly: divide the frame by the disk's brightness level and clip it to
     0–1 (so each pixel says "how much of this pixel is inside the disk"), and take
     the centroid within a circle around the current guess.

   The clipping makes the result insensitive to how bright the disk is, and to hot
   pixels. The noise of each centre is worked out from the pixel noise.
3. **RMS wobble:** the RMS of the centres around their mean. The part expected from
   measurement noise alone is subtracted (otherwise noise would look like motion).
   The result is converted to mas on the sky with the detector's pixel scale.
4. **Verdict:** the RMS is compared with the limit for that detector, allowing for the
   noise (PASS / FAIL / INCONCLUSIVE). Timescales over 10 min are compared against the
   goal.
5. **Plot:** the offsets against time, and the offsets in the x–y plane with the limit
   drawn as a circle.
6. **Summary:** a table of all sequences, including whether each verdict matches the
   injected truth.

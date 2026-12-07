# IMG-RAD-08: Point vs. extended source slope

Scripts: `IMG_RAD_08_point_vs_extended_slope_SIM.py`, `IMG_RAD_08_point_vs_extended_slope_ANALYSIS.py`
(**the ANALYSIS script and `modules/backbone_img_rad_08_point.py` are still empty
files**)

## The requirement

(ID TBD) **Slope stability:** a point source and an extended source with the *same*
intrinsic colour, at the same place in the field, must give the same measured
spectral slope, to better than 3% (averaged over a spectral segment, after correcting
for the source's own spectrum).

## What is a "slope" here?

The brightness of a source in a few neighbouring filters gives a rough spectrum. Its
**slope** says how fast the brightness changes with wavelength. On a log–log plot it
is the steepness of the line through the filter fluxes:

```
  log(brightness)
     │                 ● Br_alpha
     │           ● Lp                 slope α = steepness of this line
     │     ● short-L                  (d log f_ν / d log λ)
     │
     └──────────────────────── log(wavelength)
          3.3 µm  ...  4.06 µm
```

The requirement asks that the instrument doesn't change this slope differently for a
compact source and a spread-out one.

## What the SIM does

LM band only (the N-band masks aren't known yet). Three filters make up the spectral
segment: `short-L`, `Lp` and `Br_alpha` (3.29–4.06 µm). For each filter it writes:

**Point source:**
- the WCU pinhole, BB aperture fully open;
- its true spectrum is the WCU black body, whose slope over the segment is about
  1.05.

**Extended source, per case (pass, fail):**
- shape: the image of the young star HL Tau (a disk seen in an ALMA image, taken from
  an IRDB example notebook); if that file isn't available, an elliptical disk with an
  exponential brightness profile;
- spectrum: the pinhole's spectrum, deliberately **tilted** so that its slope differs
  from the point source's by the injected relative amount (less than 3% for pass,
  more for fail);
- brightness: scaled up to a configured total flux (natively HL Tau would be far
  below the noise);
- observed as a ScopeSim source through the same WCU set-up, with the BB aperture
  closed.

The truth is in the header: the tilt, the true slopes of both sources, and the edges
of the segment.

**Caveats:**
- ScopeSim, in WCU mode, passes a user source through the WCU's transmission curve,
  which isn't physical for an astronomical source.
- ScopeSim can't dither yet, so both sources sit at the field centre only.

## What the ANALYSIS will need to do (not written yet)

1. Measure the total flux of the point source and of the extended source in each of
   the three filters.
2. Correct for the source's intrinsic spectrum, and fit the slope over the segment for
   each source.
3. Compare: |slope_extended ÷ slope_point − 1| must be below 3%, allowing for noise.
4. Check the verdict against the injected truth in the header.

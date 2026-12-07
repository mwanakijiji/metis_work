# LSS-RAD-12: Imaging filter transmission

Scripts: `LSS_RAD_12_imaging_filter_transmission_SIM.py`, `LSS_RAD_12_imaging_filter_transmission_ANALYSIS.py`
(analysis stages in `modules/backbone_lss_rad_12_filter_transmission.py`). Ported from
Danny Gasman's notebooks in `danny_unfinished_work/LSS/LSS_RAD_12_.../`.

## The goal and requirements

**Goal:** check that each imager filter lets through the light it should, at every
wavelength across its band. The WCU's brightness at each wavelength isn't known
accurately enough to measure absolute transmission curves. Instead, the test divides
the signal measured through one filter by the signal through a broad reference filter,
and compares that ratio with the ratio of the transmission curves measured in the lab.

| ID | In words | Status |
|---|---|---|
| FILTER-RATIO (test goal) | The measured filter ratio matches the lab ratio within 10% (placeholder) | analysed |
| METIS-3849 | Out-of-band leakage ≤ 1e-4, ≤ 1e-3 for the narrowest L filters, and ≤ 1e-5 on the red side of IB_4.05 and CO_ref | analysed |
| METIS-2595 | Relative photometry better than 1% across 80% of the field, for sources at S/N ≥ 100 | analysed (LM only) |
| METIS-2757 | RSRF accuracy < 3% | not here (see IMG-RAD-07) |

## The trick: dividing by a broad filter

The long-slit spectrograph (LSS) spreads the light out by wavelength, so each detector
row sees one wavelength. Take one frame through a narrow filter and one through the
band's broad `*_spec` filter (`full_L`, `full_M` or `full_N`). Their ratio cancels
everything they share: the source spectrum, the optics, the detector. What is left is
the ratio of the two filters' transmissions:

```
  transmission
     1 │   ┌──────────────────────────┐      broad *_spec filter
       │   │       ┌──────┐           │      narrow filter
       │   │       │      │           │
     0 │───┘───────┘      └───────────└───
       └──────────────────────────────────► wavelength (detector rows)

  ratio = narrow / broad
     1 │           ┌──────┐                  in band:   compare with the lab ratio
       │           │      │                  out of band: the leakage, which should
     0 │───────────┘      └───────────────               be ≈ 0 (≤ 1e-4)
```

## The observing sequence (Table 1-4 of the test description)

| Steps | What | Light path |
|---|---|---|
| 1–15 | Long-slit exposures, one per filter | slit `SLIT-A`, grism; L filters in steps 1–11, M filters in 12–15; N filters in parallel on the N detector |
| 16–30 | Imaging exposures of a grid of point sources, one per filter | `FIELD-14` field mask, no grism |

- Light source: the black body at 1000 K.
- BB aperture mask: `OPEN`, or `MASK06` in steps 15–30. ScopeSim's aperture is a plain
  fraction, so `MASK06` is set to 0.6 as a **placeholder**.

## What the SIM does

**Long-slit frames (steps 1–15):**
- One instrument set-up per grism (L, M, N), stepping through its filters in table
  order.
- Per step, two independent readouts:
  - the **raw frame**, with the BB aperture at that step's mask;
  - a **background frame**, with the aperture closed, through the same filter.

  The table has only one closed frame (step 1) and never takes `full_L` open. The SIM
  instead gives every step its own background (the background depends on the filter),
  and also reads step 1 out open, so the L filters have something to divide by.
- Repeated N filters (`full_N` in steps 1 and 12, `N3` in steps 13–15) are separate
  readouts, one file each.
- Each file gets a **`WAVELENGTH_MAP`** extension: the wavelength of every pixel,
  computed from ScopeSim's model of the spectrum's position on the detector. This
  replaces Danny's `lambdaMap_*.dat` files.

**Imaging frames (steps 16–30):**
- One set-up per LM filter: the WCU pinhole grid through PPS-CFO2, behind `MASK06`.
- The ND filters and integration times are those already tuned for IMG-OPT-02.
- **N-band imaging isn't simulated:** the WCU has no N-band grid, and the LM grid's
  pinholes are too faint to see over the N-band background.

**Header:** every file records its table step, the BB mask and its aperture fraction,
the temperatures, and the slit / field mask.

## What the ANALYSIS does

### Long-slit runs (one per step, divided by its band's `*_spec` frame)

1. **Rates:** the background-subtracted frame, divided by integration time × BB
   aperture fraction. That way, steps taken behind `MASK06` compare fairly with
   `OPEN` ones.
2. **Slit mask:** in each row, the pixels that the slit actually illuminates. Rows
   with no signal are dropped.
3. **Lab ratio:** the lab transmission curves of both filters are looked up at each
   pixel's wavelength (`WAVELENGTH_MAP`), and divided.
4. **In band** (where the narrow filter transmits > 80%):
   - for each row, the average of measured ÷ lab ratio over the slit, and its
     uncertainty;
   - **FILTER-RATIO:** every row must be within 10% of 1, allowing for noise.
5. **Out of band** (where the lab curve says the filter transmits ≤ 1e-4, but the
   broad filter transmits):
   - leakage = total light through the narrow filter ÷ total light through the broad
     one, summed over that whole region (so pixel noise averages down);
   - **METIS-3849:** the leakage must not exceed 1e-4 (1e-3 for the narrowest L
     filters);
   - for IB_4.05 and CO_ref, also the red side of the band must not exceed 1e-5;
   - if the leakage is lost in the noise, the verdict is INCONCLUSIVE, not FAIL;
   - a filter whose band covers the whole `*_spec` range (e.g. `Mp`) has no
     out-of-band pixels: NOT EVALUATED.

### Imaging runs (pinhole grid)

1. **Find the spots:** subtract the background level and detect the spots.
2. **Measure each spot** in a circular aperture, minus the local background from a
   surrounding ring. The noise of each sum comes from the ring's scatter and the
   spot's own photon noise.
3. **Select spots:** only those within 80% of the field radius, with S/N ≥ 100.
4. **METIS-2595:** the largest shortfall from the brightest spot, (brightest −
   faintest) ÷ brightest, must be ≤ 1%, allowing for noise.

```
   ┌─────────────────────┐
   │  ·   ·   ·   ·   ·  │     ● = spot used (inside 80% radius, S/N ≥ 100)
   │  ·  ●   ●   ●   ·   │     · = spot outside the 80% circle, not used
   │  ·  ●   ●   ●   ·   │
   │  ·  ●   ●   ●   ·   │     all ● must agree to within 1%
   │  ·   ·   ·   ·   ·  │
   └─────────────────────┘
```

Caveat: the requirement says "after calibration", but no flat-field correction is
applied yet, so any smooth illumination pattern across the field counts against it.

### Outputs

- **Plots,** one per run, in `results/LSS_RAD_12_.../`:
  - long-slit runs: a map of the deviation from the lab ratio, the out-of-band region,
    and measured vs. lab ratio against wavelength;
  - imaging runs: the spot fluxes and their deviations across the field.
- **The log:** the verdicts of each run, and a summary table per requirement.

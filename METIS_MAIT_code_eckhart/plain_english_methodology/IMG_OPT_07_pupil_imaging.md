# IMG-OPT-07: Pupil imaging (stub)

Script: `IMG_OPT_07_pupil_imaging_SIM.py` (no ANALYSIS script yet)

## The requirement

**METIS-2472:** both imager cameras (LM and N) must be able to image the telescope
pupil. When they do:
1. the full ELT primary mirror (39.146 m across) fills at least 75%, and less than 95%,
   of the useful detector width;
2. the image is sharp: the PSF in pupil-imaging mode is smaller than 1% of the mirror
   diameter;
3. this holds in the L band, 4.00–4.10 µm (`IB_4.05` filter), and in the N band,
   8.95–9.25 µm (`PAH_8.6_ref` filter).

```
   ┌─────────────────────────┐
   │      ┌───────────┐      │     pupil image of the ELT primary
   │    ╱               ╲    │     (with its central obstruction)
   │   │     ┌─────┐     │   │
   │   │     │     │     │   │     its diameter must be 75–95% of
   │   │     └─────┘     │   │     the useful detector width
   │    ╲               ╱    │
   │      └───────────┘      │
   └─────────────────────────┘
     ◄──── useful detector width ────►
```

## What the script does now

Nothing is simulated. ScopeSim can't image the pupil yet, so the masks and settings
the test would use aren't known. They are marked TBD (`null`) in
`config/config_file_IMG_OPT_07_pupil_imaging_SIM.yaml`. The script:
- reads that config;
- writes to the log what is missing;
- stops, without calling ScopeSim or writing any files.

## What will be needed

Once ScopeSim supports pupil imaging, following the other tests:

**SIM:**
- choose the masks, filters and integration times;
- add pass/fail cases for the pupil size and sharpness;
- inject them, e.g. a pupil image that is too small, or blurred.

**ANALYSIS:**
- measure the pupil diameter as a fraction of the detector width, and the sharpness
  of its edge;
- compare both with the limits.

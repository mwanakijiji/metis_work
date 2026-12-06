# IMG-RAD-11: Background systematics with chopper (stub)

Scripts: `IMG_RAD_11_background_systematics_w_chopper_SIM.py`, `IMG_RAD_11_background_systematics_w_chopper_ANALYSIS.py`
(**the ANALYSIS script and `modules/backbone_img_rad_11_bckgrd.py` are still empty
files**)

## The requirement

ID and text still TBD.

## The idea

In the thermal infrared, the background (warm optics, the sky) is far brighter than
the sources we observe. **Chopping** means quickly switching the field between the
target and a nearby empty position. Subtracting the two leaves the source and removes
most of the background:

```
   chop position A           chop position B           A − B
   ┌─────────────┐           ┌─────────────┐           ┌─────────────┐
   │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │             │
   │▒▒▒▒▒●▒▒▒▒▒▒▒│     −     │▒▒▒▒▒▒▒▒▒▒●▒▒│     =     │     +    −  │
   │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │▒▒▒▒▒▒▒▒▒▒▒▒▒│           │             │
   └─────────────┘           └─────────────┘           └─────────────┘
   source + background       background (+ source       source, positive and
                             moved)                     negative; ideally no
                                                        background left over
```

This test would look for **systematic** leftovers in A − B, i.e. background patterns
that don't cancel.

## What the scripts do now

**SIM:**
- reads `config/config_file_IMG_RAD_11_background_systematics_SIM.yaml`, where the
  requirement and the masks are still TBD (`null`);
- writes to the log what is missing;
- logs a warning that ScopeSim can't simulate different chopper positions yet (the
  test needs that capability);
- stops, without calling ScopeSim or writing files.

**ANALYSIS:** an empty file.

## What will be needed

**ScopeSim:**
- support for chopper positions.

**SIM:**
- the requirement and its limit;
- frames at the two chop positions (plus darks);
- pass and fail cases with a known injected background residual.

**ANALYSIS:**
- subtract the chop pairs;
- measure the leftover background structure, for example its mean level and its
  pattern over the field, against the noise;
- compare with the limit.

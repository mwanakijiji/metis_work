# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in `metis_work/` (METIS AIT code).

## What this is

Simulation and analysis code for METIS (ELT mid-IR instrument) AIT (assembly, integration
and test) of the imager (IMG). The maintained code is in `metis_work/METIS_MAIT_code_eckhart/`;
most other directories in `metis_work/` (`playing_with_scopesim/`, `metis-drs-setup/`,
`met-resource/`, notebooks, `misc/old_*`) are scratch, reference material or third-party setup.

## Environment

- Everything runs inside the podman container `edps-jupyter` (Python + ScopeSim 0.11.2,
  photutils, scikit-image, OpenCV; see `METIS_MAIT_code_eckhart/requirements.txt`). On
  the host, the conda env `~/miniconda3/envs/metis` also has the packages.
- Machine-specific paths are in `METIS_MAIT_code_eckhart/config/paths.yaml`, read by
  `modules/paths.py`: `project_root` (the scripts' `stem = project_root()`; the one line
  to change when switching between host and container) and `irdb_dir` (the ScopeSim IRDB,
  `METIS/`, `ELT/`, `Armazones/` packages; default `irdb/` under the project root,
  gitignored). SIM scripts call `sim_common.setup_scopesim()`, i.e.
  `sim.link_irdb(sim_common.IRDB_DIR)`. Run scripts from `main_scripts/` (for the
  `from modules...` imports).
- The host's `~/Desktop` (shared into the container) is on iCloud: `OSError: [Errno 35] Resource deadlock avoided` means an
  evicted (dataless) file; read it on the host (e.g. `cat file > /dev/null`) to fetch it.
- A bare `Killed` with no traceback is the container OOM killer; full-frame images are
  2048x2048, so avoid one full-frame array per detected object.

## Commands (run in the container)

```bash
cd METIS_MAIT_code_eckhart   # from metis_work/

# tests (each test file puts main_scripts/ and misc/ on sys.path itself)
pytest tests/
pytest tests/test_out_of_field.py::test_not_detected_too_shallow

# a test's simulation, then its analysis (run from main_scripts/)
cd main_scripts
python IMG_OPT_06_METIS_AIT_out_of_field_SIM.py
python IMG_OPT_06_METIS_AIT_out_of_field_ANALYSIS.py
```

Linting is done by the git pre-commit hook (`.git/hooks/pre-commit`, run from
`metis_work/`): `black -l 88` on `main_scripts/`, then `flake8` and `pylint` with
`--max-line-length=88` (excluding tests, misc, dev_notebooks). The same hook regenerates
`docs/uml/classes.{dot,svg}` (pyreverse on `main_scripts/modules`) and
`docs/uml/pipeline_flow.{dot,svg}` (`docs/uml/render_pipeline_flow.py`) and `git add`s
them. Per-test diagrams (SIM/ANALYSIS call graphs, result-field data flow, SIM→ANALYSIS
I/O map, overview + `.md` table) are made by `python docs/uml/render_test_diagrams.py
IMG_OPT_06` (or `--all`) into `docs/uml/tests/` (ast-only, needs graphviz `dot`; on
the host, `dot` is in `~/miniconda3/envs/metis/bin/`, so put it on `PATH` to get the
SVGs; the per-test renderer knows the IMG tests only, not yet the LSS ones).

## Architecture

Each AIT test case `IMG_OPT_NN` / `IMG_RAD_NN` (named after the test descriptions, whose
requirement texts are quoted in the script docstrings) has a pair of scripts in
`main_scripts/`:

- `*_SIM.py`: builds a ScopeSim `OpticalTrain` in a WCU (warm calibration unit) mode
  (`wcu_img_lm` / `wcu_img_n`), with a WCU focal-plane mask (e.g. `pinhole_lm`), a pupil
  mask (e.g. `PPS-CFO2`, using its `_WCU` PSF kernel) and a filter; reads out darks
  (black-body aperture closed) and an illuminated frame (aperture open), injects the
  quantity a requirement is about, and writes FITS files. Requirement-driven: a
  scenario config `config/config_file_<test>_SIM.yaml` lists the instruments and, per
  requirement, the limit and cases on either side of it (`pass`, `fail`, ...); one
  `simulate_*` function per requirement, run by `sim_common.run_scenario`. Each case
  file `<test>_<requirement>_<instrument>_<case>[_...].fits` has the requirement and
  injected truth in the primary header (`REQ_ID`, `CASE`, `EXPECTED`, `REQ_LIM`,
  `INJ_VAL`, ...). The injection is applied to the signal (illuminated frame - dark_1),
  and an independent dark_2 is written as `BACKGROUND`. FITS layout convention:
  header-only primary, then `BCKGD_SUBTED`, `RAW_READOUT`, `BACKGROUND` (+ extras such
  as `BACKGROUND_2`, `TRUTH_LABELS`); read extensions by EXTNAME (`load_fits_data(...,
  hdu_index="BCKGD_SUBTED")`). Shared SIM machinery: `modules/sim_common.py`. A SIM can
  write FYI plots of what it simulated to `ctx.plot_dir` (pass
  `plot_dir=sim_common.sim_plot_dir(stem, __file__)` to `run_scenario`, i.e.
  `sim_plots/<SIM script name>/`, not `results/`; e.g. IMG-OPT-01's `fyi_sim_*.png`).
  All SIMs use the WCU modes (no
  on-sky modes). Scenario entries without a limit or cases (unmodified frames, e.g.
  IMG-OPT-02's `GRID-FRAMES`, IMG-OPT-03's `TABLE-4-1`) use
  `sim_common.write_reference_frame` (`..._<instrument>_reference.fits`); stub SIMs
  (requirements or masks TBD) only load the scenario and call
  `sim_common.log_stub_inputs`.
- `*_ANALYSIS.py`: thin `main()` that loads YAML configs, loops over "data states" (one
  per FITS file) and calls the pipeline stages in order, ending with the test's
  `log_test_outcome()`, the one place where pass/fail of each requirement is decided
  and logged to a timestamped log file. Besides the verdicts, each run writes a
  characterization data product (below; every ANALYSIS script, via the backbone's
  `characterization_product` stage).
- `modules/backbone_img_<opt|rad>_NN_*.py` (e.g. `backbone_img_opt_04_stray_light.py`):
  the actual analysis, one module per test. Shared helpers: `modules/helpers.py`
  (`setup_logging`, `load_config_and_pipe`, `pipe_2_log`), `modules/config_common.py`
  (`load_observing_config`), `modules/psf_grid_prep.py` (`load_fits_data`, which works
  around the Errno 35 issue; 2-pass oversampled centroiding) and
  `modules/stray_light_common.py` (everything IMG-04 and IMG-06 share). Shared ANALYSIS
  machinery: `modules/analysis_common.py` (data states, saturation check,
  `verdict_with_noise`, `compare_with_expected`) and `modules/characterization.py`
  (characterization data products).

Data flow and conventions:
- `config/config_file_common_observing_params.yaml`: observing parameters common to all
  tests (filter wavelengths and curves, pixel scales, `saturation_adu`, pinhole sizes,
  D_aperture). Every SIM and ANALYSIS script reads it via
  `load_observing_config(stem, *test_files)`, which merges test-specific observing
  configs on top (IMG-06: common, then IMG-04's, then IMG-06's).
- `config/config_file_IMG_<NN>_*_{observing,data_states,coords_guesses}.yaml`:
  test-specific observing parameters (sensitivities, thresholds), the list of FITS files
  with per-file analysis options, and PSF position guesses. Data-state `file_name`s are
  relative to `METIS_MAIT_code_eckhart/`.
- Everything a script writes goes under `METIS_MAIT_code_eckhart/` (stem
  `project_root()` from `config/paths.yaml`, never `playing_with_scopesim/`):
  simulated data in `data/IMG_OPT_<NN>_<test name>_simmed_data/` (e.g.
  `data/IMG_OPT_04_stray_light_simmed_data/`), logs in `logs/<...>_logs/`, analysis
  results (plots, FITS) in `results/IMG_OPT_<NN>_<test name>_analysis_results/` (e.g.
  `results/IMG_OPT_06_out_of_field_analysis_results/`); for the shared stray-light
  stages the results directory comes from the result object's `results_dir`.
- Characterization data products (`modules/characterization.py`): what a test measured
  about the instrument, not just pass/fail, in one uniform, self-describing format.
  Per run, `results/<...>_analysis_results/characterization_<TEST-ID>_<run>.fits`:
  - header-only primary with the same keywords for every test (`PRODCATG`
    = CHARACTERIZATION, `PRODVER`, `TEST_ID`, `RUN`, `CASE`, `DATE-ANA`, `SIMVER`,
    `INFILEn`, `VREQn`/`VERDICTn` per requirement), test-specific cards, COMMENT cards
    describing the product, and each scalar repeated as a `HIERARCH QC <NAME>` keyword
    (as ESO pipeline QC parameters);
  - `CHARACTERIZATION` binary table, the same columns for every test: `quantity`,
    `value`, `sigma`, `unit`, `req_id`, `limit`, `verdict`, `description` (one row per
    scalar; requirement columns empty for characterization-only quantities);
  - test-specific extensions (e.g. LSS-OPT-10's `LINES`, per line fit, and `SPECTRUM`;
    IMG-04/06's `REGIONS` and `SEGMENT_MAP`; IMG-03's `PSFS`), built with `table_hdu`
    (units as `TUNITn`, a description per column as `TCOMMn`) or `image_hdu` (`BUNIT`;
    an integer `dtype` for label maps), each with COMMENT cards saying what it is.
    Keep products small: bin full-frame float maps (`block_mean`, e.g. LSS-RAD-12's
    `RATIO_DEV`) unless the per-pixel values are the point.
  The run name is the data state's `run_name` (IMG-01: filter + run label;
  IMG-02/03/04/06: the input file's stem); it must be unique per data state, or runs
  overwrite each other's product.
  `write_characterization` also writes a README `.md` of the same name, generated from
  the FITS metadata only (`write_readme`; never edit it by hand). Read back with
  `read_summary` (quantity -> value, sigma, unit, ...). To add one to a test: a
  `characterization_product(result)` stage in its backbone (decorated, in the test's
  cluster, after its checks) that builds the summary rows, with `quantity(...)` or,
  from a result's `measured` / `sigma` / `verdicts` / `limits` dicts and a per-test
  dict of descriptions, `quantities_from(...)`, plus extensions, and calls
  `write_characterization` (pass `verdicts={req: verdict}` for the header's
  `VREQn`/`VERDICTn`; a requirement no row carries, e.g. NOT EVALUATED, gets a
  `verdict_<req>` row); called from the ANALYSIS loop; add
  the stage's name to the `depends_on` of `write_characterization_product` (shared
  cluster `CLUSTER_CHAR`) to register the link (`pipeline_flow.svg` hides that
  cluster and the stages feeding only it, see `render_pipeline_flow.py`); test it as in
  `tests/test_characterization.py`.
- Results are carried through the pipeline as dataclasses mutated by each stage, e.g.
  `StrayLightResult` in `stray_light_common.py`, subclassed by `OutOfFieldResult` in
  `backbone_img_opt_06_out_of_field.py`; IMG-03 uses `PsfGrid` -> `StrehlRunResult`.
- Stray-light pipeline (IMG-04/06): shared stages in `stray_light_common.py`
  (populate result -> centroid -> mask the real PSF -> segmentation), then each test's
  own stages. Segmentation runs several methods (threshold, hough_circle,
  active_contour, watershed, kmeans, meanshift) and combines them by a weighted vote set
  per data state. Regions are kept as one int32 label map (`segment_map`), iterated with
  `iter_regions()` per bounding box.
- Pass/fail against noise must be statistically honest: METIS-9522 compares a region's
  total flux with 3-sigma of the noise of a sum over the same area (`area_noise_sigma`);
  IMG-06 METIS-5838 requires a significant detection (noise from a null frame,
  `BACKGROUND_2 - BACKGROUND`) and otherwise reports a lower limit / INCONCLUSIVE.
- A SIM injection must be in the quantity the ANALYSIS measures (e.g. IMG-06 injects
  PSF peak / max of the scatter, as `metis_5838_attenuation` measures it); add a test
  in `tests/test_sim_common.py` when adding one.

### Pipeline registry

`misc/pipeline_registry.py` provides the `@pipeline_stage(name=..., depends_on=...,
cluster=..., cluster_color=..., label=...)` decorator used on SIM and backbone functions.
The docs tooling does not import the scripts; it parses decorators with `ast`, so
decorator arguments must be literals or names bound to module-level literals in the
same file, or the `CLUSTER_*` / `COLOR_*` constants in the registry (one per test,
including `CLUSTER_OOF` and `CLUSTER_PHOT`). Every `depends_on` id must be an existing
stage name, or rendering the flow diagram fails. Each SIM's `main()` is the stage
`generate_<test>_sim` that the backbones depend on, and depends on that SIM's
per-requirement stages. A stage belongs to one cluster, so stages used by several tests
go in a shared cluster (e.g. `CLUSTER_STRAY_SHARED` in `stray_light_common.py`) with
`depends_on` on each test's SIM stage (or, for `CLUSTER_CHAR`'s
`write_characterization_product`, on each test's `*_characterization` stage). Cluster labels become Graphviz subgraph names,
so avoid `/` in them.

### External Core Context (Read-Only)
The ScopeSim source is cloned outside this repo at `~/Documents/git.repos/ScopeSim/`
(added as an additional directory in `.claude/settings.local.json`, with writes denied).
For ScopeSim commands, consult its conventions there instead of guessing:
- `scopesim/optics/` (`OpticalTrain`, FOVs, image planes), `scopesim/effects/` (effect
  classes: PSFs, filters, masks, apertures, electronic/detector effects),
  `scopesim/detector/`, `scopesim/source/`, `scopesim/commands/` (`UserCommands`, `!`
  bang-string config), `scopesim/defaults.yaml`, `docs/`.
- Instrument configs (METIS modes, WCU, filter curves) are in the IRDB (`irdb_dir`),
  not in ScopeSim itself.
- The clone may be a newer version than the one installed in the container (0.11.2);
  check `git -C ~/Documents/git.repos/ScopeSim log` / tags when behaviour differs.

@../ScopeSim/README.md

### Critical safety rules:
- `~/Documents/git.repos/ScopeSim/` holds the raw files of the ScopeSim package
- You have READ-ONLY access to this directory. Use these files only for reference when setting configurations of the simulated telescope or detector, or for consulting supporting information like filter files.
- NEVER attempt to modify, create, write, or refactor any files located within this external path.
- All code changes must strictly be written inside the primary project root directory.

### Constitution (non-negotiable)


### Lessons learned

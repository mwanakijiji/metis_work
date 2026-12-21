"""
Analysis of the IMG-RAD-11 background subtraction with chopper frames written by
IMG_RAD_11_background_systematics_w_chopper_SIM.py.

Reqs.:
- Ref. IMG-RAD-11 Background subtraction with chopper, E-REP-MPIA-MET-1253 0-2
  (18-11-2026), Table 1-1 (requirements verified by IMG-RAD-11)

Goal (test description, 1.1): verify the robustness of the instrument background
subtraction techniques when chopping, and compare them with taking dedicated
backgrounds with the WCU aperture mask closed.

1. METIS-1098: METIS shall be able to perform offsets using the internal chopper, with
an "amplitude" (= distance from the central position) and a "throw" (= distance
between two consecutive positions) of up to >= 5 arcsec.

2. METIS-5481: METIS shall allow to measure and to subtract the thermal background from
the atmosphere, the telescope and the instrument.

Analysis (stages in modules/backbone_img_rad_11_bckgrd.py), one run per chop sequence
(requirement, instrument, case; four frames, chop positions 1-4 around a square),
compared in consecutive pairs (1-2, 2-3, 3-4, 4-1):
- METIS-1098 (frames with the WCU pinhole PSF): each pair's difference of the raw
  readouts (chopped background subtraction) has a positive and a negative PSF on a
  background around zero; the PSF centres give the throw (in arcsec, x the detector's
  pixel scale). The smallest throw must be >= 5.0 arcsec within a 0.1 arcsec tolerance
  (limit 4.9 arcsec), noise-aware. Characterization only: the amplitude, and the
  background left in the differences vs. that left by the dedicated-background method
  (raw - closed-aperture background).
- METIS-5481 (frames without PSF, WCU BB aperture closed): the background level is the
  median of the raw readout over the active region of the array; the residual
  background of each pair's difference, the largest |block median| / that level, must
  not exceed the limit (a PLACEHOLDER), noise-aware.

Inputs: data/IMG_RAD_11_background_systematics_simmed_data/
IMG_RAD_11_<requirement>_<instrument>_<case>_chop<N>.fits (N = 1-4), listed in
config/config_file_IMG_RAD_11_background_systematics_data_states.yaml; parameters and
limits in config/config_file_IMG_RAD_11_background_systematics_observing.yaml. Plots
and characterization products go to
results/IMG_RAD_11_background_systematics_analysis_results/; verdicts per run and a
summary table to the log.
"""

import datetime
import logging

import modules.backbone_img_rad_11_bckgrd as chop
from modules import analysis_common
from modules.config_common import load_observing_config
from modules.helpers import setup_logging
from modules.paths import project_root

CHECKS = {
    "METIS-1098": chop.metis_1098_check,
    "METIS-5481": chop.metis_5481_check,
}


def main():
    """Run the IMG-RAD-11 analysis for each data state (requirement, instrument,
    case)."""

    stem = project_root()
    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/IMG_RAD_11_bkgd_sys_logs/"
    log_file_name = (
        log_dir
        + "log_IMG_RAD_11_analysis_background_systematics_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # observing parameters: common, then IMG-RAD-11's (analysis parameters, limits)
    observing_config = load_observing_config(
        stem, "config/config_file_IMG_RAD_11_background_systematics_observing.yaml"
    )
    saturation_frac = float(observing_config["img_rad_11"]["saturation_frac"])

    # data states: one per run (defaults + per-run overrides)
    data_states = analysis_common.load_data_states(
        stem,
        "config/config_file_IMG_RAD_11_background_systematics_data_states.yaml",
        path_keys=("file_names", "results_write_dir"),
    )

    results = []
    for state in data_states:
        logging.info("==================================================")
        result = chop.populate_run(state, observing_config)

        # raw readouts below saturation (SAT_ADU written by the SIM)
        for file_name, header in zip(result.file_names, result.headers):
            analysis_common.check_saturation(
                file_name, float(header["SAT_ADU"]), frac=saturation_frac
            )

        # the requirement's check: chop-pair differences
        result = CHECKS[result.req_id](result)
        chop.plot_run(result)

        # outcome of the run
        results.append(chop.log_test_outcome(result))
        # characterization data product (FITS + generated README)
        chop.characterization_product(result)

    chop.log_summary(results)


if __name__ == "__main__":
    main()

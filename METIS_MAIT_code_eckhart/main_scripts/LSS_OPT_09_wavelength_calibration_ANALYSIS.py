"""
Analysis of the LSS-OPT-09 wavelength characterisation frames written by
LSS_OPT_09_wavelength_calibration_SIM.py.

Reqs.:
- Ref. LSS-OPT-09 Wavelength characterisation, E-REP-MPIA-MET-1261 0-2 (19-11-2026),
  Table 1-1 (requirements verified by LSS-OPT-09)

Goal (test description, 1.1): The goal of this test is to establish the wavelength
calibration for the LSS. It includes on-sky measurements using all LSS slits. Laser
lines must be detected with a SNR of at least 50 in all LSS configurations in order to
check the requirement on wavelength calibration.

METIS-1360 (verified by test at subsystem level, applicable to CFO): For long-slit
spectroscopy, the slit position and wavelength calibration shall be known to better
than 1/5th of a resolution element after post-processing, without the need for a
dedicated calibration measurement between observations. As a goal, the intrinsic
position repeatability of the slit masks in CFO-FP2 for the long-slit spectroscopy
mode shall be 0.77 mas PtV (projected on sky) or better in the dispersion direction.

Responsibles: Roy van Boekel (MPIA, test owner), Danny Gasman (MPIA, analyst), Yannis
Argyriou (KU Leuven, template author).

Analysis (stages in modules/backbone_lss_opt_09_wavelength_calibration.py), per LSS
configuration (band, slit): a wavelength solution lambda(row) per slit segment from
the laser lines of the calibration frame; the laser lines of the later observation
frame placed with that solution (no new calibration); METIS-1360 PASS if every line
is within 1/5 of a resolution element (its FWHM) of its laser wavelength, noise-aware.
Also logged: the goal (slit shift between the two frames <= 0.77 mas PtV), the test
goal LINE-SNR (every laser line at S/N >= 50), and the calibration's residuals,
leave-one-out errors and deviation from the true wavelength map. The reference frames
(all 15 configurations) give the verdicts for the instrument as simulated; the pass /
fail frames (observation frame shifted) check that the analysis recovers the injected
truth (EXPECTED).

Inputs: data/LSS_OPT_09_wavelength_calibration_simmed_data/
LSS_OPT_09_<METIS-1360|ALL-SLITS>_<band>_<slit>_<case>.fits, listed in
config/config_file_LSS_OPT_09_wavelength_calibration_data_states.yaml; parameters and
limits in config/config_file_LSS_OPT_09_wavelength_calibration_observing.yaml. Plots
go to results/LSS_OPT_09_wavelength_calibration_analysis_results/; verdicts per run
and a summary table to the log.

Each run also writes a characterization data product, what the run measured
(characterization_LSS-OPT-09_<run>.fits and its generated README .md, in the results
directory; modules/characterization.py).
"""

import datetime
import logging

import modules.backbone_lss_opt_09_wavelength_calibration as wav
from modules import analysis_common
from modules.config_common import load_observing_config
from modules.helpers import setup_logging
from modules.paths import project_root


def main():
    """Run the LSS-OPT-09 analysis for each data state (one LSS configuration each)."""

    stem = project_root()
    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/LSS_OPT_09_wavelength_calibration_logs/"
    log_file_name = (
        log_dir
        + "log_LSS_OPT_09_analysis_wavelength_calibration_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # observing parameters: common, then LSS-OPT-09's (analysis parameters, limits)
    observing_config = load_observing_config(
        stem, "config/config_file_LSS_OPT_09_wavelength_calibration_observing.yaml"
    )
    saturation_frac = float(observing_config["lss_opt_09"]["saturation_frac"])

    # data states: one per run (defaults + per-run overrides)
    data_states = analysis_common.load_data_states(
        stem,
        "config/config_file_LSS_OPT_09_wavelength_calibration_data_states.yaml",
        path_keys=("file_name_abs", "results_write_dir"),
    )

    results = []
    for state in data_states:
        logging.info("==================================================")
        result = wav.populate_run(state, observing_config)

        # raw readout below saturation (SAT_ADU written by the SIM)
        analysis_common.check_saturation(
            result.file_name, float(result.header["SAT_ADU"]), frac=saturation_frac
        )

        # wavelength solution per slit segment from the calibration frame
        result = wav.wavelength_calibration(result)
        # the observation frame's lines placed with it (no new calibration)
        result = wav.apply_solution(result)
        # error <= 1/5 resolution element (METIS-1360); goal; S/N >= 50
        result = wav.metis_1360_check(result)
        wav.plot_run(result)
        # characterization data product (FITS + generated README)
        wav.characterization_product(result)

        # outcome of the run
        results.append(wav.log_test_outcome(result))

    wav.log_summary(results)


if __name__ == "__main__":
    main()

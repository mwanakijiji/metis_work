"""
Analysis of the LSS-OPT-10 spectral resolving power frames written by
LSS_OPT_10_spectral_resolving_power_SIM.py.

Reqs.:
- Ref. LSS-OPT-10 Spectral resolving power, E-REP-MPIA-MET-1262 0-2 (19-11-2026),
  Table 1-1 (requirements verified by LSS-OPT-10)

Goal (test description, 1.1): The goal of this test is to measure the width of the
spectral resolution element by measuring the unresolved lines with the LSS and
analysing the line profile.

METIS-1222 (verified by test at System level, applicable to LSS): Mid-infrared ELT
Imager and Spectrograph (METIS) shall provide low-resolution (R >= 200) spectroscopy
over the entire L, M, and N bands in one setting each.

Responsibles: Roy van Boekel (MPIA, test owner), Danny Gasman (MPIA, analyst), Yannis
Argyriou (KU Leuven, template author). Pre-requisites: functional alignment complete,
WCU functional test complete, LSS-OPT-01, LSS-OPT-02, LSS-OPT-09 (wavelength
characterisation: here the SIM's WAVELENGTH_MAP stands in for it).

Analysis (stages in modules/backbone_lss_opt_10_resolving_power.py), per band's WCU
laser long-slit frame (BCKGD_SUBTED): slit columns, n_segments segments along the
slit, the laser lines of each segment's spectrum fitted with a box*Gaussian line
profile; R = lambda / FWHM, with the dispersion from WAVELENGTH_MAP; METIS-1222 PASS if
every line in every segment has R >= 200 (noise-aware), FAIL if any is significantly
below, else INCONCLUSIVE (also if an expected laser line is missing). The reference
frames (one per band) give METIS-1222 for the instrument as simulated; the pass / fail
frames (lines widened to the injected R) check that the analysis recovers the
injected truth (EXPECTED).

Inputs: data/LSS_OPT_10_spectral_resolving_power_simmed_data/
LSS_OPT_10_METIS-1222_<band>_<case>.fits, listed in
config/config_file_LSS_OPT_10_resolving_power_data_states.yaml; parameters and limits
in config/config_file_LSS_OPT_10_resolving_power_observing.yaml. Plots go to
results/LSS_OPT_10_spectral_resolving_power_analysis_results/, with per run a
characterization data product (characterization_LSS-OPT-10_<run>.fits and its
generated README .md: R summary, per-line fits, slit spectrum;
modules/characterization.py); verdicts per run and a summary table to the log.
"""

import datetime
import logging

import modules.backbone_lss_opt_10_resolving_power as res
from modules import analysis_common
from modules.config_common import load_observing_config
from modules.helpers import setup_logging
from modules.paths import project_root


def main():
    """Run the LSS-OPT-10 analysis for each data state (one laser frame each)."""

    stem = project_root()
    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/LSS_OPT_10_resolving_power_logs/"
    log_file_name = (
        log_dir
        + "log_LSS_OPT_10_analysis_resolving_power_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # observing parameters: common, then LSS-OPT-10's (analysis parameters, limits)
    observing_config = load_observing_config(
        stem, "config/config_file_LSS_OPT_10_resolving_power_observing.yaml"
    )
    saturation_frac = float(observing_config["lss_opt_10"]["saturation_frac"])

    # data states: one per run (defaults + per-run overrides)
    data_states = analysis_common.load_data_states(
        stem,
        "config/config_file_LSS_OPT_10_resolving_power_data_states.yaml",
        path_keys=("file_name_abs", "results_write_dir"),
    )

    results = []
    for state in data_states:
        logging.info("==================================================")
        result = res.populate_run(state, observing_config)

        # raw readout below saturation (SAT_ADU written by the SIM)
        analysis_common.check_saturation(
            result.file_name, float(result.header["SAT_ADU"]), frac=saturation_frac
        )

        # laser line widths -> R, per line and slit segment
        result = res.measure_lines(result)
        # R >= 200 at every line (METIS-1222)
        result = res.metis_1222_check(result)
        res.plot_run(result)
        # characterization data product (FITS + generated README)
        res.characterization_product(result)

        # outcome of the run
        results.append(res.log_test_outcome(result))

    res.log_summary(results)


if __name__ == "__main__":
    main()

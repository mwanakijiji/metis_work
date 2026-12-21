"""
Analysis of the IMG-OPT-08 ADC chromatic behaviour frames written by
IMG_OPT_08_adc_chromatic_behaviour_SIM.py.

Reqs.:
- Ref. IMG-OPT-08 ADC chromatic behaviour, E-REP-MPIA-MET-1238 0-2 (17-11-2026),
  Table 1-1 (requirements verified by IMG-OPT-08)

Goal (test description, 1.1): The goal of this test is to measure the chromatic
behaviour of the two Atmospheric Dispersion Correctors (ADCs) during system-level AIT
in Leiden with the IMG. [...] The chromatic behaviour of the ADCs is then quantified
with measurements of the recorded PSF centroids versus wavelength filter, compared to
the nominal ADC performance.

METIS-2757 (verified by test at Observatory level, best effort in Leiden): METIS ADC
correction shall be better than 3% rms.

Responsibles: Roy van Boekel (MPIA, test owner), Eckhart Spalding (ETH Zurich,
analyst), Yannis Argyriou (KU Leuven, template author).

Analysis (stages in modules/backbone_img_opt_08_adc_chromatic.py), per ADC frame (one
band, one of the two ADCs, conjugated to ZD 25 and 41 deg) and its band's ADC-out
baseline (WCU lasers through the pinhole in the LSS slit): the laser spots' centroids
along the slit; the ADC displacement x_ADC - x_out per line vs. the nominal one
(nominal_adc in the observing config: a PLACEHOLDER); METIS-2757 PASS if the rms of
the residual (mean removed) / the nominal dispersion span is <= 0.03 (noise-aware),
FAIL if significantly above, else INCONCLUSIVE (also if a laser line is missing). Only
the along-slit component of the ADC residual is measurable in the LSS. The 'nominal'
frames (each ADC exactly at its nominal displacement) give METIS-2757 for the
instrument as simulated; the pass / fail frames check that the analysis recovers the
injected truth (EXPECTED).

Inputs: data/IMG_OPT_08_adc_chromatic_simmed_data/, listed in
config/config_file_IMG_OPT_08_adc_chromatic_data_states.yaml; parameters, limit and
the nominal ADC placeholder in
config/config_file_IMG_OPT_08_adc_chromatic_observing.yaml.
Plots go to results/IMG_OPT_08_adc_chromatic_analysis_results/, with per run a
characterization data product (characterization_IMG-OPT-08_<run>.fits and its
generated README .md; modules/characterization.py); verdicts per run and a summary
table to the log.
"""

import datetime
import logging

import modules.backbone_img_opt_08_adc_chromatic as adc
from modules import analysis_common
from modules.config_common import load_observing_config
from modules.helpers import setup_logging
from modules.paths import project_root


def main():
    """Run the IMG-OPT-08 analysis for each data state (one ADC frame each)."""

    stem = project_root()
    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/IMG_OPT_08_adc_chromatic_logs/"
    log_file_name = (
        log_dir
        + "log_IMG_OPT_08_analysis_adc_chromatic_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # observing parameters: common, then IMG-OPT-08's (analysis parameters, limits,
    # nominal ADC placeholder)
    observing_config = load_observing_config(
        stem, "config/config_file_IMG_OPT_08_adc_chromatic_observing.yaml"
    )
    saturation_frac = float(observing_config["img_opt_08"]["saturation_frac"])

    # data states: one per ADC frame (defaults + per-run overrides)
    data_states = analysis_common.load_data_states(
        stem,
        "config/config_file_IMG_OPT_08_adc_chromatic_data_states.yaml",
        path_keys=("file_name_abs", "baseline_file_abs", "results_write_dir"),
    )

    results = []
    for state in data_states:
        logging.info("==================================================")
        result = adc.populate_run(state, observing_config)

        # raw readouts below saturation (SAT_ADU written by the SIM)
        for file_name in (result.file_name, result.baseline_file):
            analysis_common.check_saturation(
                file_name, float(result.header["SAT_ADU"]), frac=saturation_frac
            )

        # spot centroids along the slit, ADC frame and ADC-out baseline
        result = adc.measure_spots(result)
        # residual vs. nominal ADC displacement <= 3% rms (METIS-2757)
        result = adc.metis_2757_check(result)
        adc.plot_run(result)
        # characterization data product (FITS + generated README)
        adc.characterization_product(result)

        # outcome of the run
        results.append(adc.log_test_outcome(result))

    adc.log_summary(results)


if __name__ == "__main__":
    main()

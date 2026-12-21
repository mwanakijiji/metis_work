"""
Analysis of the IMG-RAD-08 point vs. extended slope frames written by
IMG_RAD_08_point_vs_extended_slope_SIM.py.

Requirement (ID TBD), slope stability: The measured SED slopes (corrected for the
intrinsic spectrum of the source and after processing) should be constant to less than
3%, averaged over a spectral segment, for independent measurements of extended and
point sources of the same intrinsic slope and placed at the same position in the IMG
FOV.

Point source: the WCU pinhole; extended source: the WCU flat (FP mask open), in the
filters of the segment (short-L, Lp, Br_alpha). One run per case (reference, pass,
fail): the pinhole's (aperture-corrected) and the flat's rates per filter, their
slopes d ln(rate) / d ln(lambda), and |slope_extended / slope_point - 1| vs. 3%
(modules/backbone_img_rad_08_point.py). Pass/fail is decided in
backbone_img_rad_08_point.slope_stability_check and logged per run, with its
consistency with the injected truth, in log_test_outcome; log_summary tabulates the
runs. FYI plots of the slopes: results/IMG_RAD_08_point_vs_extended_slope_analysis_
results/slopes_<case>.png and slopes_summary.png.

Each run also writes a characterization data product, what the run measured
(characterization_IMG-RAD-08_<run>.fits and its generated README .md, in the results
directory; modules/characterization.py).
"""

import datetime

import modules.backbone_img_rad_08_point as slope
from modules import analysis_common
from modules.config_common import load_observing_config
from modules.helpers import setup_logging
from modules.paths import project_root


def main():
    """Run the IMG-RAD-08 analysis for each data state (one per case)."""

    stem = project_root()
    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/IMG_RAD_08_point_vs_extended_slope_logs/"
    log_file_name = (
        log_dir
        + "log_IMG_RAD_08_analysis_point_vs_extended_slope_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # observing parameters: common, then IMG-RAD-08's (analysis parameters, limits)
    observing = load_observing_config(
        stem, "config/config_file_IMG_RAD_08_point_vs_extended_slope_observing.yaml"
    )
    saturation_frac = float(observing["img_rad_08"]["saturation_frac"])

    data_states = analysis_common.load_data_states(
        stem,
        "config/config_file_IMG_RAD_08_point_vs_extended_slope_data_states.yaml",
        path_keys=("data_dir", "results_write_dir"),
    )

    results = []
    for state in data_states:
        result = slope.populate_run(state, observing)

        # raw readouts below saturation (SAT_ADU written by the SIM)
        for file_name in list(result.point_files.values()) + list(
            result.extended_files.values()
        ):
            analysis_common.check_saturation(
                file_name, float(result.header["SAT_ADU"]), frac=saturation_frac
            )

        result = slope.measure_fluxes(result)
        result = slope.fit_slopes(result)
        result = slope.slope_stability_check(result)
        slope.plot_run(result)
        # characterization data product (FITS + generated README)
        slope.characterization_product(result)
        results.append(slope.log_test_outcome(result))

    slope.plot_summary(results, results[0].results_dir if results else stem)
    slope.log_summary(results)


if __name__ == "__main__":
    main()

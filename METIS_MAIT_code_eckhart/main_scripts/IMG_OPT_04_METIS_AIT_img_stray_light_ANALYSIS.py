"""
Does some simple analysis of simulated images written out by the sim
notebook.

Each run also writes a characterization data product, what the run measured
(characterization_IMG-OPT-04_<run>.fits and its generated README .md, in the results
directory; modules/characterization.py).
"""

import datetime
import logging
import os

from astropy.io import fits

import modules.backbone_img_opt_04_stray_light as sl
import modules.stray_light_common as slc
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe, setup_logging
from modules.paths import project_root
from modules.psf_grid_prep import load_fits_data

# Analyze data for the IMG-OPT-04 stray light test

# Reqs.:
# - Ref. Overleaf doc
#   IMG_OPT_04_Test_Description_In_Field_Straylight_and_Ghosts
#
# 1. METIS-1189: The maximum allowed stray light irradiance from an
# in-field source shall be less than 0.1 % of the peak irradiance in the
# focal planes of the IMG. Hereby, stray light contains scattering from
# opto-mechanical surfaces in Mid-infrared ELT Imager and Spectrograph
# (METIS).

# 2. METIS-1429: The maximum allowed stray light irradiance in the
# CFO-FP2 plane from an in-field source positioned in the METIS input
# focal plane shall be less than 0.06 % of the peak irradiance. The
# maximum allowed stray light irradiance in the IMG-LM and IMG-N
# detector planes from an in-field source positioned in the CFO-FP2
# plane shall be less than 0.04% of the peak irradiance.

# 3. METIS-9522: After data reduction and calibration, the flux in
# optical artefacts and ghosts shall be less than the 3-sigma thermal
# background noise for one hour of observations and for the respective
# spatial scale of the ghost, i.e. point-source-like ghosts shall
# contain less flux than the point-source sensitivity limit; extended
# ghosts shall contain less flux than the surface brightness limit for
# that extension. This shall hold when the brightness of the celestial
# source causing the artefact(s) corresponds to the saturation limit in
# the fastest full-frame operation.

# Pass/fail of each requirement is decided in one function per requirement
# (backbone_img_opt_04_stray_light.metis_1189_1429_check, .metis_9522_check), and
# the outcome of the whole test in backbone_img_opt_04_stray_light.log_test_outcome


def main():
    """Run the IMG-OPT-04 stray light analysis for each data state."""

    stem = project_root()
    # config file with the data states (i.e., how to analyze each PSF),
    # incl. file names
    data_states_config_file = (
        stem + "config/config_file_IMG_OPT_04_stray_light_data_states.yaml"
    )
    # config file with the coordinates guesses for the PSFs
    coords_guesses_config_file = (
        stem + "config/config_file_IMG_04_stray_light_coords_guesses.yaml"
    )

    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/IMG_04_stray_light_analysis_logs/"
    log_file_name = (
        log_dir
        + "log_IMG_04_stray_light_analysis_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # common observing parameters (filters, pixel scales, ...), with the IMG-OPT-04
    # ones (sensitivities, ...) on top
    observing_config = load_observing_config(
        stem, "config/config_file_IMG_04_stray_light_observing.yaml"
    )

    # config file with data states incl. data file names
    data_states_config = load_config_and_pipe(
        config_file_choice=data_states_config_file, print_one_line=False
    )

    # loop over each data state (corresponding to one FITS image)
    for data_state in data_states_config[
        "data_states"
    ]:  # [0:1]: # if just for a small test

        # Resolve relative paths against the project stem
        file_name = data_state["file_name"]
        if not os.path.isabs(file_name):
            file_name = os.path.join(stem, file_name)
        data_state["file_absname"] = file_name
        logging.info("==================================================")
        logging.info("Processing file: %s", file_name)

        data_readout, _ = load_fits_data(file_name, hdu_index="BCKGD_SUBTED")

        # injected truth from the SIM primary header, if there (absent for real data)
        with fits.open(file_name, memmap=False) as hdul:
            header_primary = hdul[0].header.copy()
        if "REQ_ID" in header_primary:
            logging.info(
                "Simulated data: %s case %s, injected %s = %s -> expected %s",
                header_primary["REQ_ID"],
                header_primary.get("CASE"),
                header_primary.get("REQ_QTY"),
                header_primary.get("INJ_VAL"),
                header_primary.get("EXPECTED"),
            )

        # init the result object
        result = slc.StrayLightResult(
            file_absname=file_name,
            filter_name=data_state["filter_name"],
            detector=data_state["detector"],
            image=data_readout,
            results_dir=sl.RESULTS_DIR_IMG_04,
        )

        # shared stray-light stages (stray_light_common)

        # populate object with data state info
        result = slc.populate_result_obj_info(
            result, data_state, observing_config=observing_config
        )

        # center on the real PSF
        result = slc.centroid_2passes_oversample(
            result_obj=result,
            config_coords_guesses_file_name=coords_guesses_config_file,
        )

        # make the mask for the real PSF
        result = slc.stray_light_mask_real(
            result_obj=result, observing_config=observing_config
        )

        # segment the remaining light; method/params can be set per data state
        # (see slc.SEGMENTATION_METHODS and slc.SEGMENTATION_DEFAULT_PARAMS)
        segmentation_method = data_state.get("segmentation_method", "combined")
        if segmentation_method == "combined":
            # weighted combination of all methods (weights and vote fraction N from the
            # data state)
            result = slc.stray_light_segmentation_combined(
                result,
                weights=data_state.get("segmentation_weights"),
                vote_fraction=data_state.get("segmentation_vote_fraction"),
                params=data_state.get("segmentation_params"),
            )
        else:
            result = slc.stray_light_segmentation(
                result,
                method=segmentation_method,
                params=data_state.get("segmentation_params"),
            )

        # IMG-OPT-04 stages

        # sort out the segments into different spatial scales, keeping track of
        # illumination, and measure what the requirements are tested against
        result = sl.stray_light_brightness_spectrum(
            result_obj=result, observing_config=observing_config
        )

        # pass/fail of each requirement
        result = sl.metis_1189_1429_check(result)
        result = sl.metis_9522_check(result)

        # outcome of the whole test
        result = sl.log_test_outcome(result)

        # characterization data product (FITS + generated README)
        sl.characterization_product(result, sim_header=header_primary)


if __name__ == "__main__":
    main()

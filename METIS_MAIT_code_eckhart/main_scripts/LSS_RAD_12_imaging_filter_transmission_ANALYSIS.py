"""
Analysis of the LSS-RAD-12 imaging filter transmission frames written by
LSS_RAD_12_imaging_filter_transmission_SIM.py.

Reqs.:
- Ref. LSS-RAD-12 Imaging Filter Transmission, E-PRO-MPIA-MET-NNNN 0-2 (20-11-2026),
  Table 1-1 (requirements verified by LSS-RAD-12)

Goal (test description, 1.1): The primary goal of this test is to verify the IMG
filter transmission curves using the LSS. Ideally the WCU flux is accurately known for
each wavelength and its contribution can be removed from the measured signal to extract
a normalized filter transmission curve. Since it is very unlikely that this will be the
case during AIT, a more practical approach is to divide the signal measured for
different IMG filters and compare to the "noiseless" transmission curves acquired in
the lab.

1. METIS-2595 (verified by test at Observatory, best effort in Leiden): METIS shall
provide relative photometric accuracy, after calibration, of better than 1% across 80%
(radial) of the field of view (FOV). This requirement applies to sources which have
been detected at S/N >= 100. (The on-sky absolute flux calibration part of the text is
struck out in the test description.)

2. METIS-2757 (verified by test at Observatory, best effort in Leiden): RSRF accuracy
less than 3%.

3. METIS-3849 (verified by test at subsystem level, best effort in Leiden): The
out-of-band transmission of the imager filters shall be 1e-4 over the wavelength range
where the detector is sensitive, so that the external background originating from
outside the science band remains <=1% of the background inside the science band for
most filters. In addition, the filters IB4.05 and CO_ref shall have a transmission of
1e-5 on the red side of their passband, to ensure optimal performance in APP
coronagraphy. Note that for the narrowest L-band filters (H2O-ice, PAH 3.3, PAH 3.3
ref, Bracket Alpha, Bracket alpha ref) the out-of-band leakage may be up to approx. 10%
of the in-band background.

Responsibles: Roy van Boekel (MPIA, test owner), Danny Gasman (MPIA, analyst), Yannis
Argyriou (KU Leuven, template author). Pre-requisite: functional alignment complete.

Analysis (ported from D. Gasman's LSS_RAD_12_imaging_filter_transmission.ipynb; the
stages are in modules/backbone_lss_rad_12_filter_transmission.py):
- long-slit runs (Table 1-4 steps 1-15, one per step, vs. its band's *_spec filter:
  full_L step 1, full_M step 12, full_N step 1): the filter / *_spec ratio of the
  frames (BCKGD_SUBTED / (DIT x BB_APER), so steps behind MASK06 compare with OPEN
  ones) against the ratio of the lab transmission curves (IRDB TC_filter_*.dat) on
  the per-pixel wavelength map the SIM writes (WAVELENGTH_MAP, the notebook's
  lambdaMap_<band>.dat), inside the slit:
  - in band: measured / lab ratio within in_band_deviation (10%, the notebook's
    value) of 1 in every wavelength row (FILTER-RATIO, the test goal),
  - out of band: the leakage <= 1e-4 (1e-3 for the narrowest L-band filters; 1e-5 on
    the red side of IB_4.05 and CO_ref) (METIS-3849);
- imaging runs (Table 1-4 steps 16-30, one per LM filter, pinhole grid): the spots'
  aperture photometry within 80% of the FoV at S/N >= 100 deviates by <= 1% from the
  brightest (METIS-2595; not for N: no N-band WCU grid);
- METIS-2757 (RSRF accuracy) is not evaluated here (IMG-RAD-07 METIS-3291).

Inputs: data/LSS_RAD_12_imaging_filter_transmission_simmed_data/
LSS_RAD_12_FILTER-FRAMES_<band>_reference_step<NN>_<filter>.fits (long slit) and
LSS_RAD_12_FOV-FRAMES_img_<filter>_reference_step<NN>.fits (imaging), listed in
config/config_file_LSS_RAD_12_filter_transmission_data_states.yaml; parameters and
limits in config/config_file_LSS_RAD_12_filter_transmission_observing.yaml. Plots go to
results/LSS_RAD_12_imaging_filter_transmission_analysis_results/; verdicts per run and
a summary table to the log.

Each run also writes a characterization data product, what the run measured
(characterization_LSS-RAD-12_<run>.fits and its generated README .md, in the results
directory; modules/characterization.py).
"""

import datetime
import logging

import modules.backbone_lss_rad_12_filter_transmission as filt
from modules import analysis_common
from modules.config_common import load_observing_config
from modules.helpers import setup_logging
from modules.paths import project_root


def main():
    """Run the LSS-RAD-12 analysis for each data state (ratio and FoV runs)."""

    stem = project_root()
    now = datetime.datetime.now()

    # initialize logging
    log_dir = stem + "logs/LSS_RAD_12_filter_transmission_logs/"
    log_file_name = (
        log_dir
        + "log_LSS_RAD_12_analysis_filter_transmission_"
        + now.strftime("%Y-%m-%d_%H-%M-%S")
        + ".txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)

    # observing parameters: common, then LSS-RAD-12's (analysis parameters, limits)
    observing_config = load_observing_config(
        stem, "config/config_file_LSS_RAD_12_filter_transmission_observing.yaml"
    )
    saturation_frac = float(observing_config["lss_rad_12"]["saturation_frac"])

    # data states: one per run (defaults + per-run overrides)
    data_states = analysis_common.load_data_states(
        stem,
        "config/config_file_LSS_RAD_12_filter_transmission_data_states.yaml",
        path_keys=("file_name_abs", "spec_file_name_abs", "results_write_dir"),
    )

    results = []
    for state in data_states:
        logging.info("==================================================")
        result = filt.populate_run(state, observing_config)

        # raw readout below saturation (SAT_ADU written by the SIM)
        analysis_common.check_saturation(
            result.file_name, float(result.header["SAT_ADU"]), frac=saturation_frac
        )

        if state["kind"] == "ratio":
            # filter / *_spec ratio vs. lab, in band and out of band
            result = filt.measure_filter_ratio(result, observing_config)
            result = filt.filter_ratio_check(result)
            result = filt.metis_3849_check(result)
        else:
            # photometry of the pinhole grid across the FoV
            result = filt.metis_2595_check(result)
        filt.plot_run(result)
        # characterization data product (FITS + generated README)
        filt.characterization_product(result)

        # outcome of the run
        results.append(filt.log_test_outcome(result))

    filt.log_summary(results)


if __name__ == "__main__":
    main()

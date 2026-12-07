"""
Make simulated data for the LSS-OPT-09 wavelength characterisation test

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
Argyriou (KU Leuven, template author). Pre-requisites: functional alignment complete,
WCU functional test complete, LSS-OPT-01 (FOV and dispersed slit position), LSS-OPT-02
(geometric distortion), LSS-OPT-03 (PSF image quality), LSS-OPT-08 (slit width). The
instrument configuration (1.5) and test sequence are not given yet: the set-ups below
are placeholders. The on-sky part of the test is not simulated.

Configurations: every LSS slit (A-19_0, B-28_6, C-38_1, D-57_1, E-114_2) in each band
(wcu_lss_l, wcu_lss_m, wcu_lss_n; the modes' default ADC and detector readout modes),
one instrument set-up each, WCU lamp 'laser'. The lines are the WCU lasers as in
LSS-OPT-10 (modules/lss_common.py): fixed L 3.39 um, the N-band lasers 8.0-12.4 um,
and the tunable laser set to several lines across the L and M traces (PLACEHOLDERS:
its tuning range is not known).

Per configuration, two independent laser frames, a calibration frame and a later
observation frame (between which METIS-1360 allows no new calibration), and two
independent lamp-off frames (dark_1, dark_2):
- CALIB_BCKGD_SUBTED extension: calibration frame - dark_1 (the ANALYSIS fits its
  wavelength solution to it);
- the observation frame, in the usual layout (BCKGD_SUBTED = raw - dark_2,
  RAW_READOUT, BACKGROUND = dark_2):
  - reference: unmodified (same slit position as the calibration frame);
  - pass / fail (the requirement's set-ups, the default slit of each band): the
    signal (observation frame - dark_1) shifted along the dispersion (the slit not
    back at the calibration's position; backbone_lss_opt_09_wavelength_calibration.
    shift_rows) so that the largest wavelength error, |shift| / FWHM [px] over the
    lines, is the injected value (shift_for_error, with the lines' FWHM from the
    LSS-OPT-10 line fits of the signal), + dark_1;
- WAVELENGTH_MAP extension (rsrf_common.wavelength_map_hdu): the true wavelength of
  every pixel (to identify the lines, and to check the solution).
Files: LSS_OPT_09_<requirement>_<band>_<slit>_<case>.fits, requirement METIS-1360
(default slits: reference, pass, fail) or ALL-SLITS (the other slits: reference).
Primary header: REQ_ID, CASE, EXPECTED, REQ_LIM, INJ_VAL, ... (pass / fail), the
injected shift (SHIFT_PX), the laser lines in the band (LASERS), the ScopeSim laser
line FWHM (LINEFWHM), the band, slit and readout mode, SAT_ADU and PEAKFRAC.
"""

import datetime
import logging

from astropy.io import fits

import modules.backbone_lss_opt_09_wavelength_calibration as wav
import modules.backbone_lss_opt_10_resolving_power as lines_mod
from modules import lss_common, rsrf_common, sim_common
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_LSS_WAVE,
    COLOR_LSS_WAVE,
    pipeline_stage,
)

TEST_PREFIX = "LSS_OPT_09"


def calib_hdu(frame):
    """CALIB_BCKGD_SUBTED extension: the calibration frame - dark_1."""
    hdu = fits.ImageHDU(frame.astype("float32"), name="CALIB_BCKGD_SUBTED")
    hdu.header["COMMENT"] = "Calibration laser frame - dark_1 (wavelength solution)"
    return hdu


@pipeline_stage(
    name="simulate_lss_opt_09_wavecal",
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="SIM WCU laser calibration + observation frames, observation shifted",
)
def simulate_wavecal(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    For the set-up's LSS configuration: calibration and observation laser frames; the
    reference file (observation frame unmodified) and, if the requirement has cases,
    per case the observation signal shifted along the dispersion to the injected
    wavelength error (see the module docstring).

    OUTPUTS:
    - list[str]: written files
    """
    cfg = ctx.observing["lss_opt_09"]
    band = ctx.instrument["band"]
    (calib, obs), dark_1, dark_2, header = lss_common.lamp_frames(
        ctx.metis, ctx.instrument, n_laser=2
    )
    obs_signal = obs - dark_1
    lam_hdu = rsrf_common.wavelength_map_hdu(
        ctx.metis, obs.shape, ctx.det_key, sim_common.IRDB_DIR
    )
    lasers = lss_common.in_band_lasers(
        ctx.metis,
        lam_hdu.header["WAVEMIN"],
        lam_hdu.header["WAVEMAX"],
        cfg["laser_edge_um"],
    )
    nominal, _ = lines_mod.measure_frame_lines(
        obs_signal,
        lam_hdu.data.astype(float),
        cfg,
        cfg["gain_e_per_adu"][band],
        int(ctx.instrument["ndit"]),
        n_segments=1,
    )
    if not nominal:
        raise RuntimeError(f"{band}: no laser line found in the observation frame")
    fwhm_px = [d["fwhm_px"] for d in nominal]
    slit = str(ctx.metis.cmds["!OBS.slit"])
    logging.info(
        "%s %s %s: lasers in band %s um; lines at %s um, FWHM %s px",
        req_key,
        band,
        slit,
        lasers,
        [round(d["lam_um"], 4) for d in nominal],
        [round(f, 2) for f in fwhm_px],
    )
    common = [
        ("BANDSET", band, "Band"),
        ("SLIT", slit, "LSS slit"),
        ("WCU_LAMP", "laser", "WCU lamp"),
        ("LASERS", ",".join(f"{v:.4f}" for v in lasers), "Laser lines in band (um)"),
        (
            "LINEFWHM",
            lss_common.laser_line_fwhm_um(ctx.metis),
            "ScopeSim laser line FWHM (um)",
        ),
        (
            "DET_MODE",
            str(ctx.metis.cmds["!OBS.detector_readout_mode"]),
            "Detector readout mode",
        ),
    ]
    extra = [calib_hdu(calib - dark_1), lam_hdu]
    written = [
        sim_common.write_case_file(
            ctx.out_dir,
            ctx.test_prefix,
            req_key,
            ctx.instrument,
            "reference",
            "",
            obs,
            dark_2,
            header,
            [
                ("REQ_ID", req_cfg.get("req_id", req_key), "Requirement simulated"),
                ("CASE", "reference", "Unmodified observation frame"),
                ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
                ("SHIFT_PX", 0.0, "Injected shift along the dispersion (px)"),
            ]
            + common,
            extra_hdus=extra,
            saturation_adu=ctx.saturation_adu,
        )
    ]
    if "cases" not in req_cfg:
        return written
    expected = sim_common.check_cases(req_key, req_cfg)
    for case, case_cfg in req_cfg["cases"].items():
        inj = float(case_cfg["inject"]["max_error_res_el"])
        shift = wav.shift_for_error(fwhm_px, inj)
        logging.info(
            "%s %s %s: max error %.3g resolution elements -> shift %.4f px",
            req_key,
            band,
            case,
            inj,
            shift,
        )
        written.append(
            sim_common.write_case_file(
                ctx.out_dir,
                ctx.test_prefix,
                req_key,
                ctx.instrument,
                case,
                "",
                dark_1 + wav.shift_rows(obs_signal, shift),
                dark_2,
                header,
                sim_common.requirement_cards(
                    req_key,
                    req_cfg,
                    case,
                    case_cfg["inject"],
                    expected[case],
                    ctx.simver,
                )
                + [("SHIFT_PX", shift, "Injected shift along the dispersion (px)")]
                + common,
                extra_hdus=extra,
                saturation_adu=ctx.saturation_adu,
            )
        )
    return written


# requirement key (in the scenario config) -> function writing its simulated data
SIMULATORS = {"METIS-1360": simulate_wavecal, "ALL-SLITS": simulate_wavecal}


@pipeline_stage(
    name="generate_lss_opt_09_sim",
    depends_on=("simulate_lss_opt_09_wavecal",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="Generate wavelength-calibration sims",
)
def main():
    """Generate LSS-OPT-09 wavelength calibration simulations (all slits, L, M, N)."""
    stem = project_root()
    out_dir = stem + "data/LSS_OPT_09_wavelength_calibration_simmed_data/"

    now = datetime.datetime.now()
    sim_common.start_sim_logging(
        stem,
        "LSS_OPT_09_wavelength_calibration_logs",
        "LSS_OPT_09_wavelength_calibration",
        now,
    )
    logging.info("Simmed file output directory: %s", out_dir)
    sim_common.setup_scopesim()

    # common observing parameters, then LSS-OPT-09's (line finding and fitting, shared
    # with the ANALYSIS so that the injection is in the measured quantity)
    observing = load_observing_config(
        stem, "config/config_file_LSS_OPT_09_wavelength_calibration_observing.yaml"
    )
    scenario = load_config_and_pipe(
        config_file_choice=stem
        + "config/config_file_LSS_OPT_09_wavelength_calibration_SIM.yaml",
        print_one_line=False,
    )
    sim_common.run_scenario(scenario, SIMULATORS, observing, out_dir, TEST_PREFIX)


if __name__ == "__main__":
    main()

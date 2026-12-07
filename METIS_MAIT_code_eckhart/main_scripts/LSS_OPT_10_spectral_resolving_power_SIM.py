"""
Make simulated data for the LSS-OPT-10 spectral resolving power test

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
WCU functional test complete, LSS-OPT-01 (FOV and ghosts), LSS-OPT-02 (geometric
distortion), LSS-OPT-09 (wavelength characterisation). The instrument configuration
(test description 1.5) and test sequence are not given yet: the set-ups below are
placeholders.

Unresolved lines: the WCU lasers (IRDB metis_wcu_config.yaml; ScopeSim WCUSource lamp
'laser', which is all lasers at once; see
https://irdb.readthedocs.io/en/latest/METIS/docs/example_notebooks/METIS_WCU.html):
fixed L 3.39 um, fixed M 5.26 um (outside the LSS M trace, 4.5-5.2 um), the N-band
lasers at 8.0, 9.0, 10.4, 11.5 and 12.4 um ("for AIT only"), and the tunable QCL
(default 4.68-4.77 um). With only one fixed line in L and none in the M trace, the
tunable laser is set to several lines across the L and M traces (tunable_laser_um in
the scenario config). These lines are PLACEHOLDERS: the QCL's real tuning range is not
known (the IRDB page calls its model "not much more than a preliminary place holder").
In N it is moved out of the band. ScopeSim's laser lines are Gaussians of sigma = 2 x
spectral_bin_width (FWHM 2.4 nm in the LSS modes), so they are not quite unresolved
(R ~ 1400 at 3.39 um): the R measured is a lower limit to the instrument's (LINEFWHM
card; the ANALYSIS also logs R corrected for it).

Per band (one instrument set-up each: wcu_lss_l, wcu_lss_m, wcu_lss_n, with the modes'
default slits (C-38_1, C-38_1, D-57_1) and detector readout modes (slow,
low_capacity); one setting each, as METIS-1222 says): a laser frame and two
independent lamp-off frames (dark_1, dark_2). The signal is laser frame - dark_1, and:
- reference: the unmodified laser frame (CASE 'reference', no EXPECTED),
- pass / fail: the signal's lines widened to the injected resolving power (the
  scenario's cases, on either side of R = 200), in the quantity the ANALYSIS measures
  (backbone_lss_opt_10_resolving_power.broaden_lines: the FWHM of the fitted
  box*Gaussian line model, lambda / (R x dispersion)), added to dark_1.
Files: LSS_OPT_10_METIS-1222_<band>_<case>.fits, the usual layout (header-only
primary, BCKGD_SUBTED = raw - dark_2, RAW_READOUT, BACKGROUND = dark_2), plus the
WAVELENGTH_MAP extension (rsrf_common.wavelength_map_hdu). Primary header: REQ_ID,
CASE, EXPECTED, REQ_LIM, INJ_VAL, ... (pass / fail), the laser lines expected in the
band (LASERS, um), the ScopeSim laser line FWHM (LINEFWHM, um), the lowest nominal R
of the lines before injection (NOMRMIN), the lamp, slit, readout mode, SAT_ADU and
PEAKFRAC.
"""

import datetime
import logging

import modules.backbone_lss_opt_10_resolving_power as res
from modules import lss_common, rsrf_common, sim_common
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_LSS_RES,
    COLOR_LSS_RES,
    pipeline_stage,
)

TEST_PREFIX = "LSS_OPT_10"


@pipeline_stage(
    name="simulate_lss_opt_10_resolving_power",
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    label="SIM WCU laser long-slit frames, lines widened to R_inj",
)
def simulate_resolving_power(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    For the set-up's band: the reference laser frame, and per case (pass, fail) the
    signal (laser - dark_1) with its lines widened to the injected resolving power
    (broaden_lines on the whole-slit line fits of the signal), + dark_1; dark_2 as
    BACKGROUND (see the module docstring).

    OUTPUTS:
    - list[str]: written files
    """
    cfg = ctx.observing["lss_opt_10"]
    band = sim_common.instrument_tag(ctx.instrument)
    (laser,), dark_1, dark_2, header = lss_common.lamp_frames(ctx.metis, ctx.instrument)
    signal = laser - dark_1
    lam_hdu = rsrf_common.wavelength_map_hdu(
        ctx.metis, laser.shape, ctx.det_key, sim_common.IRDB_DIR
    )
    lasers = lss_common.in_band_lasers(
        ctx.metis,
        lam_hdu.header["WAVEMIN"],
        lam_hdu.header["WAVEMAX"],
        cfg["laser_edge_um"],
    )
    nominal, _ = res.measure_frame_lines(
        signal,
        lam_hdu.data.astype(float),
        cfg,
        cfg["gain_e_per_adu"][band],
        int(ctx.instrument["ndit"]),
        n_segments=1,
    )
    if not nominal:
        raise RuntimeError(f"{band}: no laser line found in the signal")
    r_nominal = [
        res.resolving_power(d["lam_um"], d["fwhm_px"], d["dlam_dpx"]) for d in nominal
    ]
    logging.info(
        "%s %s: lasers in band %s um; nominal lines at %s um, R %s",
        req_key,
        band,
        lasers,
        [round(d["lam_um"], 4) for d in nominal],
        [round(r) for r in r_nominal],
    )
    props = ctx.instrument.get("properties") or {}
    common = [
        ("BANDSET", band, "Band (instrument set-up)"),
        ("WCU_LAMP", "laser", "WCU lamp"),
        ("LASERS", ",".join(f"{v:.4f}" for v in lasers), "Laser lines in band (um)"),
        (
            "LINEFWHM",
            lss_common.laser_line_fwhm_um(ctx.metis),
            "ScopeSim laser line FWHM (um)",
        ),
        ("NOMRMIN", float(min(r_nominal)), "Lowest nominal R of the lines"),
        ("SLIT", str(props.get("!OBS.slit", ctx.metis.cmds["!OBS.slit"])), "LSS slit"),
        (
            "DET_MODE",
            str(ctx.metis.cmds["!OBS.detector_readout_mode"]),
            "Detector readout mode",
        ),
    ]
    written = [
        sim_common.write_case_file(
            ctx.out_dir,
            ctx.test_prefix,
            req_key,
            ctx.instrument,
            "reference",
            "",
            laser,
            dark_2,
            header,
            [
                ("REQ_ID", req_cfg.get("req_id", req_key), "Requirement simulated"),
                ("CASE", "reference", "Unmodified laser frame"),
                ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
            ]
            + common,
            extra_hdus=[lam_hdu],
            saturation_adu=ctx.saturation_adu,
        )
    ]
    expected = sim_common.check_cases(req_key, req_cfg)
    for case, case_cfg in req_cfg["cases"].items():
        r_inj = float(case_cfg["inject"]["resolving_power"])
        broadened, info = res.broaden_lines(signal, nominal, r_inj)
        for line in info:
            logging.info(
                "%s %s %s: %.4f um, R %.0f -> %.0f (sigma_add %.2f px, rows %s)",
                req_key,
                band,
                case,
                line["lam_um"],
                line["R_nominal"],
                r_inj,
                line["sigma_add_px"],
                line["rows"],
            )
        written.append(
            sim_common.write_case_file(
                ctx.out_dir,
                ctx.test_prefix,
                req_key,
                ctx.instrument,
                case,
                "",
                dark_1 + broadened,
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
                + common,
                extra_hdus=[lam_hdu],
                saturation_adu=ctx.saturation_adu,
            )
        )
    return written


# requirement key (in the scenario config) -> function writing its simulated data
SIMULATORS = {"METIS-1222": simulate_resolving_power}


@pipeline_stage(
    name="generate_lss_opt_10_sim",
    depends_on=("simulate_lss_opt_10_resolving_power",),
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    label="Generate resolving-power sims",
)
def main():
    """Generate LSS-OPT-10 spectral resolving power simulations (L, M, N)."""
    stem = project_root()
    out_dir = stem + "data/LSS_OPT_10_spectral_resolving_power_simmed_data/"

    now = datetime.datetime.now()
    sim_common.start_sim_logging(
        stem,
        "LSS_OPT_10_resolving_power_logs",
        "LSS_OPT_10_spectral_resolving_power",
        now,
    )
    logging.info("Simmed file output directory: %s", out_dir)
    sim_common.setup_scopesim()

    # common observing parameters, then LSS-OPT-10's (line finding and fitting, shared
    # with the ANALYSIS so that the injection is in the measured quantity)
    observing = load_observing_config(
        stem, "config/config_file_LSS_OPT_10_resolving_power_observing.yaml"
    )
    scenario = load_config_and_pipe(
        config_file_choice=stem
        + "config/config_file_LSS_OPT_10_resolving_power_SIM.yaml",
        print_one_line=False,
    )
    sim_common.run_scenario(scenario, SIMULATORS, observing, out_dir, TEST_PREFIX)


if __name__ == "__main__":
    main()

"""
Make simulated data for the IMG-OPT-08 ADC chromatic behaviour test

Reqs.:
- Ref. IMG-OPT-08 ADC chromatic behaviour, E-REP-MPIA-MET-1238 0-2 (17-11-2026),
  Table 1-1 (requirements verified by IMG-OPT-08)

Goal (test description, 1.1): The goal of this test is to measure the chromatic
behaviour of the two Atmospheric Dispersion Correctors (ADCs) during system-level AIT
in Leiden with the IMG. This is done by taking exposures with the WCU in the broad band
point source configuration and the IMG narrow band filters as well as using the
longslit modes. The chromatic behaviour of the ADCs is then quantified with
measurements of the recorded PSF centroids versus wavelength filter, compared to the
nominal ADC performance.

METIS-2757 (verified by test at Observatory level, best effort in Leiden): METIS ADC
correction shall be better than 3% rms.

Responsibles: Roy van Boekel (MPIA, test owner), Eckhart Spalding (ETH Zurich,
analyst), Yannis Argyriou (KU Leuven, template author). Pre-requisites: functional
alignment complete, WCU functional test complete, IMG-OPT-01 FOV and ghost
measurements, IMG-OPT-02 PSF image quality, IMG installed, IMG functional test complete.

This first version uses the long-slit modes only (not the IMG narrow-band filters):
the WCU lasers through the WCU pinhole (pinhole_lm, 7.5 mas, inside every LSS slit),
so each laser line is a spot, at its wavelength's row and at its position along the
slit (column). METIS has two ADCs, conjugated to zenith distances of 25 and 41 deg
(IRDB METIS.yaml), used in L and M (none in N): set-ups wcu_lss_l and wcu_lss_m with
the default slit (C-38_1), PPS-CFO2 with its _WCU PSF kernel, WCU lamp 'laser', the
laser lines as in LSS-OPT-09/10 (tunable laser settings are PLACEHOLDERS).

ScopeSim models one ADC (const_90) as a flat transmission only, with no dispersion, so
the SIM injects the ADC's chromatic displacement along the slit
(backbone_img_opt_08_adc_chromatic.shift_along_slit): per row (wavelength), the nominal
displacement d_nom(lambda) = x_nom,ADC - x_nom,out from the PLACEHOLDER nominal line
locations (nominal_adc in config_file_IMG_OPT_08_adc_chromatic_observing.yaml),
interpolated in wavelength, plus inject x span x a cubic pattern with unit rms over
the lines (the residual METIS-2757 measures: rms / span = inject). Only the along-slit
component is simulated (and measurable in the LSS).

Per band:
- ADC-OUT: one ADC-out baseline frame (!OBS.adc false), the usual layout (BCKGD_SUBTED
  = raw - dark_2, RAW_READOUT, BACKGROUND = dark_2), case reference;
- METIS-2757: per ADC (const_90 in ScopeSim for both, ADC key adc_zd25 / adc_zd41),
  the signal (laser frame - dark_1) shifted along the slit, + dark_1, for the cases
  nominal (inject 0), pass, fail;
- every file: WAVELENGTH_MAP extension (rsrf_common.wavelength_map_hdu).
Files: IMG_OPT_08_ADC-OUT_<band>_adc_out_reference.fits,
IMG_OPT_08_METIS-2757_<band>_adc_zdNN_<case>.fits. Primary header: REQ_ID, CASE,
EXPECTED, REQ_LIM, INJ_VAL, ... (METIS-2757), BANDSET, ADC_KEY, SCOPEADC, SLIT,
LASERS, INJSPAN (span px), NOMPLH, DET_MODE, SAT_ADU and PEAKFRAC.
"""

import datetime
import logging

import numpy as np

import modules.backbone_img_opt_08_adc_chromatic as adc
from modules import lss_common, rsrf_common, sim_common
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_ADC,
    COLOR_ADC,
    pipeline_stage,
)

TEST_PREFIX = "IMG_OPT_08"


def lamp_frames_and_map(ctx):
    """
    Laser frame, dark_1, dark_2, header, the WAVELENGTH_MAP HDU and the in-band lasers
    of the set-up.
    """
    cfg = ctx.observing["img_opt_08"]
    (laser,), dark_1, dark_2, header = lss_common.lamp_frames(
        ctx.metis, ctx.instrument, n_laser=1
    )
    lam_hdu = rsrf_common.wavelength_map_hdu(
        ctx.metis, laser.shape, ctx.det_key, sim_common.IRDB_DIR
    )
    lasers = lss_common.in_band_lasers(
        ctx.metis,
        lam_hdu.header["WAVEMIN"],
        lam_hdu.header["WAVEMAX"],
        cfg["laser_edge_um"],
    )
    return laser, dark_1, dark_2, header, lam_hdu, lasers


def common_cards(ctx, lasers):
    """Header cards of every IMG-OPT-08 file."""
    adc_cmd = ctx.metis.cmds["!OBS.adc"]
    return [
        ("BANDSET", ctx.instrument["band"], "Band"),
        ("ADC_KEY", ctx.instrument["adc_key"], "ADC (nominal_adc key)"),
        ("SCOPEADC", str(adc_cmd), "ScopeSim !OBS.adc (transmission only)"),
        ("SLIT", str(ctx.metis.cmds["!OBS.slit"]), "LSS slit"),
        ("WCU_LAMP", "laser", "WCU lamp"),
        ("LASERS", ",".join(f"{v:.4f}" for v in lasers), "Laser lines in band (um)"),
        (
            "DET_MODE",
            str(ctx.metis.cmds["!OBS.detector_readout_mode"]),
            "Detector readout mode",
        ),
        ("NOMPLH", True, "Nominal ADC performance is a placeholder"),
    ]


@pipeline_stage(
    name="simulate_img_opt_08_adc_out",
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="SIM WCU laser + pinhole, LSS, ADC out (baseline)",
)
def simulate_adc_out(ctx, req_key, req_cfg):
    """
    The band's ADC-out baseline: the laser frame, unmodified (reference).

    OUTPUTS:
    - list[str]: written files
    """
    laser, _, dark_2, header, lam_hdu, lasers = lamp_frames_and_map(ctx)
    logging.info("%s %s: lasers in band %s um", req_key, ctx.instrument["band"], lasers)
    return [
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
                ("REQ_ID", req_cfg.get("req_id", "none"), "Requirement simulated"),
                ("CASE", "reference", "ADC-out baseline, unmodified"),
                ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
            ]
            + common_cards(ctx, lasers),
            extra_hdus=[lam_hdu],
            saturation_adu=ctx.saturation_adu,
        )
    ]


@pipeline_stage(
    name="simulate_img_opt_08_adc",
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="SIM WCU laser + pinhole, LSS, ADC in: nominal + injected residual",
)
def simulate_adc(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    For the set-up's band and ADC: per case, the laser signal shifted along the slit
    by the nominal ADC displacement plus the injected residual (module docstring).

    OUTPUTS:
    - list[str]: written files
    """
    cfg = ctx.observing["img_opt_08"]
    band, adc_key = ctx.instrument["band"], ctx.instrument["adc_key"]
    laser, dark_1, dark_2, header, lam_hdu, lasers = lamp_frames_and_map(ctx)
    signal = laser - dark_1
    table = adc.nominal_table(cfg["nominal_adc"], band, adc_key, cfg["match_tol_um"])
    span = adc.dispersion_span(cfg["nominal_adc"], band, adc_key)
    lam_nom = list(table)
    unmatched = [
        v for v in lasers if adc.match_nominal(v, table, cfg["match_tol_um"]) is None
    ]
    if unmatched:
        logging.warning(
            "! ------- %s %s: lasers %s um have no nominal location",
            band,
            adc_key,
            unmatched,
        )
    cols = adc.spot_columns(signal, cfg)
    lam_rows = adc.lines_mod.row_wavelengths(lam_hdu.data.astype(float), cols)
    logging.info(
        "%s %s %s: lasers %s um; nominal displacement %s px (span %.4f px); spot "
        "columns %s-%s",
        req_key,
        band,
        adc_key,
        lasers,
        {round(k, 4): round(v["d_nom"], 4) for k, v in table.items()},
        span,
        cols[0],
        cols[-1],
    )
    expected = sim_common.check_cases(req_key, req_cfg)
    written = []
    for case, case_cfg in req_cfg["cases"].items():
        inj = float(case_cfg["inject"]["residual_rms_frac"])
        shift = adc.displacement_per_row(
            lam_rows, lam_nom, [v["d_nom"] for v in table.values()], inj, span, lam_nom
        )
        logging.info(
            "%s %s %s %s: residual rms / span %.3g -> row shifts %.4f to %.4f px",
            req_key,
            band,
            adc_key,
            case,
            inj,
            np.min(shift),
            np.max(shift),
        )
        written.append(
            sim_common.write_case_file(
                ctx.out_dir,
                ctx.test_prefix,
                req_key,
                ctx.instrument,
                case,
                "",
                dark_1 + adc.shift_along_slit(signal, shift),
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
                + [("INJSPAN", float(span), "Nominal dispersion span (px)")]
                + common_cards(ctx, lasers),
                extra_hdus=[lam_hdu],
                saturation_adu=ctx.saturation_adu,
            )
        )
    return written


# requirement key (in the scenario config) -> function writing its simulated data
SIMULATORS = {"ADC-OUT": simulate_adc_out, "METIS-2757": simulate_adc}


@pipeline_stage(
    name="generate_img_opt_08_sim",
    depends_on=("simulate_img_opt_08_adc_out", "simulate_img_opt_08_adc"),
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="Generate ADC chromatic behaviour sims",
)
def main():
    """Generate IMG-OPT-08 ADC chromatic behaviour simulations (L, M; both ADCs)."""
    stem = project_root()
    out_dir = stem + "data/IMG_OPT_08_adc_chromatic_simmed_data/"

    now = datetime.datetime.now()
    sim_common.start_sim_logging(
        stem, "IMG_OPT_08_adc_chromatic_logs", "IMG_OPT_08_adc_chromatic_SIM", now
    )
    logging.info("Simmed file output directory: %s", out_dir)
    logging.info(
        "! -- nominal ADC performance (nominal_adc in the observing config) is a "
        "PLACEHOLDER; ScopeSim's ADC has no dispersion: it is injected"
    )
    sim_common.setup_scopesim()

    # common observing parameters, then IMG-OPT-08's (nominal ADC placeholder, spot
    # finding; shared with the ANALYSIS so that the injection is in the measured
    # quantity)
    observing = load_observing_config(
        stem, "config/config_file_IMG_OPT_08_adc_chromatic_observing.yaml"
    )
    scenario = load_config_and_pipe(
        config_file_choice=stem
        + "config/config_file_IMG_OPT_08_adc_chromatic_SIM.yaml",
        print_one_line=False,
    )
    sim_common.run_scenario(scenario, SIMULATORS, observing, out_dir, TEST_PREFIX)


if __name__ == "__main__":
    main()

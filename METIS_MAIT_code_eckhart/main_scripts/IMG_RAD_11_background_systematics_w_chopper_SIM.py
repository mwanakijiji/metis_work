"""
Make simulated data for the IMG-RAD-11 background subtraction with chopper test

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

Responsibles: Roy van Boekel (MPIA, test owner), Eckhart Spalding (ETH Zurich,
analyst), Yannis Argyriou (KU Leuven, template author).

How the chopper is emulated: ScopeSim's ChopNodCombiner effect (IRDB demo
demo_chopping_and_nodding) only returns the combined image (shifted copies of one
readout, already subtracted), not a readout per chop position. Instead, the WCU
pinhole is moved to each chop position (sim_common.set_fpmask_shift, arcsec on sky, as
IMG-OPT-01's dithers), with an independent readout per position. The chop pattern is a
square (chop_positions): positions 1-4 at (+/-side/2, +/-side/2), in order around the
square, so consecutive positions are one throw (= side) apart and each is side / sqrt(2)
from the centre (amplitude). LIMITATION: in ScopeSim the background is the same at
every chop position (the real chopper changes the optical path, and with it the
thermal background); a chop-dependent background is injected by hand (METIS-5481).

What is simulated (config/config_file_IMG_RAD_11_background_systematics_SIM.yaml;
set-ups Lp: pinhole_lm, PPS-CFO2, wcu_img_lm; N2: pinhole_n, SPM-N, wcu_img_n):

- METIS-1098 (simulate_metis_1098): per case, the chop square with the injected throw
  as its side (pass 5.5", near 5.0", fail 4.0"; limit >= 4.9", i.e. 5.0" with a 0.1"
  tolerance); per chop position, the WCU pinhole PSF (BB aperture open), written as
  IMG_RAD_11_METIS-1098_<instrument>_<case>_chop<N>.fits, with BACKGROUND an
  independent dark with the BB aperture closed (the dedicated background).
- METIS-5481 (simulate_metis_5481): frames without PSF, the WCU BB aperture closed
  (WCU-BB-APER-MASK CLOSED: the pinhole then sees the 300 K integrating sphere, like
  the mask around it, so there is no PSF; the thermal background of the WCU, CFO and
  imager is unchanged), one independent readout per chop position (pinhole shifted
  there; shared by all cases). Per case, a background tilt (a linear ramp in x, mean 0
  over the active region) is added to the frames at gradient_positions, scaled
  (backbone_img_rad_11_bckgrd.tilt_for_residual) so that the largest |block median| of
  a chop-pair difference / the background level, residual_frac (what the ANALYSIS
  measures), is the injected value (pass below, fail above the PLACEHOLDER limit);
  written as IMG_RAD_11_METIS-5481_<instrument>_<case>_chop<N>.fits, BACKGROUND an
  independent closed-aperture dark.

Primary header: the requirement and injected truth (REQ_ID, CASE, EXPECTED, REQ_QTY,
REQ_LIM, PASS_IF, INJ_VAL, REQ_PLH, SIMVER; see modules/sim_common.py), the chop
position (CHOPPOS, CHOPX, CHOPY in arcsec), the true THROW and AMPLITUDE (arcsec), the
BB aperture (BB_APER), and for METIS-5481 the tilt (GRAD_INJ, ADU; 0 if none) and the
background level (BKG_LEV). Usual layout: BCKGD_SUBTED, RAW_READOUT, BACKGROUND.
"""

import datetime
import logging

import numpy as np

from modules import backbone_img_rad_11_bckgrd as chop
from modules import sim_common
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_CHOP,
    COLOR_CHOP,
    pipeline_stage,
)

TEST_PREFIX = "IMG_RAD_11"
OBSERVING_CONFIG = "config/config_file_IMG_RAD_11_background_systematics_observing.yaml"

# chop positions 1-4, in units of side / 2, in order around the square
SQUARE_CORNERS = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])


def chop_positions(side_arcsec):
    """
    Chop positions (x, y) [arcsec] of the square of side side_arcsec centred on 0, in
    order around it: consecutive positions are side_arcsec (the throw) apart, each is
    side_arcsec / sqrt(2) (the amplitude) from the centre.
    """
    return SQUARE_CORNERS * float(side_arcsec) / 2.0


def chop_cards(num, pos, side_arcsec):
    """Header cards of a chop position: CHOPPOS, CHOPX, CHOPY, THROW, AMPLITUDE."""
    return [
        ("CHOPPOS", int(num), "Chop position (1-4, around the square)"),
        ("CHOPX", float(pos[0]), "Chop offset x (arcsec; WCU pinhole shift)"),
        ("CHOPY", float(pos[1]), "Chop offset y (arcsec; WCU pinhole shift)"),
        ("THROW", float(side_arcsec), "True chop throw (arcsec)"),
        ("AMPLITUD", float(side_arcsec) / np.sqrt(2.0), "True chop amplitude (arcsec)"),
    ]


@pipeline_stage(
    name="simulate_rad_11_chop_frames",
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="SIM chopped pinhole PSF frames (square, injected throw)",
)
def simulate_metis_1098(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    Simulated data for METIS-1098 (chop throw >= 5 arcsec): per case, the WCU pinhole
    PSF at each chop position of the square whose side is the injected throw (one
    independent readout each, BB aperture open), with an independent closed-aperture
    dark as BACKGROUND.

    OUTPUTS:
    - list[str]: written files
    """
    expected = sim_common.check_cases(req_key, req_cfg)
    _, dark_2 = ctx.darks()
    tag = sim_common.instrument_tag(ctx.instrument)
    written = []
    for case, case_cfg in req_cfg["cases"].items():
        inject = case_cfg["inject"]
        side = float(inject["throw"])
        cards = sim_common.requirement_cards(
            req_key, req_cfg, case, inject, expected[case], ctx.simver
        )
        for num, pos in enumerate(chop_positions(side), start=1):
            sim_common.set_fpmask_shift(ctx.metis, pos)
            raw, header = sim_common.readout_frame(ctx.metis, 1.0, ctx.instrument)
            written.append(
                sim_common.write_case_file(
                    ctx.out_dir,
                    ctx.test_prefix,
                    req_key,
                    ctx.instrument,
                    case,
                    f"_chop{num}",
                    raw,
                    dark_2,
                    header,
                    cards
                    + chop_cards(num, pos, side)
                    + [("BB_APER", 1.0, "WCU BB aperture (1 = open)")],
                    saturation_adu=ctx.saturation_adu,
                )
            )
        logging.info(
            "%s %s case %s: chop square of side %.3f arcsec (amplitude %.3f arcsec)",
            req_key,
            tag,
            case,
            side,
            side / np.sqrt(2.0),
        )
    sim_common.set_fpmask_shift(ctx.metis, (0.0, 0.0))
    return written


@pipeline_stage(
    name="simulate_rad_11_blocked_frames",
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="SIM chopped closed-aperture frames (no PSF) + injected background tilt",
)
def simulate_metis_5481(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    Simulated data for METIS-5481 (thermal background measured and subtracted): one
    independent readout with the WCU BB aperture closed (no PSF) per chop position of
    the square of side chop_side_arcsec (shared by all cases), and per case a background
    tilt added to the frames at gradient_positions, scaled so that residual_frac (the
    largest |block median| of a chop-pair difference / the background level, as
    backbone_img_rad_11_bckgrd.metis_5481_check measures it) is the injected value.

    OUTPUTS:
    - list[str]: written files
    """
    expected = sim_common.check_cases(req_key, req_cfg)
    _, dark_2 = ctx.darks()
    side = float(req_cfg["chop_side_arcsec"])
    cfg = chop.analysis_config(ctx.observing)  # shared with the ANALYSIS
    block_px = int(cfg["block_px"])
    tilt_at = {int(p) for p in req_cfg.get("gradient_positions", [2])}
    frames = []
    for num, pos in enumerate(chop_positions(side), start=1):
        sim_common.set_fpmask_shift(ctx.metis, pos)
        frame, header = sim_common.readout_frame(ctx.metis, 0.0, ctx.instrument)
        frames.append((num, pos, frame, header))
    sim_common.set_fpmask_shift(ctx.metis, (0.0, 0.0))
    mask = chop.active_region(
        frames[0][2], cfg["mask_frac_of_median"], cfg["mask_erosion_px"]
    )
    level = chop.background_level(frames[0][2], mask)
    logging.info(
        "%s: closed-aperture background level %.5g ADU (median over the active region)",
        req_key,
        level,
    )
    written = []
    for case, case_cfg in req_cfg["cases"].items():
        inject = case_cfg["inject"]
        tilt, amplitude = chop.tilt_for_residual(
            frames[0][2].shape, mask, block_px, level, float(inject["residual_frac"])
        )
        cards = sim_common.requirement_cards(
            req_key, req_cfg, case, inject, expected[case], ctx.simver
        )
        logging.info(
            "%s case %s: tilt amplitude %.4g ADU at chop position(s) %s (residual_frac "
            "%.3g)",
            req_key,
            case,
            amplitude,
            sorted(tilt_at),
            float(inject["residual_frac"]),
        )
        for num, pos, frame, header in frames:
            tilted = num in tilt_at
            written.append(
                sim_common.write_case_file(
                    ctx.out_dir,
                    ctx.test_prefix,
                    req_key,
                    ctx.instrument,
                    case,
                    f"_chop{num}",
                    frame + tilt if tilted else frame,
                    dark_2,
                    header,
                    cards
                    + chop_cards(num, pos, side)
                    + [
                        ("BB_APER", 0.0, "WCU BB aperture (0 = closed: no PSF)"),
                        (
                            "GRAD_INJ",
                            float(amplitude) if tilted else 0.0,
                            "Injected background tilt amplitude (ADU)",
                        ),
                        ("BKG_LEV", level, "Background level, chop pos. 1 (ADU)"),
                    ],
                    saturation_adu=ctx.saturation_adu,
                )
            )
    return written


# requirement key (in the scenario config) -> function writing its simulated data
SIMULATORS = {
    "METIS-1098": simulate_metis_1098,
    "METIS-5481": simulate_metis_5481,
}


@pipeline_stage(
    name="generate_background_systematics_sim",
    depends_on=("simulate_rad_11_chop_frames", "simulate_rad_11_blocked_frames"),
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="Generate chopper background sims",
)
def main():
    """
    Generate IMG-RAD-11 background subtraction with chopper simulations, one set per
    requirement, instrument and case, as set in the scenario config.
    """
    stem = project_root()
    out_dir = stem + "data/IMG_RAD_11_background_systematics_simmed_data/"

    now = datetime.datetime.now()
    sim_common.start_sim_logging(
        stem, "IMG_RAD_11_bkgd_sys_logs", "IMG_RAD_11_background_systematics", now
    )
    logging.info("Simmed file output directory: %s", out_dir)
    logging.info(
        "! ------- IMG-RAD-11: chopping is emulated by shifting the WCU pinhole (one "
        "readout per chop position); ScopeSim's background does not change with the "
        "chop position, so a chop-dependent background is injected by hand "
        "(METIS-5481)"
    )
    sim_common.setup_scopesim()

    observing = load_observing_config(stem, OBSERVING_CONFIG)
    scenario = load_config_and_pipe(
        config_file_choice=stem
        + "config/config_file_IMG_RAD_11_background_systematics_SIM.yaml",
        print_one_line=False,
    )
    sim_common.run_scenario(scenario, SIMULATORS, observing, out_dir, TEST_PREFIX)


if __name__ == "__main__":
    main()

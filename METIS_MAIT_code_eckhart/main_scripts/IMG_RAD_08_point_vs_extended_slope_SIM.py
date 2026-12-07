"""
Make simulated data for the IMG-RAD-08 point vs. extended source slope test

Reqs.:
- Ref. IMG-RAD-08 Point vs. extended slope

1. (requirement ID TBD) Slope stability: The measured SED slopes (corrected for the
intrinsic spectrum of the source and after processing) should be constant to less than
3%, averaged over a spectral segment, for independent measurements of extended and
point sources of the same intrinsic slope and placed at the same position in the IMG
FOV.

What is simulated (config/config_file_IMG_RAD_08_point_vs_extended_slope_SIM.yaml; LM
only, the N masks are TBD): the SED slope of a source is measured from its fluxes in
the filters of a spectral segment (short-L, Lp, Br_alpha: 3.29-4.06 um), so per filter
one WCU set-up (wcu_img_lm, pupil mask PPS-CFO2 with its _WCU PSF kernel, an ND filter
per filter against saturation, DIT tuned by sim_common.run_scenario to stay below
saturation), with both sources from the WCU, so of the same intrinsic spectrum (the
WCU black body through the integrating sphere):
- point source: the WCU pinhole (FP mask pinhole_lm), black-body aperture fully open
  (IMG_RAD_08_SLOPE-STABILITY_<filter>_point.fits); its intrinsic segment slope alpha
  = mean d ln f_nu / d ln lambda over the segment (sim_common.wcu_bb_spectrum, ~1.05;
  SLOPE_PT card);
- extended source: the WCU flat field (FP mask open), through a second optical train
  with the same filter, ND filter and DIT, its black-body aperture reduced
  (flat_aperture: the flat is ~20x brighter per pixel than the pinhole's peak; the BB
  aperture scales the BB flux by a constant, so it is grey; BB_APER card) so the raw
  flat peaks at <= flat_target_frac of saturation. Written as:
  - reference: the flat as simulated (..._<filter>_reference_flat.fits);
  - pass / fail: the flat's signal (flat - its dark_1) times the tilt factor
    (lambda_c / ref_wave)**delta of the filter (central wavelength lambda_c from
    monochromatic_observing_filters_lm), delta = injected slope_rel_diff x alpha, +
    dark_1 (..._<filter>_<case>_flat.fits). The ANALYSIS fits ln(flux) vs.
    ln(lambda_c) over the segment's filters, so the extended source's slope differs
    from the point source's by delta exactly, i.e. |slope_extended / slope_point - 1|
    = slope_rel_diff (the quantity of the requirement; TILT and FACTOR cards).
Usual layout: header-only primary, BCKGD_SUBTED (raw - dark_2), RAW_READOUT,
BACKGROUND (dark_2; the flat's own darks, FP mask open); requirement and injected
truth in the primary header (REQ_ID, CASE, EXPECTED, REQ_LIM, INJ_VAL), plus LAM_C,
SLOPE_PT, SEG_LMIN / SEG_LMAX, SRC_TYPE (pinhole or flat), BB_APER.

Caveats:
- The tilt is applied per filter at its central wavelength (as the ANALYSIS measures),
  not across each filter's band.
- ScopeSim cannot dither yet, so the pinhole is at the FOV centre only (and the
  ANALYSIS measures the flat there); independent dithered measurements need ScopeSim
  to enable dithering.
"""

import datetime
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from synphot import units as synphot_units

from modules import sim_common
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_PTEXT,
    COLOR_PTEXT,
    pipeline_stage,
)

TEST_PREFIX = "IMG_RAD_08"

DITHER_WARNING = (
    "! ------- ScopeSim does not support dithering yet: the pinhole is simulated at "
    "the FOV centre only (the flat is measured there). Independent (dithered) "
    "measurements need ScopeSim to enable dithering (TODO)."
)


def fnu_jy(spectrum, wave_m):
    """f_nu (Jy) of a synphot spectrum at wave_m (m)."""
    wave = wave_m * u.m  # pylint: disable=no-member
    jansky = u.Jy  # pylint: disable=no-member
    return float(synphot_units.convert_flux(wave, spectrum(wave), jansky).value)


def segment_slope(spectrum, wave_min_m, wave_max_m):
    """
    SED slope averaged over a spectral segment: the mean of d ln f_nu / d ln lambda
    over [wave_min_m, wave_max_m], i.e. ln(f_nu(max) / f_nu(min)) / ln(max / min).
    """
    return float(
        np.log(fnu_jy(spectrum, wave_max_m) / fnu_jy(spectrum, wave_min_m))
        / np.log(wave_max_m / wave_min_m)
    )


def tilt_factor(lam_c_m, ref_wave_m, delta):
    """
    Tilt factor of a filter (lambda_c / ref_wave)**delta: multiplying each filter's
    flux by it changes the slope of ln(flux) vs. ln(lambda_c) by delta.
    """
    return float((float(lam_c_m) / float(ref_wave_m)) ** float(delta))


def flat_aperture(metis, instrument, saturation_adu, target_frac):
    """
    BB aperture (<= 1) for the flat: from a trial readout and a dark (NDIT 1), the
    aperture that puts the raw peak at target_frac x saturation, assuming the signal
    above the dark scales with the aperture (grey). The trial starts at aperture 1
    and is repeated at 1/4 of the aperture while its peak is >= 0.9 x saturation
    (a clipped peak would underestimate the flat's brightness).

    OUTPUTS:
    - float: the aperture
    """
    trial = {**instrument, "ndit": 1}
    dark, _ = sim_common.readout_frame(metis, 0.0, trial)
    dark_level = float(np.median(dark))
    trial_ap = 1.0
    while True:
        lit, _ = sim_common.readout_frame(metis, trial_ap, trial)
        peak = float(np.max(lit))
        if peak < 0.9 * float(saturation_adu) or trial_ap < 1e-4:
            break
        trial_ap /= 4.0
    aperture = min(
        1.0,
        trial_ap
        * (target_frac * float(saturation_adu) - dark_level)
        / (peak - dark_level),
    )
    logging.info(
        "Flat: raw peak %.4g ADU at trial BB aperture %.4g (dark %.4g, saturation "
        "%.4g) -> aperture %.4g",
        peak,
        trial_ap,
        dark_level,
        float(saturation_adu),
        aperture,
    )
    if aperture <= 0:
        raise ValueError("Flat: the dark alone is above the target level")
    return aperture


def plot_frames(plot_dir, frames, label):
    """FYI plot: the background-subtracted frames side by side (central 400 px)."""
    fig, axes = plt.subplots(1, len(frames), figsize=(6 * len(frames), 5.5))
    for axis, (title, frame) in zip(np.atleast_1d(axes), frames.items()):
        rows = slice(frame.shape[0] // 2 - 200, frame.shape[0] // 2 + 200)
        cols = slice(frame.shape[1] // 2 - 200, frame.shape[1] // 2 + 200)
        cut = frame[rows, cols]
        image = axis.imshow(
            cut,
            origin="lower",
            vmin=np.percentile(cut, 1),
            vmax=np.percentile(cut, 99.9),
        )
        fig.colorbar(image, ax=axis, label="counts")
        axis.set_title(title)
    os.makedirs(plot_dir, exist_ok=True)
    file_name = os.path.join(plot_dir, f"fyi_sim_point_vs_extended_{label}.png")
    fig.savefig(file_name, dpi=100, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved FYI plot %s", file_name)


@pipeline_stage(
    name="simulate_rad_08_slope_stability",
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="SIM slope stability: pinhole + WCU flat, pass/fail slope tilts",
)
def simulate_slope_stability(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    Slope stability (point vs. extended source, same FOV position), for one filter of
    the spectral segment: a WCU pinhole frame (aperture open) and a WCU flat (FP mask
    open, a second optical train, BB aperture reduced: flat_aperture), as is
    (reference) and, per case, its signal times the filter's tilt factor
    (lambda_c / ref_wave)**delta, delta = injected slope_rel_diff x alpha (see the
    module docstring).

    OUTPUTS:
    - list[str]: written files
    """
    logging.warning(DITHER_WARNING)
    expected = sim_common.check_cases(req_key, req_cfg)
    seg = req_cfg["segment"]
    wave_min_m = float(seg["wave_min_um"]) * 1e-6
    wave_max_m = float(seg["wave_max_um"]) * 1e-6
    ref_wave_m = float(seg["ref_wave_um"]) * 1e-6
    tag = sim_common.instrument_tag(ctx.instrument)
    lam_c_m = float(
        ctx.observing["monochromatic_observing_filters_lm"][
            ctx.instrument["obs_filter"]
        ]
    )

    # the pinhole's spectrum (WCU black body at aperture 1) and its segment slope
    bb_spec = sim_common.wcu_bb_spectrum(ctx.metis, 1.0)
    alpha = segment_slope(bb_spec, wave_min_m, wave_max_m)
    logging.info(
        "%s: intrinsic segment slope (d ln f_nu / d ln lambda, %.4g-%.4g um) %.5g; "
        "filter central wavelength %.4g um",
        tag,
        wave_min_m * 1e6,
        wave_max_m * 1e6,
        alpha,
        lam_c_m * 1e6,
    )
    common_cards = [
        ("SRC_X", 0.0, "Source x offset from FOV centre (arcsec)"),
        ("SRC_Y", 0.0, "Source y offset from FOV centre (arcsec)"),
        ("DITHER", False, "Dithered (not supported by ScopeSim yet)"),
        ("SEG_LMIN", wave_min_m, "Spectral segment start (m)"),
        ("SEG_LMAX", wave_max_m, "Spectral segment end (m)"),
        ("SEG_LREF", ref_wave_m, "Tilt reference wavelength (m)"),
        ("LAM_C", lam_c_m, "Filter central wavelength (m)"),
        ("SLOPE_PT", alpha, "Intrinsic segment slope dln f_nu/dln lambda"),
    ]
    written = []

    # point source: WCU pinhole, black-body aperture open (not a pass/fail case)
    dark_1, _ = ctx.darks()
    lit, _ = ctx.lit_frame()
    written.append(
        ctx.write_case(
            req_key,
            "point",
            "",
            lit,
            [
                ("REQ_ID", req_cfg["req_id"], "Requirement simulated"),
                ("CASE", "point", "Point source (reference for all cases)"),
                ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
                ("SRC_TYPE", "pinhole", "WCU pinhole"),
                ("BB_APER", 1.0, "WCU BB aperture"),
            ]
            + common_cards,
        )
    )

    # extended source: the WCU flat, same filter / ND / DIT, BB aperture reduced
    flat_cfg = req_cfg["flat"]
    flat_inst = {**ctx.instrument, "fp_mask": flat_cfg["fp_mask"]}
    metis_flat = sim_common.build_optical_train(flat_inst)
    aperture = flat_aperture(
        metis_flat, flat_inst, ctx.saturation_adu, float(flat_cfg["target_frac"])
    )
    flat, flat_header = sim_common.readout_frame(metis_flat, aperture, flat_inst)
    flat_d1, flat_d2 = sim_common.take_darks(metis_flat, flat_inst)
    flat_signal = flat - flat_d1
    flat_cards = common_cards + [
        ("SRC_TYPE", "flat", "WCU flat field (FP mask open)"),
        ("BB_APER", aperture, "WCU BB aperture of the flat (grey)"),
    ]

    def write_flat(case, raw, cards):
        return sim_common.write_case_file(
            ctx.out_dir,
            ctx.test_prefix,
            req_key,
            flat_inst,
            case,
            "_flat",
            raw,
            flat_d2,
            flat_header,
            cards,
            saturation_adu=ctx.saturation_adu,
        )

    written.append(
        write_flat(
            "reference",
            flat,
            [
                ("REQ_ID", req_cfg["req_id"], "Requirement simulated"),
                ("CASE", "reference", "Unmodified flat"),
                ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
                ("TILT", 0.0, "Spectral tilt exponent injected"),
                ("FACTOR", 1.0, "Tilt factor of this filter"),
            ]
            + flat_cards,
        )
    )
    frames = {"point (pinhole) - dark_1": lit - dark_1, "flat - dark_1": flat_signal}
    for case, case_cfg in req_cfg["cases"].items():
        inject = case_cfg["inject"]
        delta = float(inject["slope_rel_diff"]) * alpha
        factor = tilt_factor(lam_c_m, ref_wave_m, delta)
        written.append(
            write_flat(
                case,
                flat_d1 + factor * flat_signal,
                sim_common.requirement_cards(
                    req_key, req_cfg, case, inject, expected[case], ctx.simver
                )
                + flat_cards
                + [
                    ("TILT", delta, "Spectral tilt exponent injected"),
                    ("FACTOR", factor, "Tilt factor of this filter"),
                ],
            )
        )
        logging.info(
            "%s case %s: slope_rel_diff %.4g -> tilt %.5g, factor %.6f at %.4g um",
            tag,
            case,
            float(inject["slope_rel_diff"]),
            delta,
            factor,
            lam_c_m * 1e6,
        )

    if ctx.plot_dir is not None:
        plot_frames(ctx.plot_dir, frames, tag)
    return written


# requirement key (in the scenario config) -> function writing its simulated data
SIMULATORS = {
    "SLOPE-STABILITY": simulate_slope_stability,
}


@pipeline_stage(
    name="generate_point_vs_extended_sim",
    depends_on=("simulate_rad_08_slope_stability",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="Generate point-vs-extended sims",
)
def main():
    """
    IMG-RAD-08 point vs. extended slope simulations: per instrument set-up (filter of
    the spectral segment) in the scenario config, a pinhole frame and WCU flat frames
    (reference and per pass/fail case) (LM only; N masks TBD).
    """
    stem = project_root()
    out_dir = stem + "data/IMG_RAD_08_point_vs_extended_slope_simmed_data/"

    now = datetime.datetime.now()
    sim_common.start_sim_logging(
        stem, "IMG_RAD_08_pt_ext_logs", "IMG_RAD_08_point_vs_extended_slope", now
    )
    logging.info("Simmed file output directory: %s", out_dir)
    logging.warning(DITHER_WARNING)
    sim_common.setup_scopesim()

    observing = load_observing_config(stem)
    scenario = load_config_and_pipe(
        config_file_choice=stem
        + "config/config_file_IMG_RAD_08_point_vs_extended_slope_SIM.yaml",
        print_one_line=False,
    )
    sim_common.log_stub_inputs(scenario)  # N: masks TBD
    sim_common.run_scenario(
        scenario,
        SIMULATORS,
        observing,
        out_dir,
        TEST_PREFIX,
        plot_dir=sim_common.sim_plot_dir(stem, __file__),
    )


if __name__ == "__main__":
    main()

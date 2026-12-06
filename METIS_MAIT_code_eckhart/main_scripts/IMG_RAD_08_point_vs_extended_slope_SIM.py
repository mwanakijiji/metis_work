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
one WCU optical train (wcu_img_lm, FP mask pinhole_lm, pupil mask PPS-CFO2 with its
_WCU PSF kernel, an ND filter per filter against saturation), DIT tuned by
sim_common.run_scenario to stay below saturation, and these frames, all at the FOV
centre:
- point source: the WCU pinhole, black-body aperture fully open
  (IMG_RAD_08_SLOPE-STABILITY_<filter>_point.fits); its intrinsic spectrum is the WCU
  black-body emission at aperture 1 (sim_common.wcu_bb_spectrum), with segment slope
  alpha = mean d ln f_nu / d ln lambda over the segment (~1.05);
- extended source, per case ('pass', 'fail'): the shape of the HL Tau image of the
  IRDB IMG_L_N-examples notebook (ALMA image; reference pixel moved onto the star),
  downloaded with sim.download_example_data if not on disk, else an elliptical disk
  with exponential brightness (ellipse_disk_hdu), with the pinhole's spectrum tilted by
  (lambda / ref_wave)**delta, delta = injected slope_rel_diff x alpha, so that its
  segment slope is alpha x (1 + slope_rel_diff) (the quantity of the requirement:
  |slope_extended / slope_point - 1|); its total flux density at ref_wave (3.82 um,
  the same for every filter and case) is the configured total_flux_jy (natively HL
  Tau is 4.8 mJy, far below the noise). Observed as a ScopeSim Source through the same
  WCU train with the black-body aperture closed
  (IMG_RAD_08_SLOPE-STABILITY_<filter>_<case>_<hltau|ellipse>.fits; requirement and
  injected truth in the primary header: REQ_ID, CASE, EXPECTED, REQ_LIM, INJ_VAL,
  plus TILT, SLOPE_PT, SLOPE_EX, SEG_LMIN/SEG_LMAX).
Usual layout: RAW_READOUT, BACKGROUND (dark_2) and BCKGD_SUBTED (raw - dark_2).

Caveats:
- In WCU modes, ScopeSim (0.11.2, effects/ter_curves.py) applies the WCU source's
  transmission curve to a user Source and adds the WCU background sources (pinhole
  and mask emission). With the aperture closed the pinhole adds ~nothing and the mask
  emission is in the darks too, so the background-subtracted frame is the disk through
  the WCU curve, which is not physical for an astrophysical source.
- ScopeSim cannot dither yet, so both sources are at the FOV centre only; independent
  dithered measurements need ScopeSim to enable dithering.
"""

import datetime
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import scopesim as sim
from astropy import units as u
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from synphot import Empirical1D, SourceSpectrum
from synphot import units as synphot_units

from modules import sim_common
from modules.config_common import counts_per_jy, load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_PTEXT,
    COLOR_PTEXT,
    pipeline_stage,
)

TEST_PREFIX = "IMG_RAD_08"

DITHER_WARNING = (
    "! ------- ScopeSim does not support dithering yet: the point and extended sources "
    "are simulated at the FOV centre only. Independent (dithered) measurements need "
    "ScopeSim to enable dithering (TODO)."
)


def ellipse_disk_hdu(cfg, total_flux_jy):
    """
    Image of an elliptical 'circumstellar disk': exponential brightness
    exp(-r / scale_length) in elliptical radius r, zero outside the ellipse, centred,
    with the major axis at position angle pa_deg (east of north, i.e. from +y towards
    -x) and pixel values in Jy/pixel summing to total_flux_jy.

    INPUTS:
    - cfg (dict): semimajor_arcsec, axis_ratio (b/a), pa_deg, scale_length_arcsec,
      pixel_scale_arcsec, npix
    - total_flux_jy (float): total flux (Jy)

    OUTPUTS:
    - fits.ImageHDU: the image, with a WCS ScopeSim reads (CDELT, CUNIT in deg)
    """
    npix = int(cfg["npix"])
    pix = float(cfg["pixel_scale_arcsec"])
    coords = (np.arange(npix) - (npix - 1) / 2.0) * pix
    x_arcsec, y_arcsec = np.meshgrid(coords, coords)
    pa_rad = np.deg2rad(float(cfg["pa_deg"]))
    # coordinates along the major (u) and minor (v) axes
    u_maj = -x_arcsec * np.sin(pa_rad) + y_arcsec * np.cos(pa_rad)
    v_min = -x_arcsec * np.cos(pa_rad) - y_arcsec * np.sin(pa_rad)
    r_ell = np.hypot(u_maj, v_min / float(cfg["axis_ratio"]))
    image = np.exp(-r_ell / float(cfg["scale_length_arcsec"]))
    image[r_ell > float(cfg["semimajor_arcsec"])] = 0.0
    image *= float(total_flux_jy) / image.sum()

    hdr = fits.Header()
    for i in (1, 2):
        hdr[f"CTYPE{i}"] = ("RA---TAN", "DEC--TAN")[i - 1]
        hdr[f"CUNIT{i}"] = "deg"
        hdr[f"CDELT{i}"] = pix / 3600.0
        hdr[f"CRVAL{i}"] = 0.0
        hdr[f"CRPIX{i}"] = (npix + 1) / 2.0
    hdr["BUNIT"] = "Jy"  # per pixel
    return fits.ImageHDU(data=image, header=hdr)


def hltau_hdu(path, total_flux_jy=None):
    """
    The HL Tau image (extension 1 of path, Jy/pixel), NaNs set to 0, with the reference
    pixel moved onto the star (the brightness peak; it is ~40 px, 0.2", off CRPIX, and
    ScopeSim puts the reference pixel at the FOV centre, where the pinhole is), scaled
    to total_flux_jy (Jy) if not None.

    OUTPUTS:
    - fits.ImageHDU
    """
    with fits.open(path) as hdul:
        ext = hdul[1]
        # pylint: disable-next=no-member
        data, header = ext.data.astype(float), ext.header.copy()
    native = float(np.nansum(data))
    data = np.nan_to_num(data)
    peak = np.unravel_index(np.argmax(gaussian_filter(data, 3)), data.shape)
    logging.info(
        "HL Tau: CRPIX (%s, %s) -> brightness peak (%s, %s)",
        header["CRPIX1"],
        header["CRPIX2"],
        peak[1] + 1,
        peak[0] + 1,
    )
    header["CRPIX1"], header["CRPIX2"] = float(peak[1] + 1), float(peak[0] + 1)
    if total_flux_jy is not None:
        data *= float(total_flux_jy) / native
    logging.info(
        "Extended source: HL Tau image %s, total flux %.4g Jy (native %.4g Jy)",
        path,
        float(data.sum()),
        native,
    )
    return fits.ImageHDU(data=data, header=header)


def load_extended_source(cfg, stem, spectrum, ref_wave_m):
    """
    The extended source: the shape of HL Tau (cfg['hltau_file'] in cfg['download_dir'],
    downloaded there with sim.download_example_data if missing), else (no file, no
    download) the elliptical disk of cfg['ellipse'], with the spectrum `spectrum`
    (e.g. the WCU black body of the pinhole). Normalised so the total flux density at
    ref_wave_m is cfg['total_flux_jy'] (Jy; if null, HL Tau's native flux, or 1 Jy for
    the ellipse).

    OUTPUTS:
    - (fits.ImageHDU, str, float): the image (BUNIT photlam: pixel value x `spectrum`
      = the pixel's flux, so pixel values are its share of the source in units of
      the spectrum's flux density at ref_wave_m; valid for any spectrum with the same
      flux density there, e.g. a tilted one, see tilt_spectrum), its label ('hltau'
      or 'ellipse') and the source's total flux density at ref_wave_m (Jy)
    """
    save_dir = os.path.join(stem, cfg["download_dir"])
    path = os.path.join(save_dir, cfg["hltau_file"])
    if not os.path.exists(path):
        logging.info("%s not found; trying sim.download_example_data", path)
        try:
            os.makedirs(save_dir, exist_ok=True)
            path = str(
                sim.download_example_data(cfg["hltau_file"], save_dir=save_dir)[0]
            )
        except Exception as err:  # pylint: disable=broad-exception-caught
            logging.warning(
                "! ------- HL Tau frame not available (%s: %s); using an elliptical "
                "disk instead",
                type(err).__name__,
                err,
            )
            path = None
    total_flux_jy = cfg.get("total_flux_jy")
    if path is not None and os.path.exists(path):
        label = "hltau"
        hdu = hltau_hdu(path, total_flux_jy)
    else:
        total_flux_jy = 1.0 if total_flux_jy is None else total_flux_jy
        logging.info(
            "Extended source: elliptical disk %s, total flux %.4g Jy",
            cfg["ellipse"],
            total_flux_jy,
        )
        label = "ellipse"
        hdu = ellipse_disk_hdu(cfg["ellipse"], total_flux_jy)
    # hdu is in Jy/pixel at ref_wave_m; ScopeSim multiplies each pixel value (BUNIT
    # photlam, per pixel) by the spectrum, so divide by the spectrum's f_nu there
    jansky = u.Jy  # pylint: disable=no-member
    ref_wave = ref_wave_m * u.m  # pylint: disable=no-member
    spec_jy = float(
        synphot_units.convert_flux(ref_wave, spectrum(ref_wave), jansky).value
    )
    total_jy = float(hdu.data.sum())
    hdu.data = hdu.data / spec_jy
    hdu.header["BUNIT"] = "photlam"
    logging.info(
        "Extended source spectrum: WCU black body, %.4g Jy (per arcsec2 of the WCU) at "
        "%.4g um; source total %.4g Jy there",
        spec_jy,
        ref_wave_m * 1e6,
        total_jy,
    )
    return hdu, label, total_jy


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


def tilt_spectrum(spectrum, ref_wave_m, delta):
    """
    spectrum x (lambda / ref_wave_m)**delta, on the spectrum's wavelength grid: the
    same flux density at ref_wave_m, the slope d ln f / d ln lambda (f_nu or f_lambda)
    changed by delta everywhere.
    """
    wave = spectrum.waveset
    factor = (wave.to(u.m).value / ref_wave_m) ** delta  # pylint: disable=no-member
    return SourceSpectrum(
        Empirical1D, points=wave, lookup_table=spectrum(wave) * factor
    )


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
    planned=True,  # no ANALYSIS yet: drawn dashed
    label="SIM slope stability: pinhole + extended source, pass/fail slope tilts",
)
def simulate_slope_stability(ctx, req_key, req_cfg):  # pylint: disable=too-many-locals
    """
    Slope stability (point vs. extended source, same FOV position), for one filter of
    the spectral segment: a WCU pinhole frame (aperture open; intrinsic spectrum the
    WCU black body, slope alpha over the segment) and, per case, an extended-source
    frame (HL Tau or ellipse, aperture closed) with the black body tilted by
    (lambda / ref_wave)**delta, delta = injected slope_rel_diff x alpha, so its
    segment slope is alpha x (1 + slope_rel_diff) and its flux density at ref_wave is
    unchanged. Both at the FOV centre. The ANALYSIS measures the slopes over the
    segment from the fluxes in all its filters.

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

    # the pinhole's spectrum (WCU black body at aperture 1) and its segment slope
    bb_spec = sim_common.wcu_bb_spectrum(ctx.metis, 1.0)
    alpha = segment_slope(bb_spec, wave_min_m, wave_max_m)
    logging.info(
        "%s: intrinsic segment slope (d ln f_nu / d ln lambda, %.4g-%.4g um) %.5g",
        tag,
        wave_min_m * 1e6,
        wave_max_m * 1e6,
        alpha,
    )
    common_cards = [
        ("SRC_X", 0.0, "Source x offset from FOV centre (arcsec)"),
        ("SRC_Y", 0.0, "Source y offset from FOV centre (arcsec)"),
        ("DITHER", False, "Dithered (not supported by ScopeSim yet)"),
        ("SEG_LMIN", wave_min_m, "Spectral segment start (m)"),
        ("SEG_LMAX", wave_max_m, "Spectral segment end (m)"),
        ("SLOPE_PT", alpha, "Point src segment slope dln f_nu/dln lambda"),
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
                ("SRC_TYPE", "pinhole", "WCU pinhole (BB aperture open)"),
                ("SRC_SPEC", "WCU BB", "Spectrum: WCU BB emission at aperture 1"),
            ]
            + common_cards,
        )
    )

    # extended source: the image, normalised for the pinhole's spectrum at ref_wave
    hdu, label, src_flux = load_extended_source(
        req_cfg["extended_source"], project_root(), bb_spec, ref_wave_m
    )
    logging.warning(
        "! ------- The extended source is observed in a WCU mode: ScopeSim applies the "
        "WCU source's transmission curve to it and adds the WCU background sources"
    )
    # FYI: the source's counts per the common (placeholder) flux-to-ADU conversion
    cnt_per_jy = counts_per_jy(
        ctx.observing,
        ctx.det_key,
        ctx.instrument["dit"],
        ctx.instrument.get("nd_filter"),
    )
    src_cards = [
        ("CNT_JY", cnt_per_jy, "Counts/Jy, common conversion (placeholder)"),
        ("SRC_TYPE", label, "Extended source (BB aperture closed)"),
        ("SRC_FLUX", src_flux, "Total flux density at SRC_LREF (Jy)"),
        ("SRC_LREF", ref_wave_m, "Reference wavelength of SRC_FLUX (m)"),
        ("SRC_SPEC", "WCU BB tilted", "WCU BB at aperture 1 x (l/SRC_LREF)**TILT"),
    ]
    if label == "ellipse":
        ell = req_cfg["extended_source"]["ellipse"]
        src_cards += [
            ("ELL_A", ell["semimajor_arcsec"], "Ellipse semi-major axis (arcsec)"),
            ("ELL_BA", ell["axis_ratio"], "Ellipse axis ratio b/a"),
            ("ELL_PA", ell["pa_deg"], "Ellipse major-axis PA (deg E of N)"),
            ("ELL_H", ell["scale_length_arcsec"], "Exp. scale length (arcsec)"),
        ]

    frames = {"point (pinhole) - dark_1": lit - dark_1}
    for case, case_cfg in req_cfg["cases"].items():
        inject = case_cfg["inject"]
        rel_diff = float(inject["slope_rel_diff"])
        delta = rel_diff * alpha
        spectrum = tilt_spectrum(bb_spec, ref_wave_m, delta)
        source = sim.Source(image_hdu=hdu.copy(), spectra=[spectrum])
        ext_raw, _ = sim_common.readout_frame(
            ctx.metis, 0.0, ctx.instrument, source=source
        )
        slope_ext = segment_slope(spectrum, wave_min_m, wave_max_m)
        written.append(
            ctx.write_case(
                req_key,
                case,
                f"_{label}",
                ext_raw,
                sim_common.requirement_cards(
                    req_key, req_cfg, case, inject, expected[case], ctx.simver
                )
                + common_cards
                + src_cards
                + [
                    ("TILT", delta, "Spectral tilt exponent injected"),
                    (
                        "SLOPE_EX",
                        slope_ext,
                        "Ext src segment slope dln f_nu/dln lambda",
                    ),
                ],
            )
        )
        signal = ext_raw - dark_1
        logging.info(
            "%s case %s: slope_rel_diff %.4g -> tilt %.5g, extended slope %.5g "
            "(point %.5g); extended - dark_1: sum %.4g, max %.4g counts; expected from "
            "the common flux_calibration (placeholder) at SRC_LREF: %.4g counts",
            tag,
            case,
            rel_diff,
            delta,
            slope_ext,
            alpha,
            float(np.sum(signal)),
            float(np.max(signal)),
            src_flux * cnt_per_jy,
        )
        frames[f"extended ({label}, {case}) - dark_1"] = signal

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
    planned=True,  # no ANALYSIS yet: drawn dashed
    label="Generate point-vs-extended sims",
)
def main():
    """
    IMG-RAD-08 point vs. extended slope simulations: per instrument set-up (filter of
    the spectral segment) in the scenario config, a pinhole frame and an
    extended-source frame per pass/fail case (LM only; N masks TBD).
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

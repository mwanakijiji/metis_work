"""
Backbone of the IMG-RAD-08 point vs. extended slope analysis
(IMG_RAD_08_point_vs_extended_slope_ANALYSIS.py).

Requirement (ID TBD), slope stability: The measured SED slopes (corrected for the
intrinsic spectrum of the source and after processing) should be constant to less than
3%, averaged over a spectral segment, for independent measurements of extended and
point sources of the same intrinsic slope and placed at the same position in the IMG
FOV.

Method, per run (one case: the pinhole and the flat in every filter of the segment;
IMG_RAD_08_point_vs_extended_slope_SIM.py):
1. point source (WCU pinhole): centroid near the FOV centre, aperture photometry
   (r_ap_px, background = median in the annulus r_in_px - r_out_px), divided by the
   aperture correction of the filter: the same photometry on the ScopeSim PSF kernel
   (PSF_<PSF_KERN>.fits, at the filter's central wavelength, interpolated between the
   kernel's wavelengths) gives the fraction of the flux it recovers. Without it the
   aperture's chromatic flux loss alone biases the point source's slope by ~2% of
   alpha over the segment;
2. extended source (WCU flat): mean of the background-subtracted flat in the same
   aperture (same FOV position);
3. rates: flux / (DIT x ND transmission x BB aperture) (the flat's BB aperture is
   reduced, by a grey factor);
4. slopes: the slope difference s_extended - s_point is the weighted straight-line
   fit of ln(flat rate / pinhole rate) vs. ln(lambda_c) over the filters: the
   instrument's spectral response (filter bandwidths, ND filters, ...) is the same
   for both sources and cancels in the ratio. The instrumental slopes s_point and
   s_extended of each source's rates (FYI) are fitted with the same weights, so that
   their difference is the ratio's slope (the rates are far from a power law, e.g.
   Br_alpha is a narrow filter, so a line through them depends on the weights);
5. the point source is the calibrator: corrected for the intrinsic spectrum, its slope
   is the known intrinsic segment slope alpha (SLOPE_PT card: the WCU black body's
   mean d ln f_nu / d ln lambda), and the extended source's is alpha + (s_extended -
   s_point); the requirement's quantity is
       slope_rel_diff = |slope_extended / slope_point - 1|
                      = |s_extended - s_point| / alpha
   with its noise from the fits; PASS if slope_rel_diff + n_sigma x noise <= 3%, FAIL
   if slope_rel_diff - n_sigma x noise > 3%, else INCONCLUSIVE.
"""

import glob
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from photutils.aperture import (
    ApertureStats,
    CircularAnnulus,
    CircularAperture,
    aperture_photometry,
)
from photutils.centroids import centroid_com
from pipeline_registry import CLUSTER_PTEXT, COLOR_PTEXT, pipeline_stage
from scipy.ndimage import gaussian_filter

from . import analysis_common, characterization
from .config_common import nd_filter_transmission
from .psf_grid_prep import load_fits_data

REQ_ID = "SLOPE-STABILITY"


@dataclass
class SlopeRunResult:  # pylint: disable=too-many-instance-attributes
    """One case: the pinhole and the flat in every filter of the segment."""

    run_name: str
    case: str
    filters: list
    point_files: dict  # filter -> file
    extended_files: dict  # filter -> file
    header: Any  # primary header of the reference filter's extended-source file
    results_dir: str
    limits: dict
    analysis_cfg: dict
    lam_c_m: dict = field(default_factory=dict)  # filter -> central wavelength
    point: dict = field(default_factory=dict)  # filter -> rate, sigma, ...
    extended: dict = field(default_factory=dict)  # filter -> rate, sigma, ...
    slopes: dict = field(default_factory=dict)  # point / extended -> fit
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None


# ---------------------------------------------------------------- pure helpers


def aperture_flux(image, xy, r_ap, r_in, r_out):
    """
    Aperture photometry at xy (x, y): the sum within r_ap minus the annulus
    (r_in - r_out) median x the aperture area.

    OUTPUTS:
    - float: flux
    - float: noise from the annulus scatter (per-pixel std, over the aperture area and
      the background estimate)
    """
    aper = CircularAperture([xy], r=float(r_ap))
    annulus = CircularAnnulus([xy], r_in=float(r_in), r_out=float(r_out))
    stats = ApertureStats(image, annulus)
    med = float(np.asarray(stats.median)[0])
    std = float(np.asarray(stats.std)[0])
    n_ann = float(np.asarray(stats.sum_aper_area.value)[0])
    total = float(aperture_photometry(image, aper)["aperture_sum"][0])
    area = float(aper.area)
    flux = total - med * area
    noise = std * np.sqrt(area + area**2 * np.pi / (2.0 * max(n_ann, 1.0)))
    return flux, float(noise)


def centroid_near(frame, box_px, cut_px=10):
    """
    Centroid (x, y) of the brightest source within box_px of the frame centre: the
    peak of the smoothed frame, refined by the centre of mass of a (2 cut_px + 1)^2
    cutout (minus its median).
    """
    ny, nx = frame.shape
    cy, cx = ny // 2, nx // 2
    half = int(box_px) // 2
    box = gaussian_filter(
        frame[slice(cy - half, cy + half), slice(cx - half, cx + half)], 2.0
    )
    py, px = (int(v) for v in np.unravel_index(np.argmax(box), box.shape))
    py, px = py + cy - half, px + cx - half
    cut = frame[
        slice(py - cut_px, py + cut_px + 1), slice(px - cut_px, px + cut_px + 1)
    ]
    dx, dy = centroid_com(np.clip(cut - np.median(cut), 0, None))
    return float(px - cut_px + dx), float(py - cut_px + dy)


def find_psf_kernel(kernel_name, psf_dirs):
    """Path of PSF_<kernel_name>.fits in the first of psf_dirs that has it, or None."""
    for directory in psf_dirs:
        hits = glob.glob(
            os.path.join(os.path.expanduser(directory), f"PSF_{kernel_name}.fits")
        )
        if hits:
            return hits[0]
    return None


def kernel_aperture_fraction(kernel_file, lam_um, r_ap, r_in, r_out):
    """
    Fraction of a PSF's flux that aperture_flux recovers (with its annulus
    subtraction), on the PSF kernel images of kernel_file (one extension per
    wavelength, WAVELENG [um]) at their peak, linearly interpolated to lam_um.
    """
    lams, fracs = [], []
    with fits.open(kernel_file) as hdul:
        for hdu in hdul[1:]:
            if hdu.data is None or "WAVELENG" not in hdu.header:
                continue
            lams.append(float(hdu.header["WAVELENG"]))
            image = hdu.data.astype(float)
            cy, cx = (int(v) for v in np.unravel_index(np.argmax(image), image.shape))
            flux, _ = aperture_flux(image, (cx, cy), r_ap, r_in, r_out)
            fracs.append(flux / image.sum())
    order = np.argsort(lams)
    return float(np.interp(lam_um, np.asarray(lams)[order], np.asarray(fracs)[order]))


def fit_log_slope(lam_m, rate, sigma):
    """
    Weighted straight line ln(rate) = a + s ln(lambda): slope s, its noise, and the
    intercept a (sigma of ln(rate) = sigma / rate; absolute weights).

    OUTPUTS:
    - dict: slope, slope_err, intercept
    """
    x = np.log(np.asarray(lam_m, dtype=float))
    y = np.log(np.asarray(rate, dtype=float))
    w = np.asarray(rate, dtype=float) / np.asarray(sigma, dtype=float)
    coeffs, cov = np.polyfit(x, y, 1, w=w, cov="unscaled")
    return {
        "slope": float(coeffs[0]),
        "slope_err": float(np.sqrt(cov[0, 0])),
        "intercept": float(coeffs[1]),
    }


def slope_rel_diff(s_point, s_point_err, s_ext, s_ext_err, alpha):
    """
    |slope_extended / slope_point - 1| with the point source as the calibrator
    (corrected slopes alpha and alpha + s_ext - s_point): |s_ext - s_point| / |alpha|,
    and its noise.
    """
    value = abs(float(s_ext) - float(s_point)) / abs(float(alpha))
    return value, float(np.hypot(s_point_err, s_ext_err) / abs(float(alpha)))


def exposure_scale(header):
    """DIT x ND transmission x BB aperture of a frame (the rate's denominator)."""
    return (
        float(header["DIT"])
        * nd_filter_transmission(header.get("ND_FILT"))
        * float(header.get("BB_APER", 1.0))
    )


# ---------------------------------------------------------------- stages


def populate_run(state, observing):
    """
    Set up one run (one case) from a data state: the pinhole and flat files of every
    filter (file_templates in data_dir, {filter} and {case}), the reference filter's
    flat header (requirement and injected truth), the filters' central wavelengths and
    the IMG-RAD-08 analysis parameters and limits.

    OUTPUTS:
    - SlopeRunResult
    """
    cfg = observing["img_rad_08"]
    filters = list(state["filters"])
    point_files = {
        f: os.path.join(state["data_dir"], state["point_file"].format(filter=f))
        for f in filters
    }
    ext_files = {
        f: os.path.join(
            state["data_dir"],
            state["extended_file"].format(filter=f, case=state["case"]),
        )
        for f in filters
    }
    header = fits.getheader(ext_files[state["reference_filter"]], 0)
    analysis_common.log_injected_truth(header)
    run_name = state.get("run_name") or state["case"]
    logging.info("Run %s: filters %s", run_name, filters)
    return SlopeRunResult(
        run_name=run_name,
        case=state["case"],
        filters=filters,
        point_files=point_files,
        extended_files=ext_files,
        header=header,
        results_dir=state["results_write_dir"],
        limits=dict(cfg["limits"][REQ_ID]),
        analysis_cfg=cfg,
        lam_c_m={
            f: float(observing["monochromatic_observing_filters_lm"][f])
            for f in filters
        },
    )


@pipeline_stage(
    name="rad_08_measure_fluxes",
    depends_on=("generate_point_vs_extended_sim",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="Pinhole aperture photometry (aperture-corrected) and flat level",
)
def measure_fluxes(result):  # pylint: disable=too-many-locals
    """
    Per filter: the pinhole's aperture-corrected flux and the flat's mean in the same
    aperture (module docstring, steps 1-3), as rates.

    OUTPUTS:
    - SlopeRunResult, with point and extended (filter -> rate, sigma, ...)
    """
    cfg = result.analysis_cfg
    r_ap, r_in, r_out = cfg["r_ap_px"], cfg["r_in_px"], cfg["r_out_px"]
    for filt in result.filters:
        lam_um = result.lam_c_m[filt] * 1e6
        # point source
        frame, _ = load_fits_data(result.point_files[filt], hdu_index="BCKGD_SUBTED")
        frame = frame.astype(float)
        hdr = fits.getheader(result.point_files[filt], 0)
        xy = centroid_near(frame, cfg["center_box_px"])
        flux, noise = aperture_flux(frame, xy, r_ap, r_in, r_out)
        photon = max(flux, 0.0) / (
            float(cfg["gain_e_per_adu"]) * int(hdr.get("NDIT", 1))
        )
        noise = float(np.hypot(noise, np.sqrt(photon)))
        kernel = find_psf_kernel(hdr.get("PSF_KERN", ""), cfg["psf_dirs"])
        if kernel is None:
            logging.warning(
                "! ------- PSF kernel PSF_%s.fits not found in %s: no aperture "
                "correction (biases the point source's slope)",
                hdr.get("PSF_KERN"),
                cfg["psf_dirs"],
            )
            ap_frac = 1.0
        else:
            ap_frac = kernel_aperture_fraction(kernel, lam_um, r_ap, r_in, r_out)
        scale = exposure_scale(hdr)
        result.point[filt] = {
            "xy": xy,
            "flux": flux,
            "ap_frac": ap_frac,
            "rate": flux / ap_frac / scale,
            "sigma": noise / ap_frac / scale,
        }
        # extended source: the flat's mean in the same aperture
        flat, _ = load_fits_data(result.extended_files[filt], hdu_index="BCKGD_SUBTED")
        ext_hdr = fits.getheader(result.extended_files[filt], 0)
        yy, xx = np.indices(flat.shape)
        inside = np.hypot(xx - xy[0], yy - xy[1]) <= float(r_ap)
        vals = flat[inside].astype(float)
        ext_scale = exposure_scale(ext_hdr)
        result.extended[filt] = {
            "mean": float(np.mean(vals)),
            "rate": float(np.mean(vals)) / ext_scale,
            "sigma": float(np.std(vals) / np.sqrt(vals.size)) / ext_scale,
            "factor": float(ext_hdr.get("FACTOR", 1.0)),
        }
        logging.info(
            "%s %s (%.4g um): pinhole at (%.2f, %.2f), flux %.6g +/- %.3g ADU, "
            "aperture fraction %.5f -> rate %.6g +/- %.3g; flat mean %.6g ADU/px (BB "
            "aperture %.4g) -> rate %.6g +/- %.3g",
            result.run_name,
            filt,
            lam_um,
            xy[0],
            xy[1],
            flux,
            noise,
            ap_frac,
            result.point[filt]["rate"],
            result.point[filt]["sigma"],
            result.extended[filt]["mean"],
            float(ext_hdr.get("BB_APER", 1.0)),
            result.extended[filt]["rate"],
            result.extended[filt]["sigma"],
        )
    return result


@pipeline_stage(
    name="rad_08_fit_slopes",
    depends_on=("rad_08_measure_fluxes",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="Slopes: ln(rate) vs. ln(lambda) fits, point and flat",
)
def fit_slopes(result):
    """
    Slopes over the segment (module docstring, steps 4-5):
    - the slope difference s_extended - s_point: fit_log_slope of the flat / pinhole
      rate ratio (the instrument's per-filter response, e.g. the filters' bandwidths
      and ND filters, cancels; the rates themselves are far from a power law, so a
      line through each source's rates depends on its weights);
    - the instrumental slopes of each source (FYI), fitted with the same weights as
      the ratio (its relative noise), so that their difference is the ratio's slope;
    - the extended source's slope corrected with the point source as calibrator.

    OUTPUTS:
    - SlopeRunResult, with slopes (point, extended, ratio) and measured slopes
    """
    lam = [result.lam_c_m[f] for f in result.filters]
    rel = {}  # relative noise of the ratio, per filter
    for f in result.filters:
        rel[f] = float(
            np.hypot(
                result.point[f]["sigma"] / result.point[f]["rate"],
                result.extended[f]["sigma"] / result.extended[f]["rate"],
            )
        )
    ratio = [
        result.extended[f]["rate"] / result.point[f]["rate"] for f in result.filters
    ]
    result.slopes["ratio"] = fit_log_slope(
        lam, ratio, [r * rel[f] for r, f in zip(ratio, result.filters)]
    )
    for key, data in (("point", result.point), ("extended", result.extended)):
        rates = [data[f]["rate"] for f in result.filters]
        result.slopes[key] = fit_log_slope(
            lam, rates, [r * rel[f] for r, f in zip(rates, result.filters)]
        )
    alpha = float(result.header["SLOPE_PT"])
    diff = result.slopes["ratio"]["slope"]
    result.measured["alpha"] = alpha
    result.measured["s_point"] = result.slopes["point"]["slope"]
    result.measured["s_extended"] = result.slopes["extended"]["slope"]
    result.measured["slope_diff"] = diff
    result.measured["slope_extended_corrected"] = alpha + diff
    result.sigma["slope_diff"] = result.slopes["ratio"]["slope_err"]
    logging.info(
        "%s: instrumental slopes (d ln rate / d ln lambda, FYI; incl. the filters' "
        "response) point %.5f, extended %.5f; slope of ln(flat / pinhole): s_ext - "
        "s_pt = %+.5f +/- %.5f; corrected (point = intrinsic alpha %.5f): extended "
        "%.5f",
        result.run_name,
        result.measured["s_point"],
        result.measured["s_extended"],
        diff,
        result.sigma["slope_diff"],
        alpha,
        result.measured["slope_extended_corrected"],
    )
    return result


@pipeline_stage(
    name="rad_08_slope_stability_check",
    depends_on=("rad_08_fit_slopes",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="Slope stability: |s_ext / s_pt - 1| <= 3%",
)
def slope_stability_check(result):
    """
    The requirement: slope_rel_diff = |s_extended - s_point| / alpha (module
    docstring, step 5) vs. the 3% limit, noise-aware.

    OUTPUTS:
    - SlopeRunResult, with measured / sigma slope_rel_diff and verdicts[REQ_ID]
    """
    value, sig = slope_rel_diff(
        0.0,
        0.0,
        result.measured["slope_diff"],
        result.sigma["slope_diff"],
        result.measured["alpha"],
    )
    limit = float(result.limits["slope_rel_diff"])
    result.measured["slope_rel_diff"] = value
    result.sigma["slope_rel_diff"] = sig
    result.verdicts[REQ_ID] = analysis_common.verdict_with_noise(
        value, sig, limit, float(result.analysis_cfg["n_sigma"])
    )
    logging.info(
        "%s SLOPE-STABILITY: |slope_ext / slope_pt - 1| = %.4f +/- %.4f vs. <= %.3g "
        "-> %s (injected %s)",
        result.run_name,
        value,
        sig,
        limit,
        result.verdicts[REQ_ID],
        result.header.get("INJ_VAL", "none"),
    )
    return result


@pipeline_stage(
    name="rad_08_fyi_plots",
    depends_on=("rad_08_slope_stability_check",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    fyi=True,  # not needed for the pass/fail
    label="FYI plots: spectral slopes",
)
def plot_run(result):  # pylint: disable=too-many-locals
    """
    FYI plot of the run's spectral slopes in result.results_dir: (left) the pinhole's
    and the flat's rates per filter (each normalized to its rate in the reference
    filter), with their instrumental and corrected slopes; (right) the flat / pinhole
    rate ratio (normalized) with its fitted slope s_extended - s_point, the injected
    tilt and the +/- 3% x alpha limits.

    OUTPUTS:
    - str: written plot file
    """
    os.makedirs(result.results_dir, exist_ok=True)
    lam_um = np.array([result.lam_c_m[f] * 1e6 for f in result.filters])
    ref_um = float(result.header.get("SEG_LREF", np.median(lam_um) * 1e-6)) * 1e6
    grid = np.linspace(lam_um.min() * 0.98, lam_um.max() * 1.02, 100)
    alpha = result.measured["alpha"]
    limit = float(result.limits["slope_rel_diff"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ref_filt = result.header.get("FILTER") or result.filters[len(result.filters) // 2]
    if ref_filt not in result.filters:
        ref_filt = result.filters[len(result.filters) // 2]
    corrected = {
        "point": alpha,
        "extended": result.measured["slope_extended_corrected"],
    }
    for key, data, color, marker, label in (
        ("point", result.point, "tab:blue", "o", "point (pinhole)"),
        ("extended", result.extended, "tab:orange", "s", "extended (flat)"),
    ):
        norm = data[ref_filt]["rate"]
        rate = np.array([data[f]["rate"] for f in result.filters]) / norm
        sig = np.array([data[f]["sigma"] for f in result.filters]) / norm
        axes[0].errorbar(
            lam_um,
            rate,
            yerr=sig,
            fmt=marker + "-",
            color=color,
            mfc="none" if key == "extended" else color,
            ms=9 if key == "extended" else 6,
            lw=0.8,
            label=(
                f"{label}: instrumental s = {result.slopes[key]['slope']:.4f}; "
                f"corrected s = {corrected[key]:.4f}"
            ),
        )
    for filt, lam in zip(result.filters, lam_um):
        axes[0].annotate(
            filt,
            (lam, 0.02),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=7,
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("filter central wavelength [um]")
    axes[0].set_ylabel(f"rate / rate in {ref_filt}")
    axes[0].set_title(
        "rates per filter (incl. each filter's bandwidth and response: not a power "
        "law);\ncorrected slope = alpha (pinhole, calibrator) + slope of ln(flat / "
        "pinhole)",
        fontsize=9,
    )
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.06))

    ratio = np.array(
        [result.extended[f]["rate"] / result.point[f]["rate"] for f in result.filters]
    )
    ratio_sig = ratio * np.hypot(
        [
            result.extended[f]["sigma"] / result.extended[f]["rate"]
            for f in result.filters
        ],
        [result.point[f]["sigma"] / result.point[f]["rate"] for f in result.filters],
    )
    diff = result.measured["s_extended"] - result.measured["s_point"]
    fit_e, fit_p = result.slopes["extended"], result.slopes["point"]
    norm = np.exp(fit_e["intercept"] - fit_p["intercept"]) * (ref_um * 1e-6) ** diff
    axes[1].errorbar(lam_um, ratio / norm, yerr=ratio_sig / norm, fmt="ko")
    axes[1].plot(
        grid,
        (grid / ref_um) ** diff,
        "k",
        label=(
            f"fit: s_ext - s_pt = {diff:+.4f} -> |s_ext/s_pt - 1| = "
            f"{result.measured['slope_rel_diff']:.4f} +/- "
            f"{result.sigma['slope_rel_diff']:.4f}"
        ),
    )
    tilt = float(result.header.get("TILT", 0.0))
    axes[1].plot(
        grid,
        (grid / ref_um) ** tilt,
        color="grey",
        ls="--",
        label=f"injected tilt {tilt:+.4f}",
    )
    for sign in (-1, 1):
        axes[1].plot(
            grid,
            (grid / ref_um) ** (sign * limit * alpha),
            color="r",
            ls=":",
            label=f"limit: +/- {limit:.0%} x alpha" if sign > 0 else None,
        )
    axes[1].set_xlabel("filter central wavelength [um]")
    axes[1].set_ylabel(f"(flat / pinhole rate) / fit at {ref_um:.2f} um")
    axes[1].set_title(
        f"slope difference (alpha = {alpha:.4f}, intrinsic WCU black body)", fontsize=9
    )
    axes[1].legend(fontsize=7)
    fig.suptitle(
        f"IMG-RAD-08 {result.run_name}: SLOPE-STABILITY "
        f"{result.verdicts.get(REQ_ID, 'NOT EVALUATED')}",
        fontsize=10,
    )
    fig.tight_layout()
    file_name = os.path.join(result.results_dir, f"slopes_{result.run_name}.png")
    fig.savefig(file_name, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", file_name)
    return file_name


def plot_summary(results, results_dir):
    """
    FYI summary plot: measured |slope_ext / slope_pt - 1| per case (with 1 and 3 sigma
    error bars), the injected values and the limit.

    OUTPUTS:
    - str: written plot file, or None if there are no results
    """
    if not results:
        return None
    os.makedirs(results_dir, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6, 4.5))
    xpos = np.arange(len(results))
    n_sigma = float(results[0].analysis_cfg["n_sigma"])
    for i, res in enumerate(results):
        value = res.measured.get("slope_rel_diff", np.nan)
        sig = res.sigma.get("slope_rel_diff", np.nan)
        axis.errorbar(i, value, yerr=n_sigma * sig, fmt="none", color="0.6", capsize=6)
        axis.errorbar(
            i,
            value,
            yerr=sig,
            fmt="o",
            color="k",
            capsize=3,
            label="measured (1 and 3 sigma)" if i == 0 else None,
        )
        if "INJ_VAL" in res.header:
            axis.plot(
                i,
                float(res.header["INJ_VAL"]),
                "x",
                color="tab:green",
                ms=9,
                label=(
                    "injected"
                    if "injected" not in [h.get_label() for h in axis.lines]
                    else None
                ),
            )
    limit = float(results[0].limits["slope_rel_diff"])
    axis.axhline(limit, color="r", label=f"limit {limit:.0%}")
    axis.set_xticks(xpos)
    axis.set_xticklabels(
        [f"{r.run_name}\n{r.verdict_overall}" for r in results], fontsize=8
    )
    axis.set_ylabel("|slope_extended / slope_point - 1|")
    axis.set_ylim(bottom=0)
    axis.set_title("IMG-RAD-08 slope stability, point vs. flat", fontsize=9)
    axis.legend(fontsize=7)
    fig.tight_layout()
    file_name = os.path.join(results_dir, "slopes_summary.png")
    fig.savefig(file_name, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", file_name)
    return file_name


@pipeline_stage(
    name="rad_08_characterization",
    depends_on=("rad_08_slope_stability_check",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="Characterization product (slopes, per-filter photometry)",
)
def characterization_product(result):
    """
    The run's characterization data product (modules/characterization.py): the
    slopes and the requirement's quantity (summary), the per-filter photometry of
    both sources (FILTERS table).

    OUTPUTS:
    - str: the written FITS file
    """
    q = characterization.quantity
    m, s = result.measured, result.sigma
    limit = result.limits.get("slope_rel_diff")
    quantities = [
        q(
            "slope_rel_diff",
            m.get("slope_rel_diff"),
            "|slope_extended / slope_point - 1| = |s_extended - s_point| / alpha",
            sigma=s.get("slope_rel_diff"),
            req_id=REQ_ID,
            limit=f"<= {limit}" if limit is not None else "",
            verdict=result.verdicts.get(REQ_ID, ""),
        ),
        q(
            "slope_diff",
            m.get("slope_diff"),
            "s_extended - s_point: slope of ln(flat rate / pinhole rate) vs. "
            "ln(lambda_c)",
            sigma=s.get("slope_diff"),
        ),
        q(
            "alpha",
            m.get("alpha"),
            "intrinsic segment slope of the sources, d ln f_nu / d ln lambda "
            "(SLOPE_PT card)",
        ),
        q(
            "slope_extended_corrected",
            m.get("slope_extended_corrected"),
            "extended source's slope corrected for the intrinsic spectrum (point "
            "source as calibrator): alpha + slope_diff",
            sigma=s.get("slope_diff"),
        ),
        q(
            "s_point",
            m.get("s_point"),
            "instrumental slope of the pinhole rates (incl. the filters' response)",
        ),
        q(
            "s_extended",
            m.get("s_extended"),
            "instrumental slope of the flat rates (incl. the filters' response)",
        ),
        q("n_filters", len(result.filters), "filters in the segment"),
    ]

    def col(data, key):
        return np.array([float(data[f].get(key, np.nan)) for f in result.filters])

    pt, ext = result.point, result.extended
    table = characterization.table_hdu(
        "FILTERS",
        [
            ("filter", np.array(result.filters, dtype=str), "", "filter name"),
            (
                "lambda_c",
                np.array([result.lam_c_m[f] * 1e6 for f in result.filters]),
                "um",
                "central wavelength",
            ),
            (
                "x_pinhole",
                np.array([pt[f]["xy"][0] for f in result.filters]),
                "pix",
                "pinhole centroid x (0-based)",
            ),
            (
                "y_pinhole",
                np.array([pt[f]["xy"][1] for f in result.filters]),
                "pix",
                "pinhole centroid y (0-based)",
            ),
            ("flux_point", col(pt, "flux"), "adu", "pinhole aperture flux"),
            (
                "ap_frac",
                col(pt, "ap_frac"),
                "",
                "aperture fraction of the PSF kernel (aperture correction)",
            ),
            (
                "rate_point",
                col(pt, "rate"),
                "adu / s",
                "pinhole flux / ap_frac / (DIT x ND x BB_APER)",
            ),
            ("rate_point_err", col(pt, "sigma"), "adu / s", "noise of rate_point"),
            ("mean_ext", col(ext, "mean"), "adu / pix", "flat mean in the aperture"),
            (
                "rate_ext",
                col(ext, "rate"),
                "adu / (pix s)",
                "flat mean / (DIT x ND x BB_APER)",
            ),
            ("rate_ext_err", col(ext, "sigma"), "adu / (pix s)", "noise of rate_ext"),
            (
                "ratio",
                col(ext, "rate") / col(pt, "rate"),
                "1 / pix",
                "rate_ext / rate_point (its log-log slope is slope_diff)",
            ),
        ],
        comments=(
            "One row per filter of the segment: the WCU pinhole's aperture-corrected "
            "photometry and the WCU flat's level in the same aperture, as rates.",
        ),
    )
    first = result.point_files[result.filters[0]] if result.filters else ""
    return characterization.write_characterization(
        result.results_dir,
        "IMG-RAD-08",
        result.run_name,
        quantities,
        sim_header=result.header,
        input_files=[result.point_files[f] for f in result.filters]
        + [result.extended_files[f] for f in result.filters],
        extra_hdus=(table,),
        cards=(
            ("FILTERS", ",".join(result.filters), "Filters of the segment"),
            ("R_AP", float(result.analysis_cfg["r_ap_px"]), "Aperture radius pix"),
            (
                "PSF_KERN",
                str(fits.getval(first, "PSF_KERN") if first else ""),
                "PSF kernel (aperture correction)",
            ),
        ),
        comments=(
            "IMG-RAD-08 point vs. extended spectral slope: WCU pinhole (point) and "
            "WCU flat (extended) through the filters of a segment; the slope "
            "difference is measured from their rate ratio, so the instrument's "
            "per-filter response cancels.",
        ),
    )


@pipeline_stage(
    name="rad_08_log_test_outcome",
    depends_on=("rad_08_slope_stability_check",),
    cluster=CLUSTER_PTEXT,
    cluster_color=COLOR_PTEXT,
    label="IMG-RAD-08 pass/fail",
)
def log_test_outcome(result):
    """
    Log the outcome of the run and compare it with the injected truth (EXPECTED, for
    the pass / fail cases).

    OUTPUTS:
    - SlopeRunResult, with verdict_overall and consistent set
    """
    logging.info("--------------------------------------------------")
    logging.info("Run %s", result.run_name)
    for quantity, value in result.measured.items():
        logging.info(
            "  %s = %s (sigma %s)", quantity, value, result.sigma.get(quantity, "-")
        )
    result.verdict_overall = result.verdicts.get(REQ_ID, "NOT EVALUATED")
    logging.info("  %s: %s", REQ_ID, result.verdict_overall)
    result.consistent = analysis_common.compare_with_expected(
        result.run_name, result.verdict_overall, result.header
    )
    logging.info("IMG RAD 08 %s: %s", result.run_name, result.verdict_overall)
    return result


def log_summary(results):
    """
    Log a table of the runs (case, injected, measured slopes and slope_rel_diff,
    verdict, expected).

    OUTPUTS:
    - str: the verdict of the reference run (the instrument as simulated), if any
    """
    logging.info("==================================================")
    logging.info("IMG-RAD-08 SUMMARY")
    fmt = "%-10s %-8s %-9s %-9s %-18s %-13s %-9s"
    logging.info(
        fmt, "run", "inj.", "s_point", "s_ext", "slope_rel_diff", "verdict", "expected"
    )
    for res in results:
        logging.info(
            fmt,
            res.run_name,
            res.header.get("INJ_VAL", "-"),
            f"{res.measured.get('s_point', np.nan):.4f}",
            f"{res.measured.get('s_extended', np.nan):.4f}",
            f"{res.measured.get('slope_rel_diff', np.nan):.4f}"
            f"+/-{res.sigma.get('slope_rel_diff', np.nan):.4f}",
            res.verdict_overall,
            res.header.get("EXPECTED", "-"),
        )
    ref = [r.verdict_overall for r in results if r.case == "reference"]
    inconsistent = [r.run_name for r in results if r.consistent is False]
    if inconsistent:
        logging.warning("! ------- verdict != EXPECTED for %s", inconsistent)
    logging.info("==================================================")
    return ref[0] if ref else "NOT EVALUATED"

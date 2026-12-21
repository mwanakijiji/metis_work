"""
Backbone of the LSS-OPT-10 spectral resolving power analysis
(LSS_OPT_10_spectral_resolving_power_ANALYSIS.py), and the line-profile model the SIM
uses for its injection (LSS_OPT_10_spectral_resolving_power_SIM.py).

METIS-1222: METIS shall provide low-resolution (R >= 200) spectroscopy over the entire
L, M and N bands in one setting each. LSS-OPT-10 measures the width of the spectral
resolution element from unresolved lines (the WCU lasers) in one long-slit frame per
band.

Method, per long-slit frame (BCKGD_SUBTED = laser frame - lamp-off frame; the
dispersion runs along the detector rows, so each row is one wavelength):
1. slit columns: the largest contiguous run of columns that the lines illuminate
   (find_slit_columns, two passes: lines found in the spectrum summed over all
   columns, then the column profile summed over the line rows);
2. the slit is split into n_segments segments along its length, and in each segment
   the spectrum is the sum over its columns (so a tilt or curvature of the lines
   along the slit does not widen them);
3. lines: peaks of the spectrum above detect_nsigma x its noise, matched to the WCU
   laser lines expected in the band (LASERS card of the SIM file);
4. each line is fitted with a box convolved with a Gaussian plus a constant
   (line_model): the image of the slit (a box, dominant for the wide N slit) blurred
   by the PSF and the spectral trace (near-Gaussian, dominant in L and M); its FWHM
   [px] comes from the fitted model (model_fwhm), its noise from a parametric
   bootstrap with the per-row noise (background scatter plus the line's photon
   noise; bootstrap_errors);
5. R = lambda / (FWHM [px] x |d lambda / d row|), the dispersion from the
   WAVELENGTH_MAP the SIM writes.

The verdict (metis_1222_check) is on the measured R of every line in every segment:
PASS if R - n_sigma x sigma_R >= 200 for all, FAIL if R + n_sigma x sigma_R < 200 for
any, else INCONCLUSIVE; an expected laser line that is not found makes the run
INCONCLUSIVE. The measured R is a lower limit to the instrument's: ScopeSim's laser
lines are Gaussians of FWHM 2.3548 x 2 x spectral_bin_width (LINEFWHM card), not
infinitely narrow; R corrected for that in quadrature is logged too (R_inst).

The line model, fits and slit handling are also used by LSS-OPT-09 (wavelength
calibration, backbone_lss_opt_09_wavelength_calibration.py).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from pipeline_registry import CLUSTER_LSS_RES, COLOR_LSS_RES, pipeline_stage
from scipy import ndimage
from scipy.optimize import brentq, curve_fit
from scipy.signal import find_peaks
from scipy.special import erf  # pylint: disable=no-name-in-module

from . import analysis_common, characterization
from .psf_grid_prep import load_fits_data

REQ_ID = "METIS-1222"
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))  # 2.3548


@dataclass
class ResolvingPowerResult:  # pylint: disable=too-many-instance-attributes
    """One long-slit laser frame (one band)."""

    run_name: str
    band: str
    det_key: str
    file_name: str
    header: Any
    results_dir: str
    limits: dict
    analysis_cfg: dict
    expected_lines_um: list = field(default_factory=list)
    spectrum: dict = field(default_factory=dict)  # whole-slit spectrum, for the plots
    lines: list = field(default_factory=list)  # one dict per (line, segment)
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None


# ---------------------------------------------------------------- line model


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def line_model(rows, flux, center, width, sigma, offset):
    """
    Box of full width `width` [px] convolved with a Gaussian of `sigma` [px], with
    integral `flux`, centred on `center`, plus a constant `offset`. For width -> 0 it
    is a Gaussian, for sigma -> 0 a box.
    """
    width = max(float(width), 1e-3)
    sigma = max(float(sigma), 1e-3)
    root2s = np.sqrt(2.0) * sigma
    x = np.asarray(rows, dtype=float) - center
    return (
        flux
        / (2.0 * width)
        * (erf((x + width / 2.0) / root2s) - erf((x - width / 2.0) / root2s))
        + offset
    )


def model_fwhm(width, sigma):
    """FWHM [px] of line_model with this box width and Gaussian sigma (numerically)."""
    width, sigma = abs(float(width)), abs(float(sigma))
    if sigma < 1e-3 and width < 1e-3:
        return 0.0

    def profile(x):
        return line_model(x, 1.0, 0.0, width, sigma, 0.0)

    half = 0.5 * profile(0.0)
    upper = width / 2.0 + 10.0 * sigma + 1.0
    return 2.0 * brentq(lambda x: profile(x) - half, 0.0, upper)


def sigma_for_fwhm(width, fwhm):
    """
    Gaussian sigma [px] that gives line_model with box width `width` the FWHM `fwhm`
    [px] (for the SIM's injection; ValueError if fwhm <= width, the box alone).
    """
    width, fwhm = abs(float(width)), float(fwhm)
    if fwhm <= width:
        raise ValueError(f"FWHM {fwhm:.4g} px is not wider than the box ({width:.4g})")
    return brentq(lambda s: model_fwhm(width, s) - fwhm, 1e-4, fwhm)


def resolving_power(lam_um, fwhm_px, dlam_dpx):
    """R = lambda / (FWHM [px] x |d lambda / d px|)."""
    return float(lam_um) / (float(fwhm_px) * abs(float(dlam_dpx)))


def deconvolved_r(lam_um, fwhm_um, line_fwhm_um):
    """R with the intrinsic line FWHM removed in quadrature (NaN if not wider)."""
    excess = float(fwhm_um) ** 2 - float(line_fwhm_um) ** 2
    return float(lam_um) / np.sqrt(excess) if excess > 0 else np.nan


# ---------------------------------------------------------------- measurement


def spectrum_noise(spectrum):
    """Noise per row of a spectrum: sigma-clipped std (the lines are clipped)."""
    _, _, std = sigma_clipped_stats(np.asarray(spectrum, dtype=float), sigma=3.0)
    return float(std)


def find_lines(spectrum, noise, detect_nsigma, min_sep_px):
    """Rows of the peaks of spectrum above detect_nsigma x noise, min_sep_px apart."""
    peaks, _ = find_peaks(
        np.asarray(spectrum, dtype=float),
        height=float(detect_nsigma) * float(noise),
        distance=int(min_sep_px),
    )
    return peaks


def find_slit_columns(frame, cfg):
    """
    Slit columns of a laser frame: lines in the spectrum summed over all columns
    (find_lines), then the column profile summed over rows within line_half_window_px
    of them, boxcar-smoothed over smooth_px; the largest contiguous run of columns
    above slit_frac x its maximum, trimmed by edge_trim_px on each side.

    OUTPUTS:
    - ndarray: indices of the slit columns (empty if no line is found)
    """
    frame = np.asarray(frame, dtype=float)
    spectrum = frame.sum(axis=1)
    peaks = find_lines(
        spectrum, spectrum_noise(spectrum), cfg["detect_nsigma"], cfg["min_sep_px"]
    )
    if len(peaks) == 0:
        return np.array([], dtype=int)
    half = int(cfg["line_half_window_px"])
    rows = np.zeros(frame.shape[0], dtype=bool)
    for peak in peaks:
        start, stop = max(peak - half, 0), peak + half + 1
        rows[start:stop] = True
    profile = ndimage.uniform_filter1d(frame[rows].sum(axis=0), int(cfg["smooth_px"]))
    labels, n_runs = ndimage.label(profile > float(cfg["slit_frac"]) * profile.max())
    if n_runs == 0:
        return np.array([], dtype=int)
    sizes = ndimage.sum(np.ones_like(profile), labels, range(1, n_runs + 1))
    cols = np.flatnonzero(labels == 1 + int(np.argmax(sizes)))
    trim = int(cfg["edge_trim_px"])
    stop = len(cols) - trim
    return cols[trim:stop] if len(cols) > 2 * trim + 1 else cols


def slit_segments(cols, n_segments):
    """Split the slit columns into n_segments contiguous segments along the slit."""
    return [
        seg for seg in np.array_split(np.asarray(cols), int(n_segments)) if seg.size
    ]


def row_wavelengths(lam_map, cols):
    """Median wavelength [um] of the slit columns, per row (NaN outside the trace)."""
    with np.errstate(all="ignore"):
        return np.nanmedian(np.asarray(lam_map, dtype=float)[:, cols], axis=1)


def rough_fwhm(data):
    """FWHM [px] of a sampled peak: the number of samples above half its maximum."""
    data = np.asarray(data, dtype=float) - np.median(data)
    return float(max(np.count_nonzero(data > 0.5 * data.max()), 1))


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def bootstrap_errors(rows, err, popt, bounds, n_boot, seed=0):
    """
    Noise of the fitted FWHM, centre and flux by a parametric bootstrap: n_boot refits
    of the best model plus Gaussian noise of the per-row sigma err; the std of each.
    (The box and Gaussian widths are degenerate when one is small, or when the box
    edges are sharper than a pixel, so the fit covariance is not usable; FWHM, centre
    and flux stay well defined.)

    OUTPUTS:
    - dict: fwhm, center, flux -> std (NaN if fewer than 3 refits converged)
    """
    rng = np.random.default_rng(seed)
    model = line_model(rows, *popt)
    fwhms, centers, fluxes = [], [], []
    for _ in range(int(n_boot)):
        fake = model + rng.normal(0.0, err)
        try:
            boot, _ = curve_fit(
                line_model,
                rows,
                fake,
                p0=popt,
                sigma=err,
                absolute_sigma=True,
                bounds=bounds,
            )
        except (RuntimeError, ValueError):
            continue
        fwhms.append(model_fwhm(boot[2], boot[3]))
        centers.append(boot[1])
        fluxes.append(boot[0])
    return {
        key: float(np.std(vals, ddof=1)) if len(vals) > 2 else np.nan
        for key, vals in (("fwhm", fwhms), ("center", centers), ("flux", fluxes))
    }


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def fit_line(spectrum, row_noise, peak, half_window, lam_rows, n_boot=30):
    """
    Fit line_model to spectrum within half_window rows of peak, with the per-row noise
    row_noise (absolute sigma), from three starting shapes (Gaussian-like, box-like
    and in between: the two widths are degenerate when one is small), keeping the
    lowest chi^2; FWHM [px] from the fitted model; the noise of FWHM, centre and flux
    from n_boot bootstrap refits (bootstrap_errors), and the line's S/N = flux / its
    noise; the line's wavelength and the dispersion |d lambda / d row| [um/px] at the
    fitted centre (lam_rows).

    OUTPUTS:
    - dict: center, center_err, width, sigma (px), fwhm_px, fwhm_px_err, lam_um,
      dlam_dpx, flux, snr, chi2_red, and rows, data, popt (for the plots); None if
      every fit fails
    """
    lo = max(int(peak) - int(half_window), 0)
    hi = min(int(peak) + int(half_window) + 1, len(spectrum))
    rows = np.arange(lo, hi, dtype=float)
    data = np.asarray(spectrum[lo:hi], dtype=float)
    err = np.asarray(row_noise[lo:hi], dtype=float)
    guess = rough_fwhm(data)
    starts = ((0.3, guess / 2.3548), (0.9 * guess, 0.5), (0.5 * guess, guess / 4.7))
    bounds = ([0.0, lo, 1e-3, 1e-3, -np.inf], [np.inf, hi, hi - lo, hi - lo, np.inf])
    best_popt, best_chi2 = None, np.inf
    for width0, sigma0 in starts:
        p0 = [max(data.sum(), 1e-12), float(peak), width0, sigma0, 0.0]
        try:
            popt, _ = curve_fit(
                line_model,
                rows,
                data,
                p0=p0,
                sigma=err,
                absolute_sigma=True,
                bounds=bounds,
            )
        except (RuntimeError, ValueError):
            continue
        chi2 = float(np.sum(((data - line_model(rows, *popt)) / err) ** 2))
        if chi2 < best_chi2:
            best_popt, best_chi2 = popt, chi2
    if best_popt is None:
        return None
    popt, chi2 = best_popt, best_chi2
    lam_grad = np.gradient(np.asarray(lam_rows, dtype=float))
    idx = np.arange(len(lam_rows), dtype=float)
    good = np.isfinite(lam_rows)
    boot = bootstrap_errors(rows, err, popt, bounds, n_boot, seed=int(peak))
    return {
        "center": float(popt[1]),
        "center_err": boot["center"],
        "width": float(popt[2]),
        "sigma": float(popt[3]),
        "fwhm_px": float(model_fwhm(popt[2], popt[3])),
        "fwhm_px_err": boot["fwhm"],
        "lam_um": float(np.interp(popt[1], idx[good], lam_rows[good])),
        "dlam_dpx": float(abs(np.interp(popt[1], idx[good], lam_grad[good]))),
        "flux": float(popt[0]),
        "snr": float(popt[0] / boot["flux"]) if boot["flux"] > 0 else np.nan,
        "chi2_red": chi2 / max(len(rows) - len(popt), 1),
        "rows": rows,
        "data": data,
        "popt": popt,
    }


def segment_spectrum(frame, cols, gain_e, ndit):
    """
    Spectrum of one slit segment (sum over its columns, per row) and its noise per row:
    the background scatter (spectrum_noise) and the photon noise of the signal
    (frames are averaged over NDIT: ADU / (gain x NDIT)).

    OUTPUTS:
    - ndarray: spectrum [ADU per DIT]
    - ndarray: noise per row
    """
    spectrum = np.asarray(frame, dtype=float)[:, cols].sum(axis=1)
    var = spectrum_noise(spectrum) ** 2 + np.clip(spectrum, 0, None) / (
        float(gain_e) * float(ndit)
    )
    return spectrum, np.sqrt(var)


def match_expected(lam_um, expected_um, tol_um):
    """The expected laser line within tol_um of lam_um (nearest), else None."""
    if len(expected_um) == 0:
        return None
    diffs = np.abs(np.asarray(expected_um, dtype=float) - float(lam_um))
    i = int(np.argmin(diffs))
    return float(expected_um[i]) if diffs[i] <= float(tol_um) else None


def lasers_of(header):
    """Expected laser lines [um] in the band, from the LASERS card ('' -> none)."""
    text = str(header.get("LASERS", "")).strip()
    return [float(v) for v in text.split(",") if v.strip()]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def measure_frame_lines(frame, lam_map, cfg, gain_e, ndit, n_segments=None):
    """
    All line fits of a laser frame: slit columns (find_slit_columns), n_segments slit
    segments (cfg's if None), the lines of each segment's spectrum, fitted (fit_line).

    OUTPUTS:
    - list[dict]: per (line, segment) fit_line's dict with segment, n_cols, and the
      resolving power R (and the whole-slit spectrum, lam_rows as 'spectrum' in
      the second output)
    - dict: spectrum, noise, lam_rows of the whole slit, slit cols
    """
    cols = find_slit_columns(frame, cfg)
    if cols.size == 0:
        return [], {"cols": cols}
    lam_rows = row_wavelengths(lam_map, cols)
    full, full_noise = segment_spectrum(frame, cols, gain_e, ndit)
    peaks = find_lines(
        full, spectrum_noise(full), cfg["detect_nsigma"], cfg["min_sep_px"]
    )
    fits_out = []
    segments = slit_segments(cols, n_segments or cfg["n_segments"])
    for i_seg, seg_cols in enumerate(segments):
        spectrum, noise = segment_spectrum(frame, seg_cols, gain_e, ndit)
        for peak in peaks:
            fit = fit_line(
                spectrum,
                noise,
                peak,
                cfg["line_half_window_px"],
                lam_rows,
                n_boot=cfg["n_boot"],
            )
            if fit is None:
                continue
            fit["segment"] = i_seg
            fit["n_cols"] = int(seg_cols.size)
            fit["R"] = resolving_power(fit["lam_um"], fit["fwhm_px"], fit["dlam_dpx"])
            fit["R_err"] = fit["R"] * fit["fwhm_px_err"] / fit["fwhm_px"]
            fits_out.append(fit)
    return fits_out, {
        "spectrum": full,
        "noise": full_noise,
        "lam_rows": lam_rows,
        "cols": cols,
        "peaks": peaks,
        "n_segments": len(segments),
    }


def broaden_lines(signal, lines, r_target, guard_px=3.0):  # pylint: disable=R0914
    """
    The SIM's injection: each line of signal (rows = wavelength) widened along the
    rows to resolving power r_target, in the measured quantity: line_model's FWHM
    lambda / (r_target x d lambda / d px) is reached by widening its Gaussian part
    (sigma_for_fwhm, keeping the box width), i.e. by convolving the rows around the
    line with a Gaussian of sigma_add = sqrt(sigma_target^2 - sigma^2). The rows
    convolved are those within 6 x sigma_target + width + guard_px of the line
    (at most halfway to the next line). Flux is conserved; the noise in those rows is
    smoothed too.

    INPUTS:
    - signal (ndarray): 2D frame (lamp frame - lamp-off frame)
    - lines (list of dict): whole-slit fits (measure_frame_lines with n_segments=1):
      center, width, sigma, lam_um, dlam_dpx
    - r_target (float): resolving power to inject

    OUTPUTS:
    - ndarray: the broadened frame
    - list[dict]: per line: lam_um, R_nominal, sigma_add_px, rows (lo, hi)
    """
    out = np.asarray(signal, dtype=float).copy()
    centers = sorted(float(line["center"]) for line in lines)
    info = []
    for line in sorted(lines, key=lambda d: d["center"]):
        fwhm_target = float(line["lam_um"]) / (float(r_target) * line["dlam_dpx"])
        sigma_target = sigma_for_fwhm(line["width"], fwhm_target)
        sigma_add = np.sqrt(max(sigma_target**2 - line["sigma"] ** 2, 0.0))
        reach = 6.0 * sigma_target + line["width"] + guard_px
        others = [c for c in centers if c != line["center"]]
        below = [line["center"] - c for c in others if c < line["center"]]
        above = [c - line["center"] for c in others if c > line["center"]]
        reach_lo = min([reach] + [d / 2.0 for d in below])
        reach_hi = min([reach] + [d / 2.0 for d in above])
        lo = max(int(np.floor(line["center"] - reach_lo)), 0)
        hi = min(int(np.ceil(line["center"] + reach_hi)) + 1, out.shape[0])
        if sigma_add > 0:
            out[lo:hi] = ndimage.gaussian_filter1d(
                out[lo:hi], sigma_add, axis=0, mode="nearest"
            )
        info.append(
            {
                "lam_um": float(line["lam_um"]),
                "R_nominal": resolving_power(
                    line["lam_um"],
                    model_fwhm(line["width"], line["sigma"]),
                    line["dlam_dpx"],
                ),
                "sigma_add_px": float(sigma_add),
                "rows": (lo, hi),
            }
        )
    return out, info


# ---------------------------------------------------------------- stages


def _limits(cfg):
    return dict(cfg["limits"][REQ_ID])


def populate_run(state, observing):
    """
    Set up one run (one band's laser long-slit frame) from a data state, with its
    primary header, the expected laser lines (LASERS card) and the LSS-OPT-10
    analysis parameters and limits.

    OUTPUTS:
    - ResolvingPowerResult
    """
    cfg = observing["lss_opt_10"]
    header = fits.getheader(state["file_name_abs"], 0)
    analysis_common.log_injected_truth(header)
    run_name = state.get("run_name") or (
        f"{state['band']}_{header.get('CASE', 'reference')}"
    )
    logging.info("Run %s: %s", run_name, os.path.basename(state["file_name_abs"]))
    return ResolvingPowerResult(
        run_name=run_name,
        band=state["band"],
        det_key=state["det_key"],
        file_name=state["file_name_abs"],
        header=header,
        results_dir=state["results_write_dir"],
        limits=_limits(cfg),
        analysis_cfg=cfg,
        expected_lines_um=lasers_of(header),
    )


@pipeline_stage(
    name="lss_opt_10_measure_lines",
    depends_on=("generate_lss_opt_10_sim",),
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    label="Laser line FWHM per slit segment -> R",
)
def measure_lines(result):
    """
    Fit the laser lines of the run's frame (BCKGD_SUBTED, WAVELENGTH_MAP) in each slit
    segment (measure_frame_lines), and match them to the expected lines (LASERS card,
    within match_tol_um).

    OUTPUTS:
    - ResolvingPowerResult, with lines and spectrum
    """
    cfg = result.analysis_cfg
    frame, _ = load_fits_data(result.file_name, hdu_index="BCKGD_SUBTED")
    lam_map = fits.getdata(result.file_name, "WAVELENGTH_MAP").astype(float)
    lines, spectrum = measure_frame_lines(
        frame.astype(float),
        lam_map,
        cfg,
        cfg["gain_e_per_adu"][result.band],
        int(result.header.get("NDIT", 1)),
    )
    for line in lines:
        line["expected_um"] = match_expected(
            line["lam_um"], result.expected_lines_um, cfg["match_tol_um"]
        )
        line["R_inst"] = deconvolved_r(
            line["lam_um"],
            line["fwhm_px"] * line["dlam_dpx"],
            float(result.header.get("LINEFWHM", 0.0)),
        )
    result.lines = lines
    result.spectrum = spectrum
    result.measured["n_slit_cols"] = int(spectrum["cols"].size)
    result.measured["n_lines_found"] = len(spectrum.get("peaks", []))
    logging.info(
        "%s: slit %s columns (%s segments), %s lines found (%s expected: %s um)",
        result.run_name,
        result.measured["n_slit_cols"],
        spectrum.get("n_segments", 0),
        result.measured["n_lines_found"],
        len(result.expected_lines_um),
        result.expected_lines_um,
    )
    for line in lines:
        logging.info(
            "  %.4f um (expected %s), segment %d: FWHM %.3f +/- %.3f px (box %.2f px, "
            "sigma %.2f px, chi2_red %.2f), %.3e um/px, S/N %.0f -> R = %.0f +/- %.0f "
            "(R_inst %.0f)",
            line["lam_um"],
            line["expected_um"],
            line["segment"],
            line["fwhm_px"],
            line["fwhm_px_err"],
            line["width"],
            line["sigma"],
            line["chi2_red"],
            line["dlam_dpx"],
            line["snr"],
            line["R"],
            line["R_err"],
            line["R_inst"],
        )
    return result


@pipeline_stage(
    name="lss_opt_10_metis_1222_check",
    depends_on=("lss_opt_10_measure_lines",),
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    label="METIS-1222: R >= 200 at every line",
)
def metis_1222_check(result):
    """
    METIS-1222 for the run's band: every fitted line, in every slit segment, at
    R >= resolving_power (200), noise-aware (verdict_with_noise on -R); an expected
    laser line without a fit makes it INCONCLUSIVE (at best). Also logged: the
    wavelength span of the lines vs. the trace's (R in between is interpolated) and
    the minimum R.

    OUTPUTS:
    - ResolvingPowerResult, with measured['R_min'] (and its sigma) and
      verdicts['METIS-1222']
    """
    limit = float(result.limits["resolving_power"])
    n_sigma = float(result.analysis_cfg["n_sigma"])
    if not result.lines:
        result.verdicts[REQ_ID] = "INCONCLUSIVE"
        logging.warning("! ------- %s: no line fitted", result.run_name)
        return result
    verdicts = [
        analysis_common.verdict_with_noise(-line["R"], line["R_err"], -limit, n_sigma)
        for line in result.lines
    ]
    found = {line["expected_um"] for line in result.lines} - {None}
    missing = sorted(set(result.expected_lines_um) - found)
    if missing:
        logging.warning(
            "! ------- %s: expected laser line(s) %s um not found",
            result.run_name,
            missing,
        )
        verdicts.append("INCONCLUSIVE")
    worst = min(result.lines, key=lambda d: d["R"] - n_sigma * d["R_err"])
    result.measured["R_min"] = worst["R"]
    result.sigma["R_min"] = worst["R_err"]
    result.measured["R_min_lam_um"] = worst["lam_um"]
    result.measured["R_median"] = float(np.median([d["R"] for d in result.lines]))
    lams = [d["lam_um"] for d in result.lines]
    lam_map_hdr = fits.getheader(result.file_name, "WAVELENGTH_MAP")
    result.measured["lines_span_um"] = (min(lams), max(lams))
    result.measured["trace_span_um"] = (
        float(lam_map_hdr.get("WAVEMIN", np.nan)),
        float(lam_map_hdr.get("WAVEMAX", np.nan)),
    )
    result.verdicts[REQ_ID] = analysis_common.combine_verdicts(verdicts)
    logging.info(
        "%s METIS-1222: min R %.0f +/- %.0f at %.3f um (median R %.0f, %s fits) vs. "
        ">= %.0f -> %s; lines span %.3f-%.3f um of the trace's %.3f-%.3f um",
        result.run_name,
        worst["R"],
        worst["R_err"],
        worst["lam_um"],
        result.measured["R_median"],
        len(result.lines),
        limit,
        result.verdicts[REQ_ID],
        *result.measured["lines_span_um"],
        *result.measured["trace_span_um"],
    )
    return result


def _nan_if_none(value):
    return np.nan if value is None else float(value)


@pipeline_stage(
    name="lss_opt_10_characterization",
    depends_on=("lss_opt_10_metis_1222_check",),
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    label="Characterization product: R summary, per-line fits, slit spectrum",
)
def characterization_product(result):  # pylint: disable=too-many-locals
    """
    The run's characterization product (modules/characterization.py) in
    result.results_dir:
    - summary: minimum / median R (METIS-1222 on the minimum), the median R
      corrected for the ScopeSim laser line width, the line FWHM and dispersion
      ranges, the number of lines and slit columns, the lines' and the trace's
      wavelength spans;
    - LINES table: every line fit (line, slit segment);
    - SPECTRUM table: the whole-slit spectrum (row, wavelength, signal, noise).

    OUTPUTS:
    - str: the written FITS file
    """
    lines = result.lines
    limit = float(result.limits["resolving_power"])
    verdict = result.verdicts.get(REQ_ID, "")
    q = characterization.quantity

    def stat(key, func):
        vals = [d[key] for d in lines if np.isfinite(d[key])]
        return float(func(vals)) if vals else np.nan

    lines_span = result.measured.get("lines_span_um", (np.nan, np.nan))
    trace_span = result.measured.get("trace_span_um", (np.nan, np.nan))
    quantities = [
        q(
            "R_min",
            result.measured.get("R_min"),
            "minimum resolving power lambda / FWHM over all lines and slit segments",
            sigma=result.sigma.get("R_min"),
            req_id=REQ_ID,
            limit=f">= {limit:g}",
            verdict=verdict,
        ),
        q(
            "R_min_lambda",
            result.measured.get("R_min_lam_um"),
            "wavelength of the line with the minimum R",
            unit="um",
        ),
        q("R_median", result.measured.get("R_median"), "median R over all fits"),
        q("R_max", stat("R", np.max), "maximum R over all fits"),
        q(
            "R_inst_median",
            stat("R_inst", np.median),
            "median R with the ScopeSim laser line width (LINEFWHM) removed in "
            "quadrature (instrument only)",
        ),
        q(
            "FWHM_px_median",
            stat("fwhm_px", np.median),
            "median line FWHM along the dispersion (box x Gaussian model)",
            unit="pix",
        ),
        q(
            "dispersion_min",
            stat("dlam_dpx", np.min),
            "minimum |d lambda / d row| at the lines (from WAVELENGTH_MAP)",
            unit="um / pix",
        ),
        q(
            "dispersion_max",
            stat("dlam_dpx", np.max),
            "maximum |d lambda / d row| at the lines",
            unit="um / pix",
        ),
        q("SNR_min", stat("snr", np.min), "lowest line S/N (flux / its noise)"),
        q("n_fits", len(lines), "number of line fits (lines x slit segments)"),
        q(
            "n_lines_found",
            result.measured.get("n_lines_found", 0),
            "lines detected in the whole-slit spectrum",
        ),
        q(
            "n_lines_expected",
            len(result.expected_lines_um),
            "laser lines expected in the trace (LASERS card)",
        ),
        q(
            "n_slit_cols",
            result.measured.get("n_slit_cols", 0),
            "detector columns illuminated by the slit",
        ),
        q("lines_lambda_min", lines_span[0], "shortest line wavelength", unit="um"),
        q("lines_lambda_max", lines_span[1], "longest line wavelength", unit="um"),
        q("trace_lambda_min", trace_span[0], "trace start (WAVEMIN)", unit="um"),
        q("trace_lambda_max", trace_span[1], "trace end (WAVEMAX)", unit="um"),
    ]
    extra = []
    if lines:

        def col(key):
            return np.array([_nan_if_none(d.get(key)) for d in lines])

        extra.append(
            characterization.table_hdu(
                "LINES",
                [
                    ("lambda", col("lam_um"), "um", "fitted line centre wavelength"),
                    (
                        "lambda_exp",
                        col("expected_um"),
                        "um",
                        "matched laser (NaN: none)",
                    ),
                    ("segment", col("segment").astype(int), "", "slit segment index"),
                    ("n_cols", col("n_cols").astype(int), "", "columns in the segment"),
                    ("row", col("center"), "pix", "fitted line centre row"),
                    ("row_err", col("center_err"), "pix", "noise of row (bootstrap)"),
                    ("fwhm", col("fwhm_px"), "pix", "line FWHM (box x Gaussian)"),
                    (
                        "fwhm_err",
                        col("fwhm_px_err"),
                        "pix",
                        "noise of fwhm (bootstrap)",
                    ),
                    ("box", col("width"), "pix", "fitted box width"),
                    ("gauss_sigma", col("sigma"), "pix", "fitted Gaussian sigma"),
                    ("dispersion", col("dlam_dpx"), "um / pix", "|d lambda / d row|"),
                    ("R", col("R"), "", "resolving power lambda / FWHM"),
                    ("R_err", col("R_err"), "", "noise of R"),
                    ("R_inst", col("R_inst"), "", "R, ScopeSim line width removed"),
                    ("snr", col("snr"), "", "line flux / its noise"),
                    ("chi2_red", col("chi2_red"), "", "reduced chi^2 of the fit"),
                ],
                comments=(
                    "One row per laser line fit (line x slit segment) of the "
                    "BCKGD_SUBTED frame; R = lambda / (FWHM x dispersion).",
                ),
            )
        )
    spec = result.spectrum
    if "spectrum" in spec:
        rows = np.arange(len(spec["spectrum"]))
        extra.append(
            characterization.table_hdu(
                "SPECTRUM",
                [
                    ("row", rows, "pix", "detector row (dispersion direction)"),
                    ("lambda", spec["lam_rows"], "um", "wavelength (WAVELENGTH_MAP)"),
                    ("signal", spec["spectrum"], "adu", "summed over the slit columns"),
                    ("noise", spec["noise"], "adu", "noise of signal"),
                ],
                comments=("Whole-slit spectrum of the BCKGD_SUBTED frame.",),
            )
        )
    return characterization.write_characterization(
        result.results_dir,
        "LSS-OPT-10",
        result.run_name,
        quantities,
        sim_header=result.header,
        input_files=(result.file_name,),
        extra_hdus=extra,
        cards=(
            ("BANDSET", result.band, "Band"),
            ("SLIT", str(result.header.get("SLIT", "")), "LSS slit"),
            ("DET_MODE", str(result.header.get("DET_MODE", "")), "Detector mode"),
            ("LINEFWHM", float(result.header.get("LINEFWHM", 0.0)), "Laser FWHM um"),
        ),
        comments=(
            "Spectral resolving power R = lambda / FWHM from the WCU laser lines, "
            "per line and slit segment (METIS-1222: R >= 200 in L, M, N).",
        ),
    )


@pipeline_stage(
    name="lss_opt_10_fyi_plots",
    depends_on=("lss_opt_10_metis_1222_check",),
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    fyi=True,  # not needed for the pass/fail
    label="FYI plots",
)
def plot_run(result):  # pylint: disable=too-many-locals
    """
    FYI plot in result.results_dir: the whole-slit spectrum vs. wavelength with the
    lines found and expected, each line's profile (central segment) with the fitted
    model, and R vs. wavelength per slit segment against the limit (and the injected R,
    if any).

    OUTPUTS:
    - str: written plot file, or None if nothing was measured
    """
    if not result.lines:
        return None
    os.makedirs(result.results_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    spec = result.spectrum
    good = np.isfinite(spec["lam_rows"])
    axes[0].plot(spec["lam_rows"][good], spec["spectrum"][good], lw=0.7, color="k")
    for i, lam in enumerate(result.expected_lines_um):
        axes[0].axvline(
            lam,
            color="tab:orange",
            ls=":",
            lw=1,
            label="expected laser lines (LASERS)" if i == 0 else None,
        )
    axes[0].set_xlabel("wavelength [um]")
    axes[0].set_ylabel("ADU per DIT, summed over the slit")
    axes[0].set_title(f"{result.band}: laser spectrum, whole slit", fontsize=9)
    axes[0].legend(fontsize=7)

    mid = spec["n_segments"] // 2
    for line in [d for d in result.lines if d["segment"] == mid]:
        x_nm = (line["rows"] - line["center"]) * line["dlam_dpx"] * 1e3
        popt = line["popt"]
        norm = popt[0] / max(popt[2], popt[3] * FWHM_PER_SIGMA)
        fine = np.linspace(line["rows"][0], line["rows"][-1], 400)
        axes[1].plot(
            x_nm,
            (line["data"] - popt[4]) / norm,
            ".",
            ms=3,
        )
        axes[1].plot(
            (fine - line["center"]) * line["dlam_dpx"] * 1e3,
            (line_model(fine, *popt) - popt[4]) / norm,
            lw=0.8,
            color=axes[1].lines[-1].get_color(),
            label=f"{line['lam_um']:.3f} um: R = {line['R']:.0f}",
        )
    mid_lines = [d for d in result.lines if d["segment"] == mid]
    if mid_lines:  # +/- 2.5 FWHM of the widest line
        half_nm = 2.5 * max(d["fwhm_px"] * d["dlam_dpx"] * 1e3 for d in mid_lines)
        axes[1].set_xlim(-half_nm, half_nm)
    axes[1].set_xlabel("wavelength - line centre [nm]")
    axes[1].set_ylabel("normalized")
    axes[1].set_title(
        f"line profiles (points) and box*Gaussian fits, slit segment {mid}", fontsize=9
    )
    axes[1].legend(fontsize=7)

    for seg in range(spec["n_segments"]):
        sel = [d for d in result.lines if d["segment"] == seg]
        axes[2].errorbar(
            [d["lam_um"] for d in sel],
            [d["R"] for d in sel],
            yerr=[d["R_err"] for d in sel],
            fmt="o",
            ms=4,
            label=f"slit segment {seg}",
        )
    limit = float(result.limits["resolving_power"])
    axes[2].axhline(limit, color="r", label=f"METIS-1222: R >= {limit:.0f}")
    if "INJ_VAL" in result.header:
        axes[2].axhline(
            float(result.header["INJ_VAL"]),
            color="grey",
            ls="--",
            label=f"injected R = {float(result.header['INJ_VAL']):.0f}",
        )
    lo, hi = result.measured.get("trace_span_um", (np.nan, np.nan))
    if np.isfinite(lo) and np.isfinite(hi):
        axes[2].set_xlim(lo, hi)
    axes[2].set_ylim(bottom=0)
    axes[2].set_xlabel("wavelength [um] (x range: the spectral trace)")
    axes[2].set_ylabel("R = lambda / FWHM")
    axes[2].set_title("measured resolving power", fontsize=9)
    axes[2].legend(fontsize=7)
    fig.suptitle(
        f"{result.run_name}: METIS-1222: "
        f"{result.verdicts.get(REQ_ID, 'NOT EVALUATED')}",
        fontsize=10,
    )
    fig.tight_layout()
    file_name = os.path.join(result.results_dir, f"{result.run_name}_R.png")
    fig.savefig(file_name, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", file_name)
    return file_name


@pipeline_stage(
    name="lss_opt_10_log_test_outcome",
    depends_on=("lss_opt_10_metis_1222_check",),
    cluster=CLUSTER_LSS_RES,
    cluster_color=COLOR_LSS_RES,
    label="LSS-OPT-10 pass/fail",
)
def log_test_outcome(result):
    """
    Log the outcome of the run (METIS-1222 for its band) and compare it with the
    injected truth (EXPECTED, for the pass / fail cases).

    OUTPUTS:
    - ResolvingPowerResult, with verdict_overall and consistent set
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
    logging.info("LSS OPT 10 %s: %s", result.run_name, result.verdict_overall)
    return result


def log_summary(results):
    """
    Log a table of all runs (band, case, injected R, min R, verdict, agreement with
    EXPECTED) and METIS-1222 over the bands' reference frames (the instrument as
    simulated; the pass / fail cases test the analysis).

    OUTPUTS:
    - str: METIS-1222 over the reference frames
    """
    logging.info("==================================================")
    logging.info("LSS-OPT-10 SUMMARY")
    logging.info(
        "%-16s %-5s %-10s %-8s %-14s %-13s %-9s",
        "run",
        "band",
        "case",
        "inj. R",
        "min R",
        "METIS-1222",
        "expected",
    )
    for res in results:
        r_min = res.measured.get("R_min", np.nan)
        logging.info(
            "%-16s %-5s %-10s %-8s %-14s %-13s %-9s",
            res.run_name,
            res.band,
            res.header.get("CASE", "-"),
            res.header.get("INJ_VAL", "-"),
            f"{r_min:.0f} +/- {res.sigma.get('R_min', np.nan):.0f}",
            res.verdict_overall,
            res.header.get("EXPECTED", "-"),
        )
    refs = [r for r in results if r.header.get("CASE") == "reference"]
    bands = sorted({r.band for r in refs})
    overall = (
        analysis_common.combine_verdicts(r.verdict_overall for r in refs)
        if refs
        else "NOT EVALUATED"
    )
    logging.info("METIS-1222 (reference frames, bands %s): %s", bands, overall)
    if set(bands) != {"L", "M", "N"}:
        logging.warning("! ------- METIS-1222 needs L, M and N; have %s", bands)
    inconsistent = [r.run_name for r in results if r.consistent is False]
    if inconsistent:
        logging.warning("! ------- verdict != EXPECTED for %s", inconsistent)
    logging.info("==================================================")
    return overall

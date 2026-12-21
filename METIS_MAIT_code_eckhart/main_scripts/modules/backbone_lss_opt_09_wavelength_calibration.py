"""
Backbone of the LSS-OPT-09 wavelength characterisation analysis
(LSS_OPT_09_wavelength_calibration_ANALYSIS.py), and the shift the SIM injects
(LSS_OPT_09_wavelength_calibration_SIM.py).

METIS-1360 (verified by test at subsystem level, applicable to CFO): For long-slit
spectroscopy, the slit position and wavelength calibration shall be known to better
than 1/5th of a resolution element after post-processing, without the need for a
dedicated calibration measurement between observations. As a goal, the intrinsic
position repeatability of the slit masks in CFO-FP2 for the long-slit spectroscopy
mode shall be 0.77 mas PtV (projected on sky) or better in the dispersion direction.
Test goal (LSS-OPT-09, 1.1): laser lines detected at S/N >= 50 in all LSS
configurations.

Method, per LSS configuration (band and slit), from two WCU laser long-slit frames
taken at different times (the SIM file's CALIB_BCKGD_SUBTED and BCKGD_SUBTED; the
dispersion runs along the detector rows):
1. calibration frame: slit columns and n_segments segments along the slit
   (backbone_lss_opt_10_resolving_power: find_slit_columns, slit_segments); in each
   segment the laser lines are fitted (box*Gaussian line_model, fit_line: centre and
   its bootstrap noise) and identified with the expected laser wavelengths (LASERS
   card) by their approximate wavelength (WAVELENGTH_MAP; in the lab: the design
   dispersion, LSS-OPT-01); the wavelength solution of the segment is a polynomial
   lambda(row) of order poly_order through the line centres, weighted by their noise
   (wavelength_solution). Logged, not part of the verdict: the solution's residuals,
   its leave-one-out errors (each line predicted by the solution without it: the
   interpolation error, usable on lab data) and its deviation from the SIM's true
   WAVELENGTH_MAP between the outer lines;
2. observation frame: the same lines fitted in the same segments, their wavelength
   from the calibration frame's solution (no new calibration), and the error
   (lambda_solution(row) - lambda_laser) in resolution elements (FWHM [px] of the line
   x the solution's dispersion), with its noise (line centre and solution, propagated);
3. METIS-1360: PASS if |error| + n_sigma x noise <= 1/5 for every line in every
   segment, FAIL if |error| - n_sigma x noise > 1/5 for any, else INCONCLUSIVE (also
   if an expected line is missing in either frame);
4. goal (logged, not in the verdict): the slit shift between the two frames along the
   dispersion, the mean line shift [px] x the pixel scale (mas on sky, assuming the
   spatial pixel scale applies along the dispersion), vs. 0.77 mas PtV (with two
   frames, PtV = |shift|);
5. LINE-SNR (the test goal): every expected line at S/N >= 50 in the whole-slit
   spectrum of the calibration frame (flux / its bootstrap noise).
"""

# pylint: disable=too-many-lines

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from pipeline_registry import CLUSTER_LSS_WAVE, COLOR_LSS_WAVE, pipeline_stage
from scipy import ndimage

from . import analysis_common, characterization
from . import backbone_lss_opt_10_resolving_power as lines_mod
from .psf_grid_prep import load_fits_data

REQ_ID = "METIS-1360"
GOAL_KEY = "METIS-1360 goal"  # a space: not in the overall verdict
SNR_KEY = "LINE-SNR"


@dataclass
class WavecalResult:  # pylint: disable=too-many-instance-attributes
    """One LSS configuration (band, slit): calibration and observation frames."""

    run_name: str
    band: str
    slit: str
    det_key: str
    file_name: str
    header: Any
    results_dir: str
    limits: dict
    analysis_cfg: dict
    pixel_scale_mas: float
    expected_lines_um: list = field(default_factory=list)
    cols: Any = None  # slit columns (from the calibration frame)
    calib: dict = field(default_factory=dict)  # spectrum, lam_rows, peaks
    solutions: list = field(default_factory=list)  # one dict per slit segment
    snr_lines: list = field(default_factory=list)  # whole-slit calibration fits
    obs_lines: list = field(default_factory=list)  # per (line, segment)
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None


# ---------------------------------------------------------------- pure helpers


def shift_rows(frame, shift_px):
    """
    The SIM's injection: frame shifted by shift_px rows (along the dispersion; cubic
    spline, edge rows repeated), as a slit displaced along the dispersion direction.
    """
    return ndimage.shift(
        np.asarray(frame, dtype=float), (float(shift_px), 0.0), order=3, mode="nearest"
    )


def shift_for_error(fwhm_px, error_res_el):
    """
    Row shift [px] that makes the largest error, |shift| / FWHM [px] over the lines,
    equal to error_res_el (resolution elements): error_res_el x the narrowest FWHM.
    """
    return float(error_res_el) * float(np.min(fwhm_px))


def wavelength_solution(rows, lam_um, lam_err_um, order):
    """
    Weighted polynomial lambda(row) through the line centres (order reduced to
    n_lines - 1 if needed; at least 2 lines).

    OUTPUTS:
    - dict: coeffs (np.polyfit order, highest first), cov (absolute, from the
      weights), order, rows, lam_um, residual_um; None if < 2 lines
    """
    rows = np.asarray(rows, dtype=float)
    lam_um = np.asarray(lam_um, dtype=float)
    if rows.size < 2:
        return None
    order = int(min(order, rows.size - 1))
    weights = 1.0 / np.asarray(lam_err_um, dtype=float)
    if rows.size > order + 1:
        coeffs, cov = np.polyfit(rows, lam_um, order, w=weights, cov="unscaled")
    else:  # exactly determined: no covariance from polyfit
        coeffs = np.polyfit(rows, lam_um, order, w=weights)
        design = np.vander(rows, order + 1) * weights[:, None]
        cov = np.linalg.inv(design.T @ design)
    return {
        "coeffs": coeffs,
        "cov": cov,
        "order": order,
        "rows": rows,
        "lam_um": lam_um,
        "lam_err_um": np.asarray(lam_err_um, dtype=float),
        "residual_um": lam_um - np.polyval(coeffs, rows),
    }


def evaluate_solution(solution, row):
    """
    Wavelength [um], its noise from the solution's covariance, and the dispersion
    |d lambda / d row| [um/px] of a wavelength solution at row.
    """
    row = float(row)
    vander = np.vander([row], solution["order"] + 1)[0]
    lam = float(np.polyval(solution["coeffs"], row))
    sig = float(np.sqrt(max(vander @ solution["cov"] @ vander, 0.0)))
    disp = float(abs(np.polyval(np.polyder(solution["coeffs"]), row)))
    return lam, sig, disp


def leave_one_out_um(solution):
    """
    Interpolation error of a solution: each line's wavelength predicted by the
    solution fitted without it, minus its true wavelength [um] (NaN if fewer than
    order + 2 lines).
    """
    rows, lam, err = solution["rows"], solution["lam_um"], solution["lam_err_um"]
    out = np.full(rows.size, np.nan)
    if rows.size < solution["order"] + 2:
        return out
    for i in range(rows.size):
        keep = np.arange(rows.size) != i
        sub = wavelength_solution(rows[keep], lam[keep], err[keep], solution["order"])
        out[i] = np.polyval(sub["coeffs"], rows[i]) - lam[i]
    return out


def _center_err(fit):
    """A fit's centre noise [px] for weighting: 1 px if the bootstrap failed."""
    err = fit["center_err"]
    return max(float(err), 1e-6) if np.isfinite(err) else 1.0


def identify_lines(fits_list, expected_um, tol_um, lam_of):
    """
    Attach the expected laser wavelength to each fit (expected_um key: the nearest
    within tol_um of lam_of(fit), else None).
    """
    for fit in fits_list:
        fit["expected_um"] = lines_mod.match_expected(lam_of(fit), expected_um, tol_um)
    return fits_list


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def segment_fits(frame, cols, peaks, cfg, gain_e, ndit, lam_rows):
    """
    Line fits (fit_line) at the rows peaks, in each of cfg's n_segments slit segments
    of the columns cols.

    OUTPUTS:
    - list[dict]: fit_line's dicts with segment
    """
    out = []
    for i_seg, seg_cols in enumerate(lines_mod.slit_segments(cols, cfg["n_segments"])):
        spectrum, noise = lines_mod.segment_spectrum(frame, seg_cols, gain_e, ndit)
        for peak in peaks:
            fit = lines_mod.fit_line(
                spectrum,
                noise,
                peak,
                cfg["line_half_window_px"],
                lam_rows,
                n_boot=cfg["n_boot"],
            )
            if fit is not None:
                fit["segment"] = i_seg
                out.append(fit)
    return out


def peaks_of(frame, cols, cfg, gain_e, ndit):
    """Rows of the lines in the whole-slit spectrum, and the spectrum (and noise)."""
    spectrum, noise = lines_mod.segment_spectrum(frame, cols, gain_e, ndit)
    peaks = lines_mod.find_lines(
        spectrum,
        lines_mod.spectrum_noise(spectrum),
        cfg["detect_nsigma"],
        cfg["min_sep_px"],
    )
    return peaks, spectrum, noise


# ---------------------------------------------------------------- stages


def populate_run(state, observing):
    """
    Set up one run (one LSS configuration: calibration and observation frames) from a
    data state, with its primary header, the expected laser lines (LASERS card), the
    detector's pixel scale and the LSS-OPT-09 analysis parameters and limits.

    OUTPUTS:
    - WavecalResult
    """
    cfg = observing["lss_opt_09"]
    header = fits.getheader(state["file_name_abs"], 0)
    analysis_common.log_injected_truth(header)
    run_name = state.get("run_name") or (
        f"{state['band']}_{state['slit']}_{header.get('CASE', 'reference')}"
    )
    logging.info("Run %s: %s", run_name, os.path.basename(state["file_name_abs"]))
    return WavecalResult(
        run_name=run_name,
        band=state["band"],
        slit=state["slit"],
        det_key=state["det_key"],
        file_name=state["file_name_abs"],
        header=header,
        results_dir=state["results_write_dir"],
        limits=dict(cfg["limits"][REQ_ID]),
        analysis_cfg=cfg,
        pixel_scale_mas=float(observing["pixel_scales"][state["det_key"]]),
        expected_lines_um=lines_mod.lasers_of(header),
    )


@pipeline_stage(
    name="lss_opt_09_wavelength_solution",
    depends_on=("generate_lss_opt_09_sim",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="Wavelength solution per slit segment (calibration frame)",
)
def wavelength_calibration(result):  # pylint: disable=too-many-locals
    """
    Wavelength solution of the calibration frame (CALIB_BCKGD_SUBTED) in each slit
    segment (see the module docstring, step 1), the laser lines' whole-slit S/N, and
    the solutions' residuals, leave-one-out errors and deviation from the true
    WAVELENGTH_MAP (FYI, in resolution elements of the median line FWHM).

    OUTPUTS:
    - WavecalResult, with cols, calib, snr_lines and solutions
    """
    cfg = result.analysis_cfg
    gain, ndit = cfg["gain_e_per_adu"][result.band], int(result.header.get("NDIT", 1))
    frame, _ = load_fits_data(result.file_name, hdu_index="CALIB_BCKGD_SUBTED")
    frame = frame.astype(float)
    lam_map = fits.getdata(result.file_name, "WAVELENGTH_MAP").astype(float)
    result.cols = lines_mod.find_slit_columns(frame, cfg)
    if result.cols.size == 0:
        logging.warning(
            "! ------- %s: no laser line in the calibration frame", result.run_name
        )
        return result
    lam_rows = lines_mod.row_wavelengths(lam_map, result.cols)
    peaks, spectrum, noise = peaks_of(frame, result.cols, cfg, gain, ndit)
    result.calib = {"spectrum": spectrum, "lam_rows": lam_rows, "peaks": peaks}

    def approx_lam(fit):
        return fit["lam_um"]  # from WAVELENGTH_MAP (identification only)

    # S/N of each line in the whole-slit spectrum (test goal)
    result.snr_lines = identify_lines(
        [
            fit
            for fit in (
                lines_mod.fit_line(
                    spectrum,
                    noise,
                    p,
                    cfg["line_half_window_px"],
                    lam_rows,
                    n_boot=cfg["n_boot"],
                )
                for p in peaks
            )
            if fit is not None
        ],
        result.expected_lines_um,
        cfg["match_tol_um"],
        approx_lam,
    )

    fits_cal = identify_lines(
        segment_fits(frame, result.cols, peaks, cfg, gain, ndit, lam_rows),
        result.expected_lines_um,
        cfg["match_tol_um"],
        approx_lam,
    )
    fwhm_um = []
    for i_seg in range(cfg["n_segments"]):
        sel = [
            f
            for f in fits_cal
            if f["segment"] == i_seg and f["expected_um"] is not None
        ]
        sol = wavelength_solution(
            [f["center"] for f in sel],
            [f["expected_um"] for f in sel],
            [_center_err(f) * f["dlam_dpx"] for f in sel],
            cfg["poly_order"],
        )
        if sol is None:
            logging.warning(
                "! ------- %s segment %d: < 2 identified lines, no solution",
                result.run_name,
                i_seg,
            )
            continue
        sol["segment"] = i_seg
        sol["fits"] = sel
        sol["loo_um"] = leave_one_out_um(sol)
        # deviation from the true wavelength map between the outer lines (FYI)
        rows = np.arange(int(np.ceil(sol["rows"].min())), int(sol["rows"].max()) + 1)
        sol["truth_rows"] = rows
        sol["truth_dev_um"] = np.polyval(sol["coeffs"], rows) - lam_rows[rows]
        result.solutions.append(sol)
        fwhm_um += [f["fwhm_px"] * f["dlam_dpx"] for f in sel]
    res_el = float(np.median(fwhm_um)) if fwhm_um else np.nan
    result.measured["calib_res_el_um"] = res_el
    if result.solutions:
        result.measured["calib_rms_res_el"] = float(
            np.sqrt(
                np.mean(
                    np.concatenate([s["residual_um"] for s in result.solutions]) ** 2
                )
            )
            / res_el
        )
        loo = np.concatenate([s["loo_um"] for s in result.solutions])
        result.measured["calib_loo_max_res_el"] = (
            float(np.nanmax(np.abs(loo)) / res_el) if np.isfinite(loo).any() else np.nan
        )
        result.measured["calib_truth_max_res_el"] = float(
            max(np.nanmax(np.abs(s["truth_dev_um"])) for s in result.solutions) / res_el
        )
    logging.info(
        "%s: slit %s columns, %s lines (%s expected), %s segment solutions (order %s); "
        "calibration rms residual %.3g, leave-one-out max %.3g, vs. true map max %.3g "
        "resolution elements (%.4g um)",
        result.run_name,
        result.cols.size,
        len(peaks),
        len(result.expected_lines_um),
        len(result.solutions),
        cfg["poly_order"],
        result.measured.get("calib_rms_res_el", np.nan),
        result.measured.get("calib_loo_max_res_el", np.nan),
        result.measured.get("calib_truth_max_res_el", np.nan),
        res_el,
    )
    return result


@pipeline_stage(
    name="lss_opt_09_apply_solution",
    depends_on=("lss_opt_09_wavelength_solution",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="Observation frame: line wavelengths from the calibration's solution",
)
def apply_solution(result):  # pylint: disable=too-many-locals
    """
    Fit the laser lines of the observation frame (BCKGD_SUBTED) in the calibration
    frame's slit segments, and compare their wavelengths from the calibration frame's
    solution with the laser wavelengths (module docstring, step 2), and their rows
    with the calibration frame's (slit shift, step 4).

    OUTPUTS:
    - WavecalResult, with obs_lines (error_res_el, error_sigma, shift_px per line and
      segment)
    """
    if not result.solutions:
        return result
    cfg = result.analysis_cfg
    gain, ndit = cfg["gain_e_per_adu"][result.band], int(result.header.get("NDIT", 1))
    frame, _ = load_fits_data(result.file_name, hdu_index="BCKGD_SUBTED")
    frame = frame.astype(float)
    peaks, _, _ = peaks_of(frame, result.cols, cfg, gain, ndit)
    fits_obs = segment_fits(
        frame, result.cols, peaks, cfg, gain, ndit, result.calib["lam_rows"]
    )
    solutions = {s["segment"]: s for s in result.solutions}
    for fit in fits_obs:
        sol = solutions.get(fit["segment"])
        if sol is None:
            continue
        lam, lam_sig, disp = evaluate_solution(sol, fit["center"])
        fit["expected_um"] = lines_mod.match_expected(
            lam, result.expected_lines_um, cfg["match_tol_um"]
        )
        if fit["expected_um"] is None:
            continue
        res_el_um = fit["fwhm_px"] * disp
        fit["lam_solution_um"] = lam
        fit["res_el_um"] = res_el_um
        fit["error_res_el"] = (lam - fit["expected_um"]) / res_el_um
        fit["error_sigma"] = np.hypot(fit["center_err"] * disp, lam_sig) / res_el_um
        cal = [f for f in sol["fits"] if f["expected_um"] == fit["expected_um"]]
        fit["shift_px"] = fit["center"] - cal[0]["center"] if cal else np.nan
        fit["shift_err_px"] = (
            np.hypot(fit["center_err"], cal[0]["center_err"]) if cal else np.nan
        )
        result.obs_lines.append(fit)
    for fit in result.obs_lines:
        logging.info(
            "  %.4f um, segment %d: row %.3f +/- %.3f (shift %+.3f px), lambda %.5f um "
            "-> error %+.4f +/- %.4f resolution elements (FWHM %.2f px, %.4g um)",
            fit["expected_um"],
            fit["segment"],
            fit["center"],
            fit["center_err"],
            fit["shift_px"],
            fit["lam_solution_um"],
            fit["error_res_el"],
            fit["error_sigma"],
            fit["fwhm_px"],
            fit["res_el_um"],
        )
    return result


@pipeline_stage(
    name="lss_opt_09_metis_1360_check",
    depends_on=("lss_opt_09_apply_solution",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="METIS-1360: error <= 1/5 resolution element; goal 0.77 mas; S/N >= 50",
)
def metis_1360_check(result):  # pylint: disable=too-many-locals
    """
    METIS-1360 (module docstring, step 3), its goal (slit shift <= 0.77 mas PtV, step
    4; logged) and the test goal LINE-SNR (step 5).

    OUTPUTS:
    - WavecalResult, with measured / sigma (max_error_res_el, slit_shift_mas,
      min_snr) and verdicts (METIS-1360, METIS-1360 goal, LINE-SNR)
    """
    cfg = result.analysis_cfg
    n_sigma = float(cfg["n_sigma"])
    limit = float(result.limits["max_error_res_el"])

    # test goal: S/N >= min_snr for every expected line (whole slit, calibration)
    snr = {f["expected_um"]: f["snr"] for f in result.snr_lines if f["expected_um"]}
    snr_all = [snr.get(lam, 0.0) for lam in result.expected_lines_um]
    result.measured["min_snr"] = float(min(snr_all)) if snr_all else np.nan
    result.verdicts[SNR_KEY] = (
        "PASS"
        if snr_all and min(snr_all) >= float(cfg["min_snr"])
        else ("FAIL" if snr_all else "NOT EVALUATED")
    )

    if not result.obs_lines:
        result.verdicts[REQ_ID] = "INCONCLUSIVE"
        logging.warning("! ------- %s: no line measured", result.run_name)
        return result
    verdicts = [
        analysis_common.verdict_with_noise(
            abs(f["error_res_el"]), f["error_sigma"], limit, n_sigma
        )
        for f in result.obs_lines
    ]
    n_seg = len(result.solutions)
    for lam in result.expected_lines_um:
        n_found = sum(1 for f in result.obs_lines if f["expected_um"] == lam)
        if n_found < n_seg:
            logging.warning(
                "! ------- %s: %.4f um measured in %d of %d segments",
                result.run_name,
                lam,
                n_found,
                n_seg,
            )
            verdicts.append("INCONCLUSIVE")
    worst = max(
        result.obs_lines,
        key=lambda f: abs(f["error_res_el"]) + n_sigma * f["error_sigma"],
    )
    result.measured["max_error_res_el"] = abs(worst["error_res_el"])
    result.sigma["max_error_res_el"] = worst["error_sigma"]
    result.measured["max_error_lam_um"] = worst["expected_um"]
    result.verdicts[REQ_ID] = analysis_common.combine_verdicts(verdicts)

    # goal: slit shift between the frames (mean over lines and segments)
    shifts = np.array([f["shift_px"] for f in result.obs_lines], dtype=float)
    shifts = shifts[np.isfinite(shifts)]
    if shifts.size:
        mean_px = float(np.mean(shifts))
        sig_px = (
            float(np.std(shifts, ddof=1) / np.sqrt(shifts.size))
            if shifts.size > 1
            else np.nan
        )
        result.measured["slit_shift_mas"] = abs(mean_px) * result.pixel_scale_mas
        result.sigma["slit_shift_mas"] = sig_px * result.pixel_scale_mas
        result.verdicts[GOAL_KEY] = analysis_common.verdict_with_noise(
            result.measured["slit_shift_mas"],
            result.sigma["slit_shift_mas"],
            float(result.limits["slit_repeatability_mas_ptv"]),
            n_sigma,
        )
    logging.info(
        "%s METIS-1360: max |error| %.4f +/- %.4f resolution elements (%.4f um) vs. "
        "<= %.2f -> %s; goal: slit shift %.3g +/- %.2g mas vs. <= %.2f mas PtV -> %s; "
        "lines' min S/N %.0f vs. >= %.0f -> %s",
        result.run_name,
        result.measured["max_error_res_el"],
        result.sigma["max_error_res_el"],
        worst["expected_um"],
        limit,
        result.verdicts[REQ_ID],
        result.measured.get("slit_shift_mas", np.nan),
        result.sigma.get("slit_shift_mas", np.nan),
        float(result.limits["slit_repeatability_mas_ptv"]),
        result.verdicts.get(GOAL_KEY, "NOT EVALUATED"),
        result.measured["min_snr"],
        float(cfg["min_snr"]),
        result.verdicts[SNR_KEY],
    )
    return result


@pipeline_stage(
    name="lss_opt_09_fyi_plots",
    depends_on=("lss_opt_09_metis_1360_check",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    fyi=True,  # not needed for the pass/fail
    label="FYI plots",
)
def plot_run(result):  # pylint: disable=too-many-locals
    """
    FYI plot in result.results_dir: the calibration frame's whole-slit spectrum with
    the expected lines; the calibration: per slit segment, the solution's residuals
    and leave-one-out errors at the lines and its deviation from the true wavelength
    map, in resolution elements; the observation frame: each line's wavelength error
    from the calibration's solution, in resolution elements, vs. the 1/5 limit.

    OUTPUTS:
    - str: written plot file, or None if nothing was calibrated
    """
    if not result.solutions:
        return None
    os.makedirs(result.results_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    limit = float(result.limits["max_error_res_el"])
    res_el = result.measured["calib_res_el_um"]

    good = np.isfinite(result.calib["lam_rows"])
    axes[0].plot(
        result.calib["lam_rows"][good],
        result.calib["spectrum"][good],
        lw=0.7,
        color="k",
    )
    for i, lam in enumerate(result.expected_lines_um):
        snr = [f["snr"] for f in result.snr_lines if f["expected_um"] == lam]
        axes[0].axvline(
            lam,
            color="tab:orange",
            ls=":",
            lw=1,
            label="expected laser lines (LASERS)" if i == 0 else None,
        )
        if snr:
            axes[0].annotate(
                f"S/N {snr[0]:.0f}",
                (lam, 0.95),
                xycoords=("data", "axes fraction"),
                fontsize=6,
                rotation=90,
                ha="right",
                va="top",
            )
    axes[0].set_xlabel("wavelength [um] (true map)")
    axes[0].set_ylabel("ADU per DIT, summed over the slit")
    axes[0].set_title(f"{result.band} {result.slit}: calibration frame", fontsize=9)
    axes[0].legend(fontsize=7, loc="lower right")

    for sol in result.solutions:
        color = f"C{sol['segment']}"
        axes[1].plot(
            np.polyval(sol["coeffs"], sol["truth_rows"]),
            sol["truth_dev_um"] / res_el,
            color=color,
            lw=0.8,
            label=f"segment {sol['segment']}: solution - true map",
        )
        axes[1].plot(
            sol["lam_um"], -sol["residual_um"] / res_el, "o", color=color, ms=4
        )
        axes[1].plot(sol["lam_um"], sol["loo_um"] / res_el, "x", color=color, ms=5)
    axes[1].plot([], [], "ko", ms=4, label="fit residuals at the lines")
    axes[1].plot([], [], "kx", ms=5, label="leave-one-out errors")
    for sign in (-1, 1):
        axes[1].axhline(sign * limit, color="r", lw=0.8, ls="--")
    axes[1].set_xlabel("wavelength [um]")
    axes[1].set_ylabel(f"solution - truth [res. el. = {res_el * 1e3:.2f} nm]")
    axes[1].set_title(
        f"calibration: order-{result.solutions[0]['order']} solution per slit segment",
        fontsize=9,
    )
    axes[1].legend(fontsize=6)

    for i_seg in sorted({f["segment"] for f in result.obs_lines}):
        sel = [f for f in result.obs_lines if f["segment"] == i_seg]
        axes[2].errorbar(
            [f["expected_um"] for f in sel],
            [f["error_res_el"] for f in sel],
            yerr=[f["error_sigma"] for f in sel],
            fmt="o",
            ms=4,
            label=f"slit segment {i_seg}",
        )
    for sign in (-1, 1):
        axes[2].axhline(
            sign * limit,
            color="r",
            label=f"METIS-1360: |error| <= {limit:g}" if sign > 0 else None,
        )
    if "INJ_VAL" in result.header:
        inj = float(result.header["INJ_VAL"])
        axes[2].axhline(inj, color="grey", ls="--", label=f"injected (max) {inj:g}")
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].set_xlabel("laser wavelength [um]")
    axes[2].set_ylabel("lambda_solution(row) - lambda_laser [res. el.]")
    axes[2].set_title(
        "observation frame, calibration frame's solution (no new calibration)",
        fontsize=9,
    )
    axes[2].legend(fontsize=7)

    goal = result.verdicts.get(GOAL_KEY, "NOT EVALUATED")
    fig.suptitle(
        f"{result.run_name}: METIS-1360: {result.verdicts.get(REQ_ID, 'NOT EVALUATED')}"
        f" (goal, slit shift {result.measured.get('slit_shift_mas', np.nan):.2f} mas: "
        f"{goal}); LINE-SNR: {result.verdicts.get(SNR_KEY, 'NOT EVALUATED')}",
        fontsize=10,
    )
    fig.tight_layout()
    file_name = os.path.join(result.results_dir, f"{result.run_name}_wavecal.png")
    fig.savefig(file_name, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", file_name)
    return file_name


def _float_or_nan(value):
    return float(value) if value is not None else np.nan


@pipeline_stage(
    name="lss_opt_09_characterization",
    depends_on=("lss_opt_09_metis_1360_check",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="Characterization product (wavelength solutions, line errors)",
)
def characterization_product(result):  # pylint: disable=too-many-locals
    """
    The run's characterization data product (modules/characterization.py): the
    requirement's quantities and the calibration's quality (summary), the wavelength
    solution per slit segment (SOLUTIONS), the observation frame's lines placed with
    it (LINES) and the calibration frame's whole-slit line S/N (CALIB_SNR).

    OUTPUTS:
    - str: the written FITS file
    """
    cfg = result.analysis_cfg
    specs = {
        "max_error_res_el": {
            "description": "max |lambda from the calibration's solution - laser "
            "lambda| over the observation frame's lines and segments, in resolution "
            "elements (line FWHM)",
            "req_id": REQ_ID,
            "limit": ("<=", "max_error_res_el"),
        },
        "max_error_lam_um": {
            "description": "laser line of max_error_res_el",
            "unit": "um",
        },
        "slit_shift_mas": {
            "description": "|mean row shift| of the lines between the calibration and "
            "the observation frame, on sky",
            "unit": "mas",
            "req_id": GOAL_KEY,
            "limit": ("<=", "slit_repeatability_mas_ptv"),
        },
        "min_snr": {
            "description": "lowest whole-slit S/N of the expected laser lines "
            "(calibration frame)",
            "req_id": SNR_KEY,
            "limit": f">= {cfg.get('min_snr')}",
        },
        "calib_res_el_um": {
            "description": "resolution element: median line FWHM of the calibration "
            "fits",
            "unit": "um",
        },
        "calib_rms_res_el": {
            "description": "rms residual of the segment solutions, in resolution "
            "elements",
        },
        "calib_loo_max_res_el": {
            "description": "max leave-one-out interpolation error of the solutions, "
            "in resolution elements",
        },
        "calib_truth_max_res_el": {
            "description": "max deviation of the solutions from the true "
            "WAVELENGTH_MAP between the outer lines, in resolution elements (SIM "
            "cross-check)",
        },
    }
    quantities = characterization.quantities_from(
        result.measured,
        result.sigma,
        specs,
        verdicts=result.verdicts,
        limits=result.limits,
    )
    quantities += [
        characterization.quantity(
            "n_segments", len(result.solutions), "slit segments with a solution"
        ),
        characterization.quantity(
            "n_obs_lines",
            len(result.obs_lines),
            "observation-frame line fits (line x segment) placed with a solution",
        ),
        characterization.quantity(
            "n_lines_expected",
            len(result.expected_lines_um),
            "laser lines expected in the trace (LASERS card)",
        ),
        characterization.quantity(
            "n_slit_cols",
            0 if result.cols is None else int(np.size(result.cols)),
            "detector columns illuminated by the slit",
        ),
    ]
    extra = []
    if result.solutions:
        order = int(cfg["poly_order"])
        coeff_cols = []
        for k in range(order + 1):
            values = []
            for sol in result.solutions:
                # pad lower-order solutions (highest power first) to the config order
                c = np.concatenate(
                    [np.zeros(order + 1 - sol["coeffs"].size), sol["coeffs"]]
                )
                values.append(c[order - k])
            coeff_cols.append(
                (
                    f"c{k}",
                    np.array(values),
                    f"um / pix{k}" if k else "um",
                    f"coefficient of row^{k}",
                )
            )
        extra.append(
            characterization.table_hdu(
                "SOLUTIONS",
                [
                    (
                        "segment",
                        [s["segment"] for s in result.solutions],
                        "",
                        "slit segment index",
                    ),
                    (
                        "order",
                        [s["order"] for s in result.solutions],
                        "",
                        "polynomial order",
                    ),
                    (
                        "n_lines",
                        [s["rows"].size for s in result.solutions],
                        "",
                        "identified lines in the fit",
                    ),
                    (
                        "row_min",
                        [s["rows"].min() for s in result.solutions],
                        "pix",
                        "lowest line row",
                    ),
                    (
                        "row_max",
                        [s["rows"].max() for s in result.solutions],
                        "pix",
                        "highest line row",
                    ),
                    (
                        "rms_um",
                        [
                            float(np.sqrt(np.mean(s["residual_um"] ** 2)))
                            for s in result.solutions
                        ],
                        "um",
                        "rms residual",
                    ),
                    (
                        "truth_max_um",
                        [
                            float(np.nanmax(np.abs(s["truth_dev_um"])))
                            for s in result.solutions
                        ],
                        "um",
                        "max |solution - WAVELENGTH_MAP| between the outer lines",
                    ),
                ]
                + coeff_cols,
                comments=(
                    "Wavelength solution lambda(row) = sum_k c_k row^k per slit "
                    "segment, fitted to the laser lines of the calibration frame "
                    "(CALIB_BCKGD_SUBTED); row is the 0-based detector row.",
                ),
            )
        )
    if result.obs_lines:

        def col(key):
            return np.array([_float_or_nan(f.get(key)) for f in result.obs_lines])

        extra.append(
            characterization.table_hdu(
                "LINES",
                [
                    ("lambda_exp", col("expected_um"), "um", "laser wavelength"),
                    ("segment", col("segment").astype(int), "", "slit segment index"),
                    ("row", col("center"), "pix", "fitted line centre row"),
                    ("row_err", col("center_err"), "pix", "noise of row"),
                    (
                        "lambda_sol",
                        col("lam_solution_um"),
                        "um",
                        "wavelength at row from the calibration's solution",
                    ),
                    ("res_el", col("res_el_um"), "um", "resolution element (FWHM)"),
                    (
                        "error",
                        col("error_res_el"),
                        "",
                        "(lambda_sol - lambda_exp) / res_el",
                    ),
                    ("error_err", col("error_sigma"), "", "noise of error"),
                    (
                        "shift",
                        col("shift_px"),
                        "pix",
                        "row shift vs. the calibration frame",
                    ),
                    ("shift_err", col("shift_err_px"), "pix", "noise of shift"),
                    ("fwhm", col("fwhm_px"), "pix", "line FWHM"),
                    ("snr", col("snr"), "", "line flux / its noise"),
                ],
                comments=(
                    "One row per laser line fit (line x slit segment) of the "
                    "observation frame (BCKGD_SUBTED), placed with the calibration "
                    "frame's solution of its segment (METIS-1360).",
                ),
            )
        )
    if result.snr_lines:
        extra.append(
            characterization.table_hdu(
                "CALIB_SNR",
                [
                    (
                        "lambda",
                        [_float_or_nan(f.get("lam_um")) for f in result.snr_lines],
                        "um",
                        "line wavelength (map)",
                    ),
                    (
                        "lambda_exp",
                        [_float_or_nan(f.get("expected_um")) for f in result.snr_lines],
                        "um",
                        "matched laser (NaN: none)",
                    ),
                    (
                        "snr",
                        [_float_or_nan(f.get("snr")) for f in result.snr_lines],
                        "",
                        "whole-slit line S/N",
                    ),
                ],
                comments=(
                    "Laser lines of the calibration frame's whole-slit "
                    "spectrum and their S/N (test goal LINE-SNR).",
                ),
            )
        )
    return characterization.write_characterization(
        result.results_dir,
        "LSS-OPT-09",
        result.run_name,
        quantities,
        sim_header=result.header,
        input_files=(result.file_name,),
        extra_hdus=extra,
        cards=(
            ("BANDSET", result.band, "Band"),
            ("SLIT", result.slit, "LSS slit"),
            ("POLYORD", int(cfg["poly_order"]), "Wavelength solution order"),
            ("PIXSCALE", result.pixel_scale_mas, "Pixel scale mas"),
        ),
        comments=(
            "LSS-OPT-09 wavelength calibration: solution per slit segment from the "
            "calibration frame's laser lines, applied to the observation frame.",
        ),
        verdicts={
            key: result.verdicts[key]
            for key in (REQ_ID, GOAL_KEY, SNR_KEY)
            if key in result.verdicts
        },
    )


@pipeline_stage(
    name="lss_opt_09_log_test_outcome",
    depends_on=("lss_opt_09_metis_1360_check",),
    cluster=CLUSTER_LSS_WAVE,
    cluster_color=COLOR_LSS_WAVE,
    label="LSS-OPT-09 pass/fail",
)
def log_test_outcome(result):
    """
    Log the outcome of the run; the overall verdict is METIS-1360 (the goal and
    LINE-SNR are logged), compared with the injected truth (EXPECTED) for the pass /
    fail cases.

    OUTPUTS:
    - WavecalResult, with verdict_overall and consistent set
    """
    logging.info("--------------------------------------------------")
    logging.info("Run %s", result.run_name)
    for quantity, value in result.measured.items():
        logging.info(
            "  %s = %s (sigma %s)", quantity, value, result.sigma.get(quantity, "-")
        )
    for key, verdict in result.verdicts.items():
        logging.info("  %s: %s", key, verdict)
    result.verdict_overall = result.verdicts.get(REQ_ID, "NOT EVALUATED")
    result.consistent = analysis_common.compare_with_expected(
        result.run_name, result.verdict_overall, result.header
    )
    logging.info("LSS OPT 09 %s: %s", result.run_name, result.verdict_overall)
    return result


def log_summary(results):
    """
    Log a table of all runs and the verdicts over the reference frames (all LSS
    configurations as simulated): METIS-1360, its goal and LINE-SNR; the pass / fail
    cases test the analysis.

    OUTPUTS:
    - dict: METIS-1360, goal and LINE-SNR over the reference frames
    """
    logging.info("==================================================")
    logging.info("LSS-OPT-09 SUMMARY")
    fmt = "%-22s %-10s %-8s %-16s %-13s %-15s %-9s %-9s"
    logging.info(
        fmt,
        "run",
        "case",
        "inj.",
        "max |err| [re]",
        "METIS-1360",
        "goal (mas)",
        "min S/N",
        "LINE-SNR",
    )
    for res in results:
        logging.info(
            fmt,
            res.run_name,
            res.header.get("CASE", "-"),
            res.header.get("INJ_VAL", "-"),
            f"{res.measured.get('max_error_res_el', np.nan):.3f}"
            f"+/-{res.sigma.get('max_error_res_el', np.nan):.3f}",
            res.verdict_overall,
            f"{res.measured.get('slit_shift_mas', np.nan):.2f} "
            f"{res.verdicts.get(GOAL_KEY, '-')}",
            f"{res.measured.get('min_snr', np.nan):.0f}",
            res.verdicts.get(SNR_KEY, "-"),
        )
    refs = [r for r in results if r.header.get("CASE") == "reference"]
    combined = {}
    for key in (REQ_ID, GOAL_KEY, SNR_KEY):
        verdicts = [
            r.verdicts[key]
            for r in refs
            if r.verdicts.get(key, "NOT EVALUATED") != "NOT EVALUATED"
        ]
        combined[key] = (
            analysis_common.combine_verdicts(verdicts) if verdicts else "NOT EVALUATED"
        )
        logging.info(
            "%s over the %d reference configurations: %s", key, len(refs), combined[key]
        )
    inconsistent = [r.run_name for r in results if r.consistent is False]
    if inconsistent:
        logging.warning("! ------- verdict != EXPECTED for %s", inconsistent)
    logging.info("==================================================")
    return combined

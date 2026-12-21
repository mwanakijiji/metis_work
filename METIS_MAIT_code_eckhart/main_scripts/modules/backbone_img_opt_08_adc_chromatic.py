"""
Backbone of the IMG-OPT-08 ADC chromatic behaviour analysis
(IMG_OPT_08_adc_chromatic_behaviour_ANALYSIS.py), and the injection the SIM uses
(IMG_OPT_08_adc_chromatic_behaviour_SIM.py).

METIS-2757: METIS ADC correction shall be better than 3% rms (verified at Observatory
level, best effort in Leiden).

METIS has two ADCs, conjugated to zenith distances of 25 and 41 deg (airmass 1.10 and
1.33; IRDB METIS.yaml), in the L and M bands only (no ADC in N). In Leiden there is no
atmosphere: an ADC in the beam adds the opposite of the atmospheric dispersion it is
designed to correct. The test measures that chromatic displacement and compares it
with the nominal one.

Method (this first version: long-slit spectroscopy, not the IMG narrow-band filters of
the test description). The WCU laser lines go through the WCU pinhole (pinhole_lm, 7.5
mas, inside every LSS slit), so each line images as a spot. The dispersion runs along
the rows, so each spot's row is its wavelength and its column is its position along
the slit.
1. Spots (measure_frame_spots), in the ADC frame and in an ADC-out baseline frame of
   the same band: the spot column (column profile), the lines in the spectrum summed
   over the columns around it, matched to the expected lasers (LASERS card). Each
   line's along-slit profile (rows within row_half_window_px summed) is fitted with a
   Gaussian plus a constant, giving x +/- sigma_x and the row centroid y.
2. Measured ADC displacement d_meas(lambda) = x_ADC - x_baseline, per line (the
   baseline removes the instrument's own chromatic spot shifts, e.g. trace tilt).
3. Nominal ADC displacement d_nom(lambda) = x_nom,ADC - x_nom,out from the nominal line
   locations in the observing config (nominal_adc: a PLACEHOLDER until the form of the
   "nominal ADC performance" is known).
4. Residual r = d_meas - d_nom with its mean removed (an achromatic offset is alignment,
   not chromatic behaviour); metric = rms(r) / span, the span being the nominal
   dispersion the ADC corrects (dispersion_span_px, or max - min of d_nom over the
   lines). METIS-2757: metric <= 0.03, noise-aware (sigma from Monte Carlo draws of the
   centroids; verdict_with_noise). A missing expected line, or fewer than min_lines
   lines, makes the run INCONCLUSIVE.

Only the along-slit component of the ADC residual is measured: a shift across the slit
is indistinguishable from a wavelength shift. The placeholder assumes the ADC disperses
along the slit. ScopeSim's ADC (ADCWheel, const_90) is a transmission loss only, so the
SIM injects the displacement (shift_along_slit).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from pipeline_registry import CLUSTER_ADC, COLOR_ADC, pipeline_stage
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit

from . import analysis_common, characterization
from . import backbone_lss_opt_10_resolving_power as lines_mod
from .psf_grid_prep import load_fits_data

REQ_ID = "METIS-2757"
TEST_ID = "IMG-OPT-08"
BASELINE_KEY = "adc_out"
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


@dataclass
class AdcChromaticResult:  # pylint: disable=too-many-instance-attributes
    """One ADC frame (one band, one ADC) and its band's ADC-out baseline."""

    run_name: str
    band: str
    adc_key: str
    file_name: str
    baseline_file: str
    header: Any
    results_dir: str
    limits: dict
    analysis_cfg: dict
    nominal: dict  # lam_um -> {x_out, y_out, x_adc, y_adc}
    span_px: float
    expected_lines_um: list = field(default_factory=list)
    spots: list = field(default_factory=list)  # ADC frame, one dict per line
    spots_baseline: list = field(default_factory=list)
    pairs: list = field(default_factory=list)  # per line: both frames + nominal
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None


# ---------------------------------------------------------------- nominal (placeholder)


def nominal_lines(nominal_cfg, band, adc_key):
    """
    The nominal line locations of one band and ADC key from the observing config's
    nominal_adc section: lam_um -> (x_px, y_px).
    """
    return {
        float(d["lam_um"]): (float(d["x_px"]), float(d["y_px"]))
        for d in nominal_cfg[band][adc_key]["lines"]
    }


def nominal_table(nominal_cfg, band, adc_key, tol_um=1e-4):
    """
    Nominal ADC displacement of one band and ADC: per line in both the ADC's and the
    ADC-out lists (matched within tol_um), x/y of both and d_nom = x_adc - x_out.

    OUTPUTS:
    - dict: lam_um -> {x_out, y_out, x_adc, y_adc, d_nom}, sorted by wavelength
    """
    out = nominal_lines(nominal_cfg, band, BASELINE_KEY)
    adc = nominal_lines(nominal_cfg, band, adc_key)
    table = {}
    for lam in sorted(adc):
        match = [v for v in out if abs(v - lam) <= tol_um]
        if not match:
            logging.warning(
                "! ------- nominal %s %s: %.4f um has no %s location",
                band,
                adc_key,
                lam,
                BASELINE_KEY,
            )
            continue
        x_out, y_out = out[match[0]]
        x_adc, y_adc = adc[lam]
        table[lam] = {
            "x_out": x_out,
            "y_out": y_out,
            "x_adc": x_adc,
            "y_adc": y_adc,
            "d_nom": x_adc - x_out,
        }
    return table


def dispersion_span(nominal_cfg, band, adc_key):
    """
    Denominator of the METIS-2757 metric [px]: the ADC's dispersion_span_px if set,
    else max - min of the nominal displacement d_nom over the lines.
    """
    span = nominal_cfg[band][adc_key].get("dispersion_span_px")
    if span is not None:
        return float(span)
    d_nom = [v["d_nom"] for v in nominal_table(nominal_cfg, band, adc_key).values()]
    return float(np.ptp(d_nom)) if len(d_nom) > 1 else np.nan


def match_nominal(lam_um, table, tol_um):
    """The entry of a nominal_table within tol_um of lam_um (nearest), else None."""
    if not table:
        return None
    lams = np.array(list(table))
    i = int(np.argmin(np.abs(lams - float(lam_um))))
    return table[float(lams[i])] if abs(lams[i] - float(lam_um)) <= tol_um else None


# ---------------------------------------------------------------- SIM injection


def perturbation_pattern(lam_um, lam_lines):
    """
    Shape of the injected residual: the Legendre polynomial P3 of the wavelength
    normalised to [-1, 1] over the lines, made mean-free with unit rms over lam_lines
    (so that inject x span x pattern has, at the lines, rms = inject x span exactly).
    Evaluated at lam_um (NaN stays NaN).
    """
    lam_lines = np.asarray(lam_lines, dtype=float)
    mid = 0.5 * (lam_lines.max() + lam_lines.min())
    half = 0.5 * np.ptp(lam_lines)

    def p3(lam):
        t = (np.asarray(lam, dtype=float) - mid) / half
        return 0.5 * (5.0 * t**3 - 3.0 * t)

    at_lines = p3(lam_lines)
    mean = at_lines.mean()
    rms = np.sqrt(np.mean((at_lines - mean) ** 2))
    return (p3(lam_um) - mean) / rms


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def displacement_per_row(lam_rows, lam_nom, d_nom, inject_frac, span_px, lam_lines):
    """
    The along-slit shift [px] the SIM gives each row: the nominal ADC displacement
    interpolated in wavelength with a natural cubic spline (smooth: a kink at a line,
    as from linear interpolation, would bias the centroid of its spot, which spans
    several rows; extrapolated beyond the outermost lines), plus
    inject_frac x span_px x perturbation_pattern (the injected METIS-2757 residual,
    rms / span = inject_frac at the lines). Rows without a wavelength get 0.
    """
    lam_rows = np.asarray(lam_rows, dtype=float)
    order = np.argsort(lam_nom)
    lam_nom = np.asarray(lam_nom, dtype=float)[order]
    d_nom = np.asarray(d_nom, dtype=float)[order]
    good = np.isfinite(lam_rows)
    shift = np.zeros_like(lam_rows)
    if len(lam_nom) >= 3:
        spline = CubicSpline(lam_nom, d_nom, bc_type="natural", extrapolate=True)
        shift[good] = spline(lam_rows[good])
    else:
        shift[good] = np.interp(lam_rows[good], lam_nom, d_nom)
    if inject_frac:
        shift[good] += (
            float(inject_frac)
            * float(span_px)
            * perturbation_pattern(lam_rows[good], lam_lines)
        )
    return shift


def shift_along_slit(signal, dx_per_row, order=3):
    """
    Shift each row of a frame (rows = wavelength) along the slit (columns) by
    dx_per_row [px] (cubic spline, flux conserved away from the edges): the SIM's
    ADC displacement.
    """
    out = np.asarray(signal, dtype=float).copy()
    for row in np.flatnonzero(np.asarray(dx_per_row) != 0):
        out[row] = ndimage.shift(
            out[row], float(dx_per_row[row]), order=order, mode="nearest"
        )
    return out


# ---------------------------------------------------------------- measurement


def gauss_const(x, amp, center, sigma, offset):
    """Gaussian plus a constant."""
    return amp * np.exp(-0.5 * ((x - center) / sigma) ** 2) + offset


def spot_column(frame, smooth_px=3):
    """Column of the pinhole spots: peak of the column profile (summed over rows)."""
    profile = ndimage.uniform_filter1d(
        np.asarray(frame, dtype=float).sum(axis=0), int(smooth_px)
    )
    return int(np.argmax(profile))


def spot_columns(frame, cfg):
    """Columns within col_half_window_px of the spot column (inside the frame)."""
    c0 = spot_column(frame, cfg.get("smooth_px", 3))
    half = int(cfg["col_half_window_px"])
    return np.arange(max(c0 - half, 0), min(c0 + half + 1, frame.shape[1]))


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def fit_profile(coords, profile, err, guess_center, guess_sigma=1.7):
    """
    Gaussian + constant fit of a 1D profile with per-sample noise err.

    OUTPUTS:
    - dict: center, center_err, sigma, amp, offset, flux, chi2_red; or None if the
      fit fails
    """
    coords = np.asarray(coords, dtype=float)
    profile = np.asarray(profile, dtype=float)
    p0 = [
        max(float(profile.max() - np.median(profile)), 1e-6),
        float(guess_center),
        float(guess_sigma),
        float(np.median(profile)),
    ]
    bounds = (
        [0.0, coords[0], 0.3, -np.inf],
        [np.inf, coords[-1], 0.5 * (coords[-1] - coords[0]), np.inf],
    )
    try:
        popt, pcov = curve_fit(
            gauss_const,
            coords,
            profile,
            p0=p0,
            sigma=err,
            absolute_sigma=True,
            bounds=bounds,
            maxfev=10000,
        )
    except (RuntimeError, ValueError):
        return None
    resid = (profile - gauss_const(coords, *popt)) / err
    return {
        "center": float(popt[1]),
        "center_err": float(np.sqrt(pcov[1, 1])),
        "sigma": float(popt[2]),
        "amp": float(popt[0]),
        "offset": float(popt[3]),
        "flux": float(popt[0] * popt[2] * np.sqrt(2.0 * np.pi)),
        "chi2_red": float(np.sum(resid**2) / max(len(coords) - 4, 1)),
    }


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def measure_frame_spots(frame, lam_map, cfg, gain_e, ndit, expected_um=()):
    """
    The laser spots of a pinhole long-slit frame (module docstring, step 1).

    INPUTS:
    - frame (ndarray): background-subtracted frame (rows = wavelength)
    - lam_map (ndarray): wavelength per pixel [um] (WAVELENGTH_MAP)
    - cfg (dict): img_opt_08 analysis parameters
    - gain_e (float): e- / ADU; ndit (int): frames averaged (photon noise)
    - expected_um (iterable): expected laser lines [um]

    OUTPUTS:
    - list[dict]: per line found: lam_um (row's wavelength at the spot column),
      expected_um (matched laser, or None), x, x_err (along-slit centroid, column
      px), y, y_err (row centroid), fwhm_x [px], flux, snr, chi2_red
    """
    frame = np.asarray(frame, dtype=float)
    cols = spot_columns(frame, cfg)
    _, _, bg_std = sigma_clipped_stats(frame, sigma=3.0)
    spectrum = frame[:, cols].sum(axis=1)
    peaks = lines_mod.find_lines(
        spectrum,
        lines_mod.spectrum_noise(spectrum),
        cfg["detect_nsigma"],
        cfg["min_sep_px"],
    )
    lam_rows = lines_mod.row_wavelengths(lam_map, cols)
    half_r = int(cfg["row_half_window_px"])
    phot = float(gain_e) * float(ndit)
    spots = []
    for peak in peaks:
        r0, r1 = max(peak - half_r, 0), min(peak + half_r + 1, frame.shape[0])
        cutout = frame[r0:r1, cols]
        # along the slit: rows summed
        prof_x = cutout.sum(axis=0)
        err_x = np.sqrt((r1 - r0) * bg_std**2 + np.clip(prof_x, 0, None) / phot)
        fit_x = fit_profile(cols, prof_x, err_x, cols[int(np.argmax(prof_x))])
        # along the dispersion: columns summed
        rows = np.arange(r0, r1)
        prof_y = cutout.sum(axis=1)
        err_y = np.sqrt(cols.size * bg_std**2 + np.clip(prof_y, 0, None) / phot)
        fit_y = fit_profile(rows, prof_y, err_y, peak)
        if fit_x is None or fit_y is None:
            logging.warning("! ------- spot at row %s: fit failed", peak)
            continue
        lam = float(lam_rows[peak])
        flux_err = np.sqrt(np.sum(err_x**2))
        spots.append(
            {
                "lam_um": lam,
                "expected_um": lines_mod.match_expected(
                    lam, list(expected_um), cfg["match_tol_um"]
                ),
                "x": fit_x["center"],
                "x_err": fit_x["center_err"],
                "y": fit_y["center"],
                "y_err": fit_y["center_err"],
                "fwhm_x": FWHM_PER_SIGMA * fit_x["sigma"],
                "flux": fit_x["flux"],
                "snr": fit_x["flux"] / flux_err if flux_err > 0 else np.nan,
                "chi2_red": fit_x["chi2_red"],
            }
        )
    return spots


def residual_metric(d_meas, d_nom, span_px):
    """
    METIS-2757 metric: rms of (d_meas - d_nom) after removing its mean, / span_px.

    OUTPUTS:
    - float: rms / span
    - float: rms [px]
    - float: mean offset [px] (removed)
    - ndarray: residuals [px] (mean removed)
    """
    resid = np.asarray(d_meas, dtype=float) - np.asarray(d_nom, dtype=float)
    offset = float(np.mean(resid))
    resid = resid - offset
    rms = float(np.sqrt(np.mean(resid**2)))
    return rms / float(span_px), rms, offset, resid


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def metric_sigma(d_meas, d_err, d_nom, span_px, n_mc, seed=0):
    """
    Noise of residual_metric: std over n_mc draws of d_meas within d_err (Gaussian).
    Also returns the mean of the draws (rms is biased high by noise).
    """
    rng = np.random.default_rng(seed)
    d_meas = np.asarray(d_meas, dtype=float)
    d_err = np.asarray(d_err, dtype=float)
    draws = [
        residual_metric(d_meas + rng.normal(0.0, d_err), d_nom, span_px)[0]
        for _ in range(int(n_mc))
    ]
    return float(np.std(draws)), float(np.mean(draws))


# ---------------------------------------------------------------- stages


def lasers_of(header):
    """Expected laser lines [um] (LASERS card of the SIM file)."""
    return lines_mod.lasers_of(header)


def populate_run(state, observing):
    """
    Set up one run (one ADC frame) from a data state: primary header, expected laser
    lines, the nominal ADC displacement (placeholder nominal_adc of the observing
    config) and its span, the IMG-OPT-08 parameters and limits.

    OUTPUTS:
    - AdcChromaticResult
    """
    cfg = observing["img_opt_08"]
    header = fits.getheader(state["file_name_abs"], 0)
    analysis_common.log_injected_truth(header)
    run_name = (
        state.get("run_name")
        or os.path.splitext(os.path.basename(state["file_name_abs"]))[0]
    )
    band, adc_key = state["band"], state["adc_key"]
    logging.info(
        "Run %s: %s (baseline %s)",
        run_name,
        os.path.basename(state["file_name_abs"]),
        os.path.basename(state["baseline_file_abs"]),
    )
    logging.info(
        "! -- nominal ADC performance (nominal_adc in the observing config) is a "
        "PLACEHOLDER"
    )
    return AdcChromaticResult(
        run_name=run_name,
        band=band,
        adc_key=adc_key,
        file_name=state["file_name_abs"],
        baseline_file=state["baseline_file_abs"],
        header=header,
        results_dir=state["results_write_dir"],
        limits=dict(cfg["limits"][REQ_ID]),
        analysis_cfg=cfg,
        nominal=nominal_table(cfg["nominal_adc"], band, adc_key, cfg["match_tol_um"]),
        span_px=dispersion_span(cfg["nominal_adc"], band, adc_key),
        expected_lines_um=lasers_of(header),
    )


def _frame_spots(file_name, cfg, band, expected_um):
    frame, _ = load_fits_data(file_name, hdu_index="BCKGD_SUBTED")
    lam_map = fits.getdata(file_name, "WAVELENGTH_MAP").astype(float)
    ndit = int(fits.getheader(file_name, 0).get("NDIT", 1))
    return measure_frame_spots(
        frame.astype(float),
        lam_map,
        cfg,
        cfg["gain_e_per_adu"][band],
        ndit,
        expected_um,
    )


@pipeline_stage(
    name="img_opt_08_measure_spots",
    depends_on=("generate_img_opt_08_sim",),
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="Laser spot centroids along the slit (ADC frame + ADC-out baseline)",
)
def measure_spots(result):
    """
    Spot centroids of every laser line in the ADC frame and in the band's ADC-out
    baseline (measure_frame_spots), paired by their matched laser line, with the
    nominal locations of the line (within match_tol_um).

    OUTPUTS:
    - AdcChromaticResult, with spots, spots_baseline and pairs
    """
    cfg = result.analysis_cfg
    result.spots = _frame_spots(
        result.file_name, cfg, result.band, result.expected_lines_um
    )
    result.spots_baseline = _frame_spots(
        result.baseline_file, cfg, result.band, result.expected_lines_um
    )
    base = {s["expected_um"]: s for s in result.spots_baseline if s["expected_um"]}
    pairs = []
    for spot in result.spots:
        lam = spot["expected_um"]
        if lam is None or lam not in base:
            continue
        nom = match_nominal(lam, result.nominal, cfg["match_tol_um"])
        pairs.append(
            {
                "lam_um": lam,
                "x_adc": spot["x"],
                "x_adc_err": spot["x_err"],
                "x_out": base[lam]["x"],
                "x_out_err": base[lam]["x_err"],
                "y_adc": spot["y"],
                "y_out": base[lam]["y"],
                "snr_adc": spot["snr"],
                "snr_out": base[lam]["snr"],
                "fwhm_x": spot["fwhm_x"],
                "nominal": nom,
            }
        )
    result.pairs = sorted(pairs, key=lambda d: d["lam_um"])
    logging.info(
        "%s: %s spots (ADC frame), %s (baseline), %s paired; expected %s um",
        result.run_name,
        len(result.spots),
        len(result.spots_baseline),
        len(result.pairs),
        result.expected_lines_um,
    )
    for p in result.pairs:
        nom = p["nominal"] or {}
        logging.info(
            "  %.4f um: x_adc %.4f +/- %.4f, x_out %.4f +/- %.4f px (nominal %s, %s); "
            "y_adc %.2f (nominal %s); S/N %.0f, %.0f; FWHM_x %.2f px",
            p["lam_um"],
            p["x_adc"],
            p["x_adc_err"],
            p["x_out"],
            p["x_out_err"],
            nom.get("x_adc"),
            nom.get("x_out"),
            p["y_adc"],
            nom.get("y_adc"),
            p["snr_adc"],
            p["snr_out"],
            p["fwhm_x"],
        )
    return result


@pipeline_stage(
    name="img_opt_08_metis_2757_check",
    depends_on=("img_opt_08_measure_spots",),
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="METIS-2757: ADC residual rms <= 3% of the nominal dispersion",
)
def metis_2757_check(result):  # pylint: disable=too-many-locals
    """
    METIS-2757 (module docstring, steps 2-4): residual of the measured ADC
    displacement from the nominal one, mean removed, rms / span <= limit (0.03),
    noise-aware; INCONCLUSIVE if an expected line is missing from either frame or
    from the nominal table, or with fewer than min_lines lines.

    OUTPUTS:
    - AdcChromaticResult, with measured / sigma (residual_rms_frac, ...),
      per-pair d_meas, d_nom, residual, and verdicts['METIS-2757']
    """
    cfg = result.analysis_cfg
    limit = float(result.limits["residual_rms_frac"])
    usable = [p for p in result.pairs if p["nominal"] is not None]
    missing = sorted(set(result.expected_lines_um) - {p["lam_um"] for p in usable})
    if missing:
        logging.warning(
            "! ------- %s: expected line(s) %s um missing from the ADC frame, the "
            "baseline or the nominal table",
            result.run_name,
            missing,
        )
    if len(usable) < int(cfg["min_lines"]) or not np.isfinite(result.span_px):
        logging.warning(
            "! ------- %s: %s usable lines (< %s) or no span: INCONCLUSIVE",
            result.run_name,
            len(usable),
            cfg["min_lines"],
        )
        result.verdicts[REQ_ID] = "INCONCLUSIVE"
        return result
    d_meas = np.array([p["x_adc"] - p["x_out"] for p in usable])
    d_err = np.array([np.hypot(p["x_adc_err"], p["x_out_err"]) for p in usable])
    d_nom = np.array([p["nominal"]["d_nom"] for p in usable])
    metric, rms, offset, resid = residual_metric(d_meas, d_nom, result.span_px)
    sigma, mc_mean = metric_sigma(d_meas, d_err, d_nom, result.span_px, cfg["n_mc"])
    for p, dm, dn, r in zip(usable, d_meas, d_nom, resid):
        p.update({"d_meas": float(dm), "d_nom": float(dn), "residual": float(r)})
    # noise floor: the expected rms of pure noise (mean removed)
    noise_floor = float(np.sqrt(np.mean(d_err**2) * (len(usable) - 1) / len(usable)))
    result.measured.update(
        {
            "residual_rms_frac": metric,
            "residual_rms_px": rms,
            "mean_offset_px": offset,
            "span_px": float(result.span_px),
            "nominal_disp_ptp_px": float(np.ptp(d_nom)),
            "measured_disp_ptp_px": float(np.ptp(d_meas)),
            "noise_floor_frac": noise_floor / float(result.span_px),
            "centroid_err_median_px": float(np.median(d_err)),
            "n_lines": len(usable),
        }
    )
    result.sigma["residual_rms_frac"] = sigma
    verdicts = [
        analysis_common.verdict_with_noise(metric, sigma, limit, cfg["n_sigma"])
    ]
    if missing:
        verdicts.append("INCONCLUSIVE")
    result.verdicts[REQ_ID] = analysis_common.combine_verdicts(verdicts)
    logging.info(
        "%s METIS-2757: residual rms %.4f px / span %.3f px = %.4f +/- %.4f (MC mean "
        "%.4f; noise floor %.4f) vs. <= %.3f -> %s; mean offset %.4f px removed, %s "
        "lines",
        result.run_name,
        rms,
        result.span_px,
        metric,
        sigma,
        mc_mean,
        result.measured["noise_floor_frac"],
        limit,
        result.verdicts[REQ_ID],
        offset,
        len(usable),
    )
    return result


def _col(pairs, key, sub=None):
    if sub is None:
        return np.array([float(p.get(key, np.nan)) for p in pairs])
    return np.array([float((p.get(key) or {}).get(sub, np.nan)) for p in pairs])


@pipeline_stage(
    name="img_opt_08_characterization",
    depends_on=("img_opt_08_metis_2757_check",),
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="Characterization product: ADC residual, per-line spot positions",
)
def characterization_product(result):
    """
    The run's characterization product (modules/characterization.py) in
    result.results_dir: summary (METIS-2757 residual rms / span, rms and offset in
    px, spans, noise floor, number of lines) and the LINES table (per line: spot
    positions in both frames, measured and nominal displacement, residual).

    OUTPUTS:
    - str: the written FITS file
    """
    limit = float(result.limits["residual_rms_frac"])
    specs = {
        "residual_rms_frac": {
            "description": "rms of (measured - nominal ADC displacement along the "
            "slit), mean removed, / nominal dispersion span",
            "req_id": REQ_ID,
            "limit": f"<= {limit:g}",
        },
        "residual_rms_px": {
            "description": "rms of the residual displacement (mean removed)",
            "unit": "pix",
        },
        "mean_offset_px": {
            "description": "mean residual (achromatic offset, removed)",
            "unit": "pix",
        },
        "span_px": {
            "description": "nominal dispersion span (denominator of the metric)",
            "unit": "pix",
        },
        "nominal_disp_ptp_px": {
            "description": "max - min of the nominal ADC displacement over the lines",
            "unit": "pix",
        },
        "measured_disp_ptp_px": {
            "description": "max - min of the measured ADC displacement over the lines",
            "unit": "pix",
        },
        "noise_floor_frac": {
            "description": "expected residual_rms_frac of centroid noise alone",
        },
        "centroid_err_median_px": {
            "description": "median noise of the measured displacement per line",
            "unit": "pix",
        },
        "n_lines": {"description": "laser lines used (both frames + nominal)"},
    }
    quantities = characterization.quantities_from(
        result.measured,
        result.sigma,
        specs,
        verdicts=result.verdicts,
    )
    extra = []
    pairs = [p for p in result.pairs if "d_meas" in p]
    if pairs:
        extra.append(
            characterization.table_hdu(
                "LINES",
                [
                    ("lambda", _col(pairs, "lam_um"), "um", "laser line"),
                    ("x_adc", _col(pairs, "x_adc"), "pix", "spot column, ADC frame"),
                    ("x_adc_err", _col(pairs, "x_adc_err"), "pix", "noise of x_adc"),
                    ("x_out", _col(pairs, "x_out"), "pix", "spot column, ADC out"),
                    ("x_out_err", _col(pairs, "x_out_err"), "pix", "noise of x_out"),
                    ("d_meas", _col(pairs, "d_meas"), "pix", "x_adc - x_out"),
                    ("d_nom", _col(pairs, "d_nom"), "pix", "nominal x_adc - x_out"),
                    (
                        "residual",
                        _col(pairs, "residual"),
                        "pix",
                        "d_meas - d_nom, mean removed",
                    ),
                    ("y_adc", _col(pairs, "y_adc"), "pix", "spot row, ADC frame"),
                    (
                        "y_nom",
                        _col(pairs, "nominal", "y_adc"),
                        "pix",
                        "nominal spot row, ADC frame",
                    ),
                    ("snr_adc", _col(pairs, "snr_adc"), "", "spot S/N, ADC frame"),
                    ("fwhm_x", _col(pairs, "fwhm_x"), "pix", "spot FWHM along slit"),
                ],
                comments=(
                    "One row per WCU laser line: pinhole spot positions along the "
                    "slit with the ADC in and out, and the ADC displacement vs. the "
                    "nominal one (PLACEHOLDER nominal_adc).",
                ),
            )
        )
    return characterization.write_characterization(
        result.results_dir,
        TEST_ID,
        result.run_name,
        quantities,
        sim_header=result.header,
        input_files=(result.file_name, result.baseline_file),
        extra_hdus=extra,
        verdicts={REQ_ID: result.verdicts.get(REQ_ID, "NOT EVALUATED")},
        cards=(
            ("BANDSET", result.band, "Band"),
            ("ADC_KEY", result.adc_key, "ADC (nominal_adc key)"),
            ("SLIT", str(result.header.get("SLIT", "")), "LSS slit"),
            ("NOMPLH", True, "Nominal ADC performance is a placeholder"),
        ),
        comments=(
            "ADC chromatic behaviour from WCU laser spots (pinhole in the LSS slit): "
            "displacement along the slit with the ADC in minus ADC out, vs. the "
            "nominal displacement (METIS-2757: residual rms <= 3% of the nominal "
            "dispersion).",
        ),
    )


@pipeline_stage(
    name="img_opt_08_fyi_plots",
    depends_on=("img_opt_08_metis_2757_check",),
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    fyi=True,
    label="FYI plots",
)
def plot_run(result):
    """
    FYI plot in result.results_dir: measured and nominal ADC displacement vs.
    wavelength, and the residual (mean removed) with the +/- limit x span band.

    OUTPUTS:
    - str: written plot file, or None if nothing was measured
    """
    pairs = [p for p in result.pairs if "d_meas" in p]
    if not pairs:
        return None
    os.makedirs(result.results_dir, exist_ok=True)
    lam = _col(pairs, "lam_um")
    err = np.hypot(_col(pairs, "x_adc_err"), _col(pairs, "x_out_err"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].errorbar(
        lam,
        _col(pairs, "d_meas") - result.measured["mean_offset_px"],
        yerr=err,
        fmt="o",
        ms=4,
        label="measured x_ADC - x_out (mean offset removed)",
    )
    axes[0].plot(lam, _col(pairs, "d_nom"), "s--", ms=4, label="nominal (PLACEHOLDER)")
    axes[0].set_xlabel("wavelength [um]")
    axes[0].set_ylabel("displacement along the slit [pix]")
    axes[0].set_title(f"{result.band}, {result.adc_key}: ADC displacement", fontsize=9)
    axes[0].legend(fontsize=7)
    band = float(result.limits["residual_rms_frac"]) * result.span_px
    axes[1].errorbar(lam, _col(pairs, "residual"), yerr=err, fmt="o", ms=4)
    axes[1].axhspan(-band, band, color="g", alpha=0.15, label="+/- 3% x span")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("wavelength [um]")
    axes[1].set_ylabel("residual [pix]")
    axes[1].set_title(
        f"residual rms / span = {result.measured['residual_rms_frac']:.4f} "
        f"+/- {result.sigma.get('residual_rms_frac', np.nan):.4f}",
        fontsize=9,
    )
    axes[1].legend(fontsize=7)
    fig.suptitle(
        f"{result.run_name}: {REQ_ID}: {result.verdicts.get(REQ_ID, 'NOT EVALUATED')}",
        fontsize=10,
    )
    fig.tight_layout()
    file_name = os.path.join(result.results_dir, f"{result.run_name}_adc.png")
    fig.savefig(file_name, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", file_name)
    return file_name


@pipeline_stage(
    name="img_opt_08_log_test_outcome",
    depends_on=("img_opt_08_metis_2757_check",),
    cluster=CLUSTER_ADC,
    cluster_color=COLOR_ADC,
    label="IMG-OPT-08 pass/fail",
)
def log_test_outcome(result):
    """
    Log the outcome of the run (METIS-2757 for its band and ADC) and compare it with
    the injected truth (EXPECTED).

    OUTPUTS:
    - AdcChromaticResult, with verdict_overall and consistent set
    """
    logging.info("--------------------------------------------------")
    logging.info("Run %s", result.run_name)
    for name, value in result.measured.items():
        logging.info("  %s = %s (sigma %s)", name, value, result.sigma.get(name, "-"))
    result.verdict_overall = result.verdicts.get(REQ_ID, "NOT EVALUATED")
    logging.info("  %s: %s", REQ_ID, result.verdict_overall)
    result.consistent = analysis_common.compare_with_expected(
        result.run_name, result.verdict_overall, result.header
    )
    logging.info("IMG OPT 08 %s: %s", result.run_name, result.verdict_overall)
    return result


def log_summary(results):
    """
    Log a table of all runs and METIS-2757 over the 'nominal' frames (each ADC
    injected exactly at its nominal displacement; the pass / fail cases test the
    analysis).

    OUTPUTS:
    - str: METIS-2757 over the nominal frames
    """
    logging.info("==================================================")
    logging.info("IMG-OPT-08 SUMMARY")
    fmt = "%-36s %-4s %-9s %-8s %-8s %-18s %-13s %-9s"
    logging.info(
        fmt, "run", "band", "ADC", "case", "inj.", "rms/span", "METIS-2757", "expected"
    )
    for res in results:
        logging.info(
            fmt,
            res.run_name,
            res.band,
            res.adc_key,
            res.header.get("CASE", "-"),
            res.header.get("INJ_VAL", "-"),
            f"{res.measured.get('residual_rms_frac', np.nan):.4f} +/- "
            f"{res.sigma.get('residual_rms_frac', np.nan):.4f}",
            res.verdict_overall,
            res.header.get("EXPECTED", "-"),
        )
    nominal = [r for r in results if r.header.get("CASE") == "nominal"]
    overall = (
        analysis_common.combine_verdicts(r.verdict_overall for r in nominal)
        if nominal
        else "NOT EVALUATED"
    )
    logging.info(
        "METIS-2757 (nominal frames: %s): %s",
        sorted({(r.band, r.adc_key) for r in nominal}),
        overall,
    )
    inconsistent = [r.run_name for r in results if r.consistent is False]
    if inconsistent:
        logging.warning("! ------- verdict != EXPECTED for %s", inconsistent)
    logging.info("==================================================")
    return overall

"""
LSS-RAD-12 imaging filter transmission: analysis of the long-slit frames per imager
filter and the pinhole-grid imaging frames written by
LSS_RAD_12_imaging_filter_transmission_SIM.py. Ported from D. Gasman's (MPIA)
LSS_RAD_12_imaging_filter_transmission.ipynb (danny_unfinished_work/LSS/
LSS_RAD_12_imaging_filter_transmission/LSS_RAD_12_simulation_analysis/).

Two kinds of runs (data states, 'kind'):

- 'ratio': a filter's long-slit frame divided by its band's *_spec frame (rates,
  BCKGD_SUBTED / (DIT x BB_APER), BB_APER from the BB aperture mask of the Table 1-4
  step), compared with the ratio of the lab transmission curves (the IRDB
  TC_filter_*.dat files) on the per-pixel wavelength map (the files' WAVELENGTH_MAP
  extension, the notebook's lambdaMap_<band>.dat), inside the slit
  (slit_mask, from the *_spec frame; the notebook's slitMask<band>.dat):
  - in band (lab T_filter > in_band_transmission): the measured / lab ratio, averaged
    over the slit pixels of each detector row (one wavelength per row), must be within
    in_band_deviation of 1 (the notebook's 10%) for every row (filter_ratio_check),
  - out of band (lab T_filter <= out_of_band_transmission, inside the *_spec band):
    the leakage, sum of the filter frame / sum of the *_spec frame over those pixels,
    must not exceed 1e-4 (1e-3 for the narrowest L-band filters; and 1e-5 on the red
    side of IB_4.05 and CO_ref) (METIS-3849, metis_3849_check).
- 'fov': aperture photometry of the pinhole-grid spots across an imaging frame: the
  largest deviation from the brightest spot, (max - flux) / max, over the spots within
  fov_radius_frac (80%, radial) of the FoV detected at S/N >= min_snr (100), must not
  exceed 1% (METIS-2595, metis_2595_check).

Verdicts are noise-aware (analysis_common.verdict_with_noise), so a quantity lost in
the noise is INCONCLUSIVE, not FAIL. METIS-2757 (RSRF accuracy) is not evaluated here
(IMG-RAD-07 METIS-3291 characterizes the RSRF).
"""

import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from astropy.io import ascii as ascii_io
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.aperture import (
    ApertureStats,
    CircularAnnulus,
    CircularAperture,
    aperture_photometry,
)
from photutils.detection import DAOStarFinder
from pipeline_registry import CLUSTER_LSS_FILT, COLOR_LSS_FILT, pipeline_stage
from scipy.ndimage import gaussian_filter1d

from . import analysis_common, characterization, rsrf_common
from .paths import irdb_dir
from .psf_grid_prep import load_fits_data

REQUIREMENTS = ("FILTER-RATIO", "METIS-3849", "METIS-2595", "METIS-2757")
# binning of the in-band ratio map in the characterization product (RATIO_DEV)
RATIO_DEV_BIN = 8


@dataclass
class RatioRunResult:  # pylint: disable=too-many-instance-attributes
    """One long-slit filter-ratio run (filter vs. its band's *_spec filter)."""

    run_name: str
    band: str
    filter: str
    spec_filter: str
    det_key: str
    file_name: str
    spec_file_name: str
    header: Any
    results_dir: str
    limits: dict
    analysis_cfg: dict
    rows: dict = field(default_factory=dict)  # per-row profiles for the plots
    maps: dict = field(default_factory=dict)  # 2D maps for the plots
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None


@dataclass
class FovRunResult:  # pylint: disable=too-many-instance-attributes
    """One imaging pinhole-grid run (photometry across the FoV)."""

    run_name: str
    filter: str
    det_key: str
    file_name: str
    header: Any
    results_dir: str
    limits: dict
    analysis_cfg: dict
    spots: dict = field(default_factory=dict)  # x, y, flux, sigma, snr, used
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None


# ---------------------------------------------------------------- pure helpers


def read_filter_curve(observing, det_key, filt):
    """Lab transmission curve of a filter (IRDB TC_filter_<filt>.dat): (um, T)."""
    table = ascii_io.read(
        rsrf_common.filter_file_of(observing, det_key, filt, irdb_dir())
    )
    return (
        np.asarray(table["wavelength"], dtype=float),
        np.asarray(table["transmission"], dtype=float),
    )


def curve_on_map(curve, lam_map):
    """Transmission curve on a wavelength map (0 outside the curve, NaN kept)."""
    lam, trans = curve
    out = np.interp(np.nan_to_num(lam_map, nan=-1.0), lam, trans, left=0.0, right=0.0)
    return np.where(np.isfinite(lam_map), out, np.nan)


def slit_mask(frame, percent=20.0, smooth_px=3.0, min_row_frac=0.01):
    """
    Pixels sampling the slit (ported from LSS_funcs.make_slit_mask): in each row whose
    smoothed maximum exceeds min_row_frac x that of the frame, the pixels above
    percent % of the row's smoothed maximum.

    OUTPUTS:
    - ndarray: bool mask
    """
    frame = np.asarray(frame, dtype=float)
    smooth = gaussian_filter1d(frame, float(smooth_px), axis=1)
    row_max = np.max(smooth, axis=1)
    rows_ok = row_max > float(min_row_frac) * np.max(row_max)
    return rows_ok[:, None] & (frame > float(percent) / 100.0 * row_max[:, None])


def red_side_mask(lam_map, curve):
    """Wavelengths redward of the curve's red half-maximum edge."""
    lam, trans = curve
    above = np.flatnonzero(trans >= 0.5 * np.max(trans))
    red_edge = float(lam[above[-1]])
    return np.nan_to_num(lam_map, nan=-1.0) > red_edge, red_edge


def row_deviation(ratio_dev, region):
    """
    Per-row mean of ratio_dev over region and its standard error (std / sqrt(n));
    rows with fewer than 3 pixels are NaN.

    OUTPUTS:
    - ndarray: mean per row
    - ndarray: standard error per row
    """
    vals = np.where(region, ratio_dev, np.nan)
    num = np.sum(region, axis=1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN
        mean = np.nanmean(vals, axis=1)
        sem = np.nanstd(vals, axis=1) / np.sqrt(np.maximum(num, 1))
    bad = num < 3
    return np.where(bad, np.nan, mean), np.where(bad, np.nan, sem)


def leakage(rate_f, rate_spec, region):
    """
    Out-of-band leakage over region: sum(rate_f) / sum(rate_spec), and its noise
    std(rate_f) x sqrt(n) / sum(rate_spec) (the filter frame's scatter there).

    OUTPUTS:
    - float: leakage (nan if region is empty)
    - float: sigma
    - int: number of pixels
    """
    n = int(np.count_nonzero(region))
    if n < 10:
        return np.nan, np.nan, n
    total_spec = float(np.sum(rate_spec[region]))
    value = float(np.sum(rate_f[region])) / total_spec
    sigma = float(np.std(rate_f[region]) * np.sqrt(n) / total_spec)
    return value, sigma, n


def grid_spots(frame, cfg):
    """
    Pinhole-grid spots in a background-subtracted imaging frame: background (median)
    and noise (std) from sigma clipping, spots found with DAOStarFinder (fwhm_px,
    detect_nsigma x std above the background).

    OUTPUTS:
    - ndarray: (n, 2) spot positions (x, y) [px]
    - float: background level
    - float: background noise per pixel
    """
    _, med, std = sigma_clipped_stats(frame, sigma=3.0)
    found = DAOStarFinder(
        fwhm=float(cfg["fwhm_px"]), threshold=float(cfg["detect_nsigma"]) * std
    )(frame - med)
    if found is None:
        return np.empty((0, 2)), float(med), float(std)
    # photutils >= 3 names the columns x_centroid / y_centroid (xcentroid before)
    xcol, ycol = (
        ("x_centroid", "y_centroid")
        if "x_centroid" in found.colnames
        else ("xcentroid", "ycentroid")
    )
    return (
        np.column_stack([np.asarray(found[xcol]), np.asarray(found[ycol])]),
        float(med),
        float(std),
    )


def aperture_fluxes(frame, positions, cfg, gain_e, ndit):
    """
    Aperture photometry of the spots: sum in r_ap_px minus the local background
    (median in the annulus r_in_px - r_out_px) x aperture area; noise from the
    background scatter in the annulus and the spot's photon noise
    (flux / (gain x NDIT): the frames are averaged over NDIT).

    OUTPUTS:
    - ndarray: fluxes [ADU per DIT]
    - ndarray: their noise
    """
    aper = CircularAperture(positions, r=float(cfg["r_ap_px"]))
    annulus = CircularAnnulus(
        positions, r_in=float(cfg["r_in_px"]), r_out=float(cfg["r_out_px"])
    )
    local = ApertureStats(frame, annulus)
    sums = np.asarray(aperture_photometry(frame, aper)["aperture_sum"], dtype=float)
    area = aper.area
    flux = sums - np.asarray(local.median, dtype=float) * area
    var = area * np.asarray(local.std, dtype=float) ** 2 + np.clip(flux, 0, None) / (
        float(gain_e) * float(ndit)
    )
    return flux, np.sqrt(var)


def max_photometric_deviation(flux, sigma):
    """
    Largest deviation from the brightest spot, (max - flux) / max, and its noise (the
    two spots' noise, propagated).

    OUTPUTS:
    - float: deviation
    - float: sigma
    - int: index of the brightest spot
    - int: index of the most deviating spot
    """
    i_max = int(np.argmax(flux))
    dev = (flux[i_max] - flux) / flux[i_max]
    i_dev = int(np.argmax(dev))
    rel = np.hypot(sigma[i_dev] / flux[i_dev], sigma[i_max] / flux[i_max])
    return float(dev[i_dev]), float(rel * flux[i_dev] / flux[i_max]), i_max, i_dev


# ---------------------------------------------------------------- stages


def exposure_scale(header):
    """
    DIT x BB_APER of a frame: the background-subtracted signal (BB flux) scales with
    both (the WCU BB aperture mask of the Table 1-4 step, e.g. MASK06; 1 if absent).
    """
    return float(header["DIT"]) * float(header.get("BB_APER", 1.0))


def _run_name(state, kind):
    """Default run name: kind, band, Table 1-4 step (if given) and filter."""
    parts = [kind] + ([state["band"]] if kind == "ratio" else [])
    if state.get("step") is not None:
        parts.append(f"step{int(state['step']):02d}")
    return "_".join(parts + [state["filter"]])


def _limits(cfg, req_id):
    return dict(cfg["limits"].get(req_id) or {})


def populate_run(state, observing):
    """
    Set up one run from a data state: 'ratio' (filter vs. *_spec long-slit frame) or
    'fov' (imaging pinhole-grid frame), with its primary header and the IMG-LSS-12
    analysis parameters and limits.

    OUTPUTS:
    - RatioRunResult or FovRunResult
    """
    cfg = observing["lss_rad_12"]
    header = fits.getheader(state["file_name_abs"], 0)
    analysis_common.log_injected_truth(header)
    if state["kind"] == "ratio":
        run_name = state.get("run_name") or _run_name(state, "ratio")
        logging.info("Run %s: %s / %s", run_name, state["filter"], state["spec_filter"])
        return RatioRunResult(
            run_name=run_name,
            band=state["band"],
            filter=state["filter"],
            spec_filter=state["spec_filter"],
            det_key=state["det_key"],
            file_name=state["file_name_abs"],
            spec_file_name=state["spec_file_name_abs"],
            header=header,
            results_dir=state["results_write_dir"],
            limits={
                **_limits(cfg, "FILTER-RATIO"),
                **_limits(cfg, "METIS-3849"),
            },
            analysis_cfg=cfg,
        )
    run_name = state.get("run_name") or _run_name(state, "fov")
    logging.info("Run %s: imaging frame %s", run_name, state["filter"])
    return FovRunResult(
        run_name=run_name,
        filter=state["filter"],
        det_key=state["det_key"],
        file_name=state["file_name_abs"],
        header=header,
        results_dir=state["results_write_dir"],
        limits=_limits(cfg, "METIS-2595"),
        analysis_cfg=cfg,
    )


@pipeline_stage(
    name="lss_rad_12_measure_filter_ratio",
    depends_on=("generate_lss_rad_12_sim",),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="Filter / *_spec ratio vs. lab curves (long slit)",
)
def measure_filter_ratio(result, observing):  # pylint: disable=too-many-locals
    """
    Measure the filter / *_spec ratio of the long-slit frames (rates: BCKGD_SUBTED /
    (DIT x BB_APER), exposure_scale) and the lab ratio on the wavelength map
    (WAVELENGTH_MAP of the *_spec file), inside the slit (slit_mask of the *_spec
    frame); the in-band rows' mean deviation of measured / lab from 1 (row_deviation)
    and the out-of-band regions (lab T_filter <= out_of_band_transmission inside the
    *_spec band, and its red side).

    OUTPUTS:
    - RatioRunResult, with maps, rows and the per-row deviations
    """
    cfg = result.analysis_cfg
    frame_f, _ = load_fits_data(result.file_name, hdu_index="BCKGD_SUBTED")
    frame_s, _ = load_fits_data(result.spec_file_name, hdu_index="BCKGD_SUBTED")
    rate_f = frame_f.astype(float) / exposure_scale(result.header)
    rate_s = frame_s.astype(float) / exposure_scale(
        fits.getheader(result.spec_file_name, 0)
    )
    del frame_f, frame_s
    lam_map = fits.getdata(result.spec_file_name, "WAVELENGTH_MAP").astype(float)

    mcfg = cfg["slit_mask"]
    slit = slit_mask(rate_s, mcfg["percent"], mcfg["smooth_px"], mcfg["min_row_frac"])
    curve_f = read_filter_curve(observing, result.det_key, result.filter)
    curve_s = read_filter_curve(observing, result.det_key, result.spec_filter)
    t_f = curve_on_map(curve_f, lam_map)
    t_s = curve_on_map(curve_s, lam_map)

    with np.errstate(all="ignore"):
        ratio = rate_f / rate_s
        ref = t_f / t_s
    in_band = slit & (t_f > float(cfg["in_band_transmission"])) & np.isfinite(ref)
    oob = (
        slit
        & (t_f <= float(cfg["out_of_band_transmission"]))
        & (t_s > float(cfg["in_band_transmission"]))
    )
    with np.errstate(all="ignore"):
        dev = np.where(in_band, ratio / ref - 1.0, np.nan)
    dev_row, sem_row = row_deviation(dev, in_band)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows outside the slit
        lam_row = np.nanmedian(np.where(slit, lam_map, np.nan), axis=1)

    result.maps = {"dev": dev, "slit": slit, "in_band": in_band, "oob": oob}
    result.rows = {"lam": lam_row, "dev": dev_row, "sem": sem_row}
    result.measured["n_in_band_px"] = int(np.count_nonzero(in_band))
    result.measured["n_oob_px"] = int(np.count_nonzero(oob))

    # out of band (METIS-3849), and the red side for the filters that have a limit there
    value, sig, n_oob = leakage(rate_f, rate_s, oob)
    result.measured["leakage"], result.sigma["leakage"] = value, sig
    with np.errstate(all="ignore"):
        result.measured["leakage_lab"] = (
            float(np.sum((t_f * rate_s)[oob]) / np.sum(rate_s[oob]))
            if n_oob
            else np.nan
        )
    if result.filter in cfg["red_side_filters"]:
        red, red_edge = red_side_mask(lam_map, curve_f)
        value, sig, n_red = leakage(rate_f, rate_s, oob & red)
        result.measured["leakage_red"], result.sigma["leakage_red"] = value, sig
        result.measured["red_edge_um"] = red_edge
        result.measured["n_red_px"] = n_red

    # central column, for the plot
    col = lam_map.shape[1] // 2
    result.rows.update(
        lam_col=lam_map[:, col],
        ratio_col=np.where(slit[:, col], ratio[:, col], np.nan),
        ref_col=ref[:, col],
    )
    logging.info(
        "%s: slit %s px, in band %s px (%s rows), out of band %s px",
        result.run_name,
        int(np.count_nonzero(slit)),
        result.measured["n_in_band_px"],
        int(np.count_nonzero(np.isfinite(dev_row))),
        n_oob,
    )
    return result


@pipeline_stage(
    name="lss_rad_12_filter_ratio_check",
    depends_on=("lss_rad_12_measure_filter_ratio",),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="In-band filter ratio vs. lab (10%)",
)
def filter_ratio_check(result):
    """
    In band: the largest |mean deviation| of measured / lab ratio from 1 over the
    rows (one wavelength each) must not exceed in_band_deviation (the notebook's 10%,
    a placeholder), with n_sigma of that row's standard error (verdict_with_noise).

    OUTPUTS:
    - RatioRunResult, with measured/sigma['in_band_deviation'] and
      verdicts['FILTER-RATIO']
    """
    dev, sem = result.rows["dev"], result.rows["sem"]
    if not np.any(np.isfinite(dev)):
        result.verdicts["FILTER-RATIO"] = "INCONCLUSIVE"
        logging.warning("! ------- %s: no in-band rows", result.run_name)
        return result
    i_row = int(np.nanargmax(np.abs(dev)))
    value, sigma = float(abs(dev[i_row])), float(sem[i_row])
    limit = float(result.limits["in_band_deviation"])
    verdict = analysis_common.verdict_with_noise(
        value, sigma, limit, float(result.analysis_cfg["n_sigma"])
    )
    result.measured["in_band_deviation"], result.sigma["in_band_deviation"] = (
        value,
        sigma,
    )
    result.measured["in_band_deviation_median"] = float(np.nanmedian(np.abs(dev)))
    result.verdicts["FILTER-RATIO"] = verdict
    logging.info(
        "%s in band: max |measured / lab ratio - 1| per row %.4f +/- %.4f (row %s, "
        "%.4g um; median %.4f) vs. %.2f -> %s",
        result.run_name,
        value,
        sigma,
        i_row,
        result.rows["lam"][i_row],
        result.measured["in_band_deviation_median"],
        limit,
        verdict,
    )
    return result


@pipeline_stage(
    name="lss_rad_12_metis_3849_check",
    depends_on=("lss_rad_12_measure_filter_ratio",),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="METIS-3849: out-of-band leakage",
)
def metis_3849_check(result):
    """
    METIS-3849: the out-of-band leakage (sum of the filter frame / sum of the *_spec
    frame where the lab T_filter <= out_of_band_transmission) must not exceed
    leakage (1e-4), or leakage_narrow (1e-3) for the narrowest L-band filters; for
    IB_4.05 and CO_ref also the red side <= leakage_red (1e-5); noise-aware.

    OUTPUTS:
    - RatioRunResult, with verdicts['METIS-3849'] (and its parts)
    """
    cfg = result.analysis_cfg
    n_sigma = float(cfg["n_sigma"])
    narrow = result.filter in cfg["narrow_filters"]
    limit = float(
        result.limits["leakage_narrow"] if narrow else result.limits["leakage"]
    )
    parts = {}
    value, sigma = result.measured["leakage"], result.sigma["leakage"]
    if np.isfinite(value):
        parts["out_of_band"] = analysis_common.verdict_with_noise(
            value, sigma, limit, n_sigma
        )
        logging.info(
            "%s METIS-3849 out of band (%s px): leakage %.3g +/- %.2g (lab %.3g) vs. "
            "%.0e -> %s",
            result.run_name,
            result.measured["n_oob_px"],
            value,
            sigma,
            result.measured["leakage_lab"],
            limit,
            parts["out_of_band"],
        )
    else:
        logging.info(
            "%s METIS-3849: no out-of-band pixels in the slit", result.run_name
        )
    if "leakage_red" in result.measured:
        value, sigma = result.measured["leakage_red"], result.sigma["leakage_red"]
        red_limit = float(result.limits["leakage_red"])
        if np.isfinite(value):
            parts["red_side"] = analysis_common.verdict_with_noise(
                value, sigma, red_limit, n_sigma
            )
            logging.info(
                "%s METIS-3849 red side (> %.4g um, %s px): leakage %.3g +/- %.2g vs. "
                "%.0e -> %s",
                result.run_name,
                result.measured["red_edge_um"],
                result.measured["n_red_px"],
                value,
                sigma,
                red_limit,
                parts["red_side"],
            )
    for part, verdict in parts.items():
        result.verdicts[f"METIS-3849 {part}"] = verdict
    result.verdicts["METIS-3849"] = (
        analysis_common.combine_verdicts(parts.values()) if parts else "NOT EVALUATED"
    )
    return result


@pipeline_stage(
    name="lss_rad_12_metis_2595_check",
    depends_on=("generate_lss_rad_12_sim",),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="METIS-2595: photometry across the FoV (1%)",
)
def metis_2595_check(result):  # pylint: disable=too-many-locals
    """
    METIS-2595 on an imaging pinhole-grid frame (BCKGD_SUBTED): spots found
    (grid_spots), aperture photometry (aperture_fluxes); spots within fov_radius_frac
    of the FoV radius (from the frame centre) and at S/N >= min_snr are used; the
    largest deviation from the brightest of them, (max - flux) / max, must not exceed
    photometric_deviation (1%), noise-aware.

    OUTPUTS:
    - FovRunResult, with spots, measured/sigma['photometric_deviation'] and
      verdicts['METIS-2595']
    """
    cfg = result.analysis_cfg
    fcfg = cfg["fov"]
    frame, _ = load_fits_data(result.file_name, hdu_index="BCKGD_SUBTED")
    frame = frame.astype(float)
    positions, bkg, std = grid_spots(frame, fcfg)
    if len(positions) < 2:
        result.verdicts["METIS-2595"] = "INCONCLUSIVE"
        logging.warning("! ------- %s: %s spots found", result.run_name, len(positions))
        return result
    flux, sigma = aperture_fluxes(
        frame,
        positions,
        fcfg,
        cfg["gain_e_per_adu"][result.det_key],
        int(result.header.get("NDIT", 1)),
    )
    ny, nx = frame.shape
    radius = np.hypot(positions[:, 0] - (nx - 1) / 2, positions[:, 1] - (ny - 1) / 2)
    r_frac = radius / (min(nx, ny) / 2)  # 1 at the nearest edge
    snr = flux / sigma
    used = (r_frac <= float(fcfg["radius_frac"])) & (snr >= float(fcfg["min_snr"]))
    result.spots = {
        "x": positions[:, 0],
        "y": positions[:, 1],
        "r_frac": r_frac,
        "flux": flux,
        "sigma": sigma,
        "snr": snr,
        "used": used,
    }
    result.measured["n_spots"], result.measured["n_used"] = len(flux), int(used.sum())
    if used.sum() < 2:
        result.verdicts["METIS-2595"] = "INCONCLUSIVE"
        logging.warning(
            "! ------- %s: %s spots within %.0f%% of the FoV at S/N >= %s",
            result.run_name,
            int(used.sum()),
            100 * float(fcfg["radius_frac"]),
            fcfg["min_snr"],
        )
        return result
    dev, dev_sig, _, _ = max_photometric_deviation(flux[used], sigma[used])
    limit = float(result.limits["photometric_deviation"])
    verdict = analysis_common.verdict_with_noise(
        dev, dev_sig, limit, float(cfg["n_sigma"])
    )
    result.measured["photometric_deviation"] = dev
    result.sigma["photometric_deviation"] = dev_sig
    result.measured["median_snr"] = float(np.median(snr[used]))
    result.verdicts["METIS-2595"] = verdict
    logging.info(
        "%s METIS-2595: %s spots (%s used: within %.0f%% radius, S/N >= %s; median "
        "S/N %.0f; background %.3g +/- %.3g ADU): max (max - flux) / max %.4f +/- "
        "%.4f vs. %.2f -> %s",
        result.run_name,
        len(flux),
        int(used.sum()),
        100 * float(fcfg["radius_frac"]),
        fcfg["min_snr"],
        result.measured["median_snr"],
        bkg,
        std,
        dev,
        dev_sig,
        limit,
        verdict,
    )
    return result


def _plot_region_map(ax, result):
    """
    Pixel classes of a ratio run on ax: outside the slit, the in-band pixels
    (FILTER-RATIO), the out-of-band pixels (METIS-3849), and the slit pixels in
    neither (in_band_transmission >= T_filter > out_of_band_transmission, i.e. the
    filter's edges, or T_filter that low but T_spec <= in_band_transmission, i.e. the
    edges of the *_spec band).
    """
    cfg = result.analysis_cfg
    maps = result.maps
    classes = np.zeros(maps["slit"].shape, dtype=int)
    classes[maps["slit"]] = 1
    classes[maps["in_band"]] = 2
    classes[maps["oob"]] = 3
    colors = ["white", "lightgrey", "tab:blue", "tab:orange"]
    labels = [
        "outside slit (slit mask of *_spec frame)",
        "in slit, in neither region (filter or *_spec band edges)",
        f"in band: lab T({result.filter}) > {cfg['in_band_transmission']:g}"
        " -> FILTER-RATIO",
        f"out of band: lab T({result.filter}) <= "
        f"{cfg['out_of_band_transmission']:g},\n"
        f"  T({result.spec_filter}) > {cfg['in_band_transmission']:g} -> METIS-3849",
    ]
    ax.imshow(
        classes,
        origin="lower",
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=3.5,
        interpolation="nearest",
    )
    handles = [
        Patch(facecolor=c, edgecolor="k", lw=0.5, label=f"{lab} ({n:,} px)")
        for c, lab, n in zip(colors, labels, np.bincount(classes.ravel(), minlength=4))
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=7,
        frameon=False,
    )
    ax.set_title("pixels used for each check", fontsize=9)
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px] (dispersion direction)")


def _plot_flux_cdfs(ax, spots, fcfg):
    """
    Empirical CDFs on ax of the spots' fluxes (S/N >= min_snr) within radius_frac of
    the frame centre (in units of the centre-to-nearest-edge distance; the spots
    METIS-2595 uses) and beyond it, with dashed lines at +/- 1% of the inner spots'
    median flux.
    """
    frac = float(fcfg["radius_frac"])
    bright = spots["snr"] >= float(fcfg["min_snr"])
    groups = (
        (bright & (spots["r_frac"] <= frac), f"r <= {100 * frac:.0f}% (used)"),
        (bright & (spots["r_frac"] > frac), f"r > {100 * frac:.0f}%"),
    )
    for sel, label in groups:
        flux = np.sort(spots["flux"][sel])
        if flux.size:
            ax.step(
                flux,
                np.arange(1, flux.size + 1) / flux.size,
                where="post",
                label=f"{label}, N = {flux.size}",
            )
    inner = spots["flux"][groups[0][0]]
    if inner.size:
        med = float(np.median(inner))
        ax.axvline(med, color="k", lw=0.7, label=f"median (r <= {100 * frac:.0f}%)")
        for sign in (-1, 1):
            ax.axvline(
                med * (1 + 0.01 * sign),
                color="k",
                ls="--",
                lw=0.8,
                label="median +/- 1%" if sign < 0 else None,
            )
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("flux [ADU per DIT]")
    ax.set_ylabel("cumulative fraction of spots")
    ax.set_title(
        f"flux CDFs (S/N >= {fcfg['min_snr']}); r: distance from frame centre / "
        "distance to nearest edge",
        fontsize=8,
    )
    ax.legend(fontsize=7, loc="upper left")


@pipeline_stage(
    name="lss_rad_12_fyi_plots",
    depends_on=("lss_rad_12_filter_ratio_check", "lss_rad_12_metis_2595_check"),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    fyi=True,  # not needed for the pass/fail
    label="FYI plots",
)
def plot_run(result):
    """
    FYI plot in result.results_dir: for a ratio run, the |measured / lab - 1| map in
    the slit (in band), which pixels each check uses (_plot_region_map), and the
    measured and lab ratios along the central column vs. wavelength; for a FoV run,
    the spots' flux across the field and the CDFs of the spots' fluxes inside and
    outside radius_frac (_plot_flux_cdfs).

    OUTPUTS:
    - str: written plot file
    """
    os.makedirs(result.results_dir, exist_ok=True)
    if isinstance(result, RatioRunResult):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        image = axes[0].imshow(
            np.abs(result.maps["dev"]), origin="lower", vmin=0, vmax=0.05
        )
        fig.colorbar(image, ax=axes[0], label="|measured / lab ratio - 1|")
        axes[0].set_title(
            f"{result.filter} / {result.spec_filter}: deviation from lab, in band",
            fontsize=9,
        )
        axes[0].set_xlabel("x [px]")
        axes[0].set_ylabel("y [px] (dispersion direction)")
        _plot_region_map(axes[1], result)
        rows = result.rows
        axes[2].plot(rows["lam_col"], rows["ratio_col"], lw=0.7, label="measured")
        axes[2].plot(rows["lam_col"], rows["ref_col"], ls=":", label="lab")
        axes[2].set_ylim(-0.05, 1.15)
        axes[2].set_xlabel("wavelength [um]")
        axes[2].set_ylabel(f"{result.filter} / {result.spec_filter}")
        axes[2].legend(fontsize=8)
        title = ", ".join(
            f"{k}: {v}" for k, v in result.verdicts.items() if " " not in k
        )
        file_name = os.path.join(result.results_dir, f"{result.run_name}_ratio.png")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        spots = result.spots
        if spots:
            used = spots["used"]
            sca = axes[0].scatter(
                spots["x"][used], spots["y"][used], c=spots["flux"][used], s=25
            )
            fig.colorbar(sca, ax=axes[0], label="flux [ADU per DIT]")
            axes[0].scatter(
                spots["x"][~used], spots["y"][~used], marker="x", c="grey", s=15
            )
            _plot_flux_cdfs(axes[1], spots, result.analysis_cfg["fov"])
        axes[0].set_aspect("equal")
        axes[0].set_xlabel("x [px]")
        axes[0].set_ylabel("y [px]")
        title = f"METIS-2595: {result.verdicts.get('METIS-2595', 'NOT EVALUATED')}"
        file_name = os.path.join(result.results_dir, f"{result.run_name}_fov.png")
    fig.suptitle(f"{result.run_name}: {title}", fontsize=10)
    fig.tight_layout()
    fig.savefig(file_name, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", file_name)
    return file_name


@pipeline_stage(
    name="lss_rad_12_characterization",
    depends_on=(
        "lss_rad_12_filter_ratio_check",
        "lss_rad_12_metis_3849_check",
        "lss_rad_12_metis_2595_check",
    ),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="Characterization product (filter ratio per row, leakage, FoV spots)",
)
def characterization_product(result):  # pylint: disable=too-many-locals
    """
    The run's characterization data product (modules/characterization.py):
    - ratio run: in-band deviation and out-of-band leakage (summary), the measured /
      lab ratio's deviation per detector row (ROWS) and its 2D map (RATIO_DEV);
    - FoV run: the photometric deviation (summary) and the photometry of the
      pinhole-grid spots (SPOTS).

    OUTPUTS:
    - str: the written FITS file
    """
    cfg = result.analysis_cfg
    narrow = isinstance(result, RatioRunResult) and result.filter in cfg.get(
        "narrow_filters", ()
    )
    specs = {
        "in_band_deviation": {
            "description": "max over the in-band rows of |measured / lab filter "
            "ratio - 1| (row mean over the slit pixels)",
            "req_id": "FILTER-RATIO",
            "limit": ("<=", "in_band_deviation"),
        },
        "in_band_deviation_median": {
            "description": "median over the in-band rows of |measured / lab - 1|",
        },
        "leakage": {
            "description": "out-of-band leakage: sum of the filter frame / sum of the "
            "*_spec frame where the lab T_filter <= out_of_band_transmission",
            "req_id": "METIS-3849",
            "verdict": "METIS-3849 out_of_band",
            "limit": ("<=", "leakage_narrow" if narrow else "leakage"),
        },
        "leakage_lab": {
            "description": "the leakage expected from the lab curve over the same "
            "pixels",
        },
        "leakage_red": {
            "description": "leakage on the red side of the filter",
            "req_id": "METIS-3849",
            "verdict": "METIS-3849 red_side",
            "limit": ("<=", "leakage_red"),
        },
        "red_edge_um": {"description": "start of the red side", "unit": "um"},
        "n_in_band_px": {"description": "in-band slit pixels"},
        "n_oob_px": {"description": "out-of-band slit pixels"},
        "n_red_px": {"description": "red-side out-of-band pixels"},
        "photometric_deviation": {
            "description": "max (max - flux) / max over the pinhole-grid spots used "
            "(within the FoV radius fraction, S/N >= min_snr)",
            "req_id": "METIS-2595",
            "limit": ("<=", "photometric_deviation"),
        },
        "median_snr": {"description": "median S/N of the spots used"},
        "n_spots": {"description": "spots found"},
        "n_used": {"description": "spots used"},
    }
    quantities = characterization.quantities_from(
        result.measured,
        result.sigma,
        specs,
        verdicts=result.verdicts,
        limits=result.limits,
    )
    extra = []
    if isinstance(result, RatioRunResult):
        input_files = (result.file_name, result.spec_file_name)
        cards = (
            ("BANDSET", result.band, "Band"),
            ("FILTER", result.filter, "Filter"),
            ("SPECFILT", result.spec_filter, "The band's *_spec filter (reference)"),
            ("NARROW", bool(narrow), "Narrow-filter leakage limit applies"),
        )
        if result.rows:
            rows = result.rows
            extra.append(
                characterization.table_hdu(
                    "ROWS",
                    [
                        ("row", np.arange(rows["lam"].size), "pix", "detector row"),
                        (
                            "lambda",
                            rows["lam"],
                            "um",
                            "median wavelength of the row's slit pixels",
                        ),
                        (
                            "deviation",
                            rows["dev"],
                            "",
                            "mean measured / lab ratio - 1 over the row's in-band "
                            "pixels"
                            " (NaN: no in-band pixel)",
                        ),
                        (
                            "deviation_err",
                            rows["sem"],
                            "",
                            "standard error of deviation",
                        ),
                    ],
                    comments=(
                        f"Filter {result.filter} / {result.spec_filter} rate ratio "
                        "measured vs. the lab transmission curves, per detector row "
                        "(one wavelength per row).",
                    ),
                )
            )
        if "dev" in result.maps:
            extra.append(
                characterization.image_hdu(
                    "RATIO_DEV",
                    characterization.block_mean(result.maps["dev"], RATIO_DEV_BIN),
                    "",
                    comments=(
                        "Measured / lab filter ratio - 1, in band, averaged over "
                        f"{RATIO_DEV_BIN} x {RATIO_DEV_BIN} detector pixel blocks "
                        "(NaN: no in-band pixel in the block).",
                    ),
                )
            )
        verdict_keys = ("FILTER-RATIO", "METIS-3849")
    else:
        input_files = (result.file_name,)
        cards = (("FILTER", result.filter, "Filter (imaging frame)"),)
        if result.spots:
            sp = result.spots
            extra.append(
                characterization.table_hdu(
                    "SPOTS",
                    [
                        ("x", sp["x"], "pix", "spot centre x (0-based)"),
                        ("y", sp["y"], "pix", "spot centre y (0-based)"),
                        (
                            "r_frac",
                            sp["r_frac"],
                            "",
                            "distance from the frame centre / half the frame size",
                        ),
                        ("flux", sp["flux"], "adu", "aperture flux"),
                        ("flux_err", sp["sigma"], "adu", "noise of flux"),
                        ("snr", sp["snr"], "", "flux / flux_err"),
                        ("used", sp["used"], "", "used for METIS-2595"),
                        (
                            "rel_to_max",
                            (
                                sp["flux"] / np.max(sp["flux"][sp["used"]])
                                if np.any(sp["used"])
                                else np.full(sp["flux"].size, np.nan)
                            ),
                            "",
                            "flux / the brightest used spot's",
                        ),
                    ],
                    comments=(
                        "Aperture photometry of the pinhole-grid spots across "
                        "the imaging FoV (METIS-2595).",
                    ),
                )
            )
        verdict_keys = ("METIS-2595",)
    return characterization.write_characterization(
        result.results_dir,
        "LSS-RAD-12",
        result.run_name,
        quantities,
        sim_header=result.header,
        input_files=input_files,
        extra_hdus=extra,
        cards=cards,
        comments=(
            "LSS-RAD-12 imaging filter transmission: imager filter curves measured on "
            "long-slit frames (ratio runs) and photometric uniformity across the "
            "imaging FoV (fov runs).",
        ),
        verdicts={
            key: result.verdicts.get(key, "NOT EVALUATED") for key in verdict_keys
        },
    )


@pipeline_stage(
    name="lss_rad_12_log_test_outcome",
    depends_on=(
        "lss_rad_12_filter_ratio_check",
        "lss_rad_12_metis_3849_check",
        "lss_rad_12_metis_2595_check",
    ),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="LSS-RAD-12 pass/fail",
)
def log_test_outcome(result):
    """
    Log the outcome of the run (FILTER-RATIO and METIS-3849 for a ratio run, METIS-2595
    for a FoV run); the frames are reference frames (no EXPECTED), so the run is not
    compared with an injected truth.

    OUTPUTS:
    - RatioRunResult or FovRunResult, with verdict_overall set
    """
    logging.info("--------------------------------------------------")
    logging.info("Run %s", result.run_name)
    for quantity, value in result.measured.items():
        logging.info(
            "  %s = %s (sigma %s)", quantity, value, result.sigma.get(quantity, "-")
        )
    # NOT EVALUATED parts (e.g. no out-of-band pixels) don't decide the run
    main = [
        v for k, v in result.verdicts.items() if " " not in k and v != "NOT EVALUATED"
    ]
    result.verdict_overall = (
        analysis_common.combine_verdicts(main) if main else "NOT EVALUATED"
    )
    for key, verdict in result.verdicts.items():
        logging.info("  %s: %s", key, verdict)
    result.consistent = analysis_common.compare_with_expected(
        result.run_name, result.verdict_overall, result.header
    )
    logging.info("LSS RAD 12 %s: %s", result.run_name, result.verdict_overall)
    return result


def log_summary(results):
    """
    Log a table of all runs: per ratio run FILTER-RATIO and METIS-3849, per FoV run
    METIS-2595; METIS-2757 and N-band METIS-2595 are NOT EVALUATED.

    OUTPUTS:
    - dict: requirement -> combined verdict over the runs
    """
    logging.info("==================================================")
    logging.info("LSS-RAD-12 SUMMARY")
    logging.info(
        "%-26s %-14s %-14s %-14s", "run", "FILTER-RATIO", "METIS-3849", "METIS-2595"
    )
    for res in results:
        logging.info(
            "%-26s %-14s %-14s %-14s",
            res.run_name,
            res.verdicts.get("FILTER-RATIO", "-"),
            res.verdicts.get("METIS-3849", "-"),
            res.verdicts.get("METIS-2595", "-"),
        )
    combined = {}
    for req in ("FILTER-RATIO", "METIS-3849", "METIS-2595"):
        verdicts = [
            r.verdicts[req]
            for r in results
            if r.verdicts.get(req, "NOT EVALUATED") != "NOT EVALUATED"
        ]
        combined[req] = (
            analysis_common.combine_verdicts(verdicts) if verdicts else "NOT EVALUATED"
        )
        logging.info("%s over all runs: %s", req, combined[req])
    logging.info(
        "METIS-2595 N band: NOT EVALUATED (no N-band WCU grid; grid_lm not detected)"
    )
    logging.info("METIS-2757: NOT EVALUATED here (RSRF: IMG-RAD-07 METIS-3291)")
    logging.info("==================================================")
    return combined

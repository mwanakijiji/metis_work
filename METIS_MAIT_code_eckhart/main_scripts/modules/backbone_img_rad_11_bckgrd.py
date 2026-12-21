"""
IMG-RAD-11 background subtraction with chopper: analysis of the chopped frames written
by IMG_RAD_11_background_systematics_w_chopper_SIM.py, for
- METIS-1098: the internal chopper offsets with an "amplitude" (distance from the
  central position) and a "throw" (distance between two consecutive positions) of up
  to >= 5 arcsec,
- METIS-5481: the thermal background can be measured and subtracted.

One run is one chop sequence (requirement, instrument, case): four frames, one per
corner of a square (chop positions 1-4 in order around the square, so consecutive
positions are one throw apart), compared in consecutive pairs (1-2, 2-3, 3-4, 4-1).

- METIS-1098 (frames with the WCU pinhole PSF): the difference of the raw readouts of
  a pair (RAW_READOUT_i - RAW_READOUT_j) has a positive PSF at chop position i and a
  negative one at j on a background around zero; their centres (pm_psf_positions) give
  the throw of the pair, in arcsec (x the detector's pixel scale). The smallest throw
  must be >= the limit (5.0 arcsec with a 0.1 arcsec tolerance), noise-aware. The
  amplitude (distance of each position from their mean) and the background left in
  the differences (median over the active region, PSFs masked, / the background
  level), compared with the dedicated-background method (BCKGD_SUBTED = raw -
  closed-aperture background), are characterization only.
- METIS-5481 (frames without PSF: WCU black-body aperture closed): the background
  level B of each frame is the median of RAW_READOUT over the active region of the
  array (active_region); the difference of each pair is split into square blocks, and
  residual_frac = max over blocks and pairs of |block median| / B must not exceed the
  limit (a PLACEHOLDER), noise-aware. The SIM injects a background tilt into some
  frames scaled with the same helpers (tilt_for_residual), so the quantity measured is
  the one injected.

Stages (called in order by IMG_RAD_11_background_systematics_w_chopper_ANALYSIS.py):
populate_run -> metis_1098_check or metis_5481_check -> plot_run -> log_test_outcome
-> characterization_product; and log_summary over all runs. Verdicts are noise-aware
(analysis_common.verdict_with_noise).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from photutils.centroids import centroid_2dg
from pipeline_registry import CLUSTER_CHOP, COLOR_CHOP, pipeline_stage
from scipy.ndimage import gaussian_filter

from . import analysis_common, characterization
from .psf_grid_prep import load_fits_data

# median of N Gaussian samples: sigma_median = sqrt(pi / 2) x sigma / sqrt(N)
MEDIAN_SIGMA_FACTOR = np.sqrt(np.pi / 2.0)


@dataclass
class ChopRunResult:  # pylint: disable=too-many-instance-attributes
    """One IMG-RAD-11 run (requirement, instrument, case): a chop sequence."""

    run_name: str
    req_id: str
    instrument: str
    case: str
    det_key: str
    file_names: list
    headers: list
    results_dir: str
    limits: dict
    analysis_cfg: dict
    pixel_scale_mas: float = np.nan
    measured: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    pairs: list = field(default_factory=list)  # per pair: dict (for plots, product)
    positions: Any = None  # METIS-1098: (n, 2) chop positions on the detector [px]
    position_sigmas: Any = None
    maps: list = field(default_factory=list)  # per pair: binned map for the plot
    verdict_overall: str = "NOT EVALUATED"
    consistent: Any = None

    @property
    def header(self):
        """Primary header of the first frame (requirement cards, EXPECTED)."""
        return self.headers[0]


# ---------------------------------------------------------------- pure helpers
# (shared with the SIM: background_level, block_medians, tilt_for_residual)


def active_region(frame, frac=0.5, erosion_px=4):
    """
    Active region of the array: analysis_common.field_mask of a raw frame (pixels
    above frac x its median, eroded by erosion_px; drops the reference-pixel border).
    """
    return analysis_common.field_mask(frame, frac=frac, erosion_px=erosion_px)


def background_level(frame, mask):
    """Background level: the median of frame over mask."""
    return float(np.median(frame[mask]))


def block_medians(
    frame, mask, block_px, min_fill=0.9
):  # noqa: E501  # pylint: disable=too-many-locals
    """
    Median of frame over the mask pixels of each block_px x block_px block, and its
    noise (sqrt(pi / 2) x std / sqrt(n)); NaN for blocks with less than min_fill of
    their pixels in the mask (incomplete blocks at the frame edge are dropped).

    OUTPUTS:
    - ndarray: (ny // block_px, nx // block_px) block medians
    - ndarray: their noise
    """
    block_px = int(block_px)
    nby, nbx = frame.shape[0] // block_px, frame.shape[1] // block_px
    meds = np.full((nby, nbx), np.nan)
    sigs = np.full((nby, nbx), np.nan)
    for j in range(nby):
        y_0, y_1 = j * block_px, (j + 1) * block_px
        for i in range(nbx):
            x_0, x_1 = i * block_px, (i + 1) * block_px
            sl = np.s_[y_0:y_1, x_0:x_1]
            vals = frame[sl][mask[sl]]
            if vals.size < min_fill * block_px**2:
                continue
            meds[j, i] = np.median(vals)
            sigs[j, i] = MEDIAN_SIGMA_FACTOR * np.std(vals) / np.sqrt(vals.size)
    return meds, sigs


def block_residual(diff, mask, block_px, level):
    """
    Residual background of a difference frame: the block medians (block_medians) /
    level; the largest |block median| / level and its noise.

    OUTPUTS:
    - float: max |block median| / level
    - float: its noise
    - ndarray: map of block median / level
    """
    meds, sigs = block_medians(diff, mask, block_px)
    frac = meds / level
    if not np.any(np.isfinite(frac)):
        return np.nan, np.nan, frac
    idx = np.unravel_index(np.nanargmax(np.abs(frac)), frac.shape)
    return float(np.abs(frac[idx])), float(sigs[idx] / abs(level)), frac


def tilt_for_residual(shape, mask, block_px, level, residual_frac):
    """
    Background tilt to inject (SIM): a linear ramp in x with mean 0 over mask, scaled
    so that block_residual of it is residual_frac (max |block median| = residual_frac
    x level).

    OUTPUTS:
    - ndarray: the tilt (same units as level)
    - float: its amplitude (the value at the frame's right edge minus the mean, i.e.
      the scale of the ramp normalized to +/- 1 across the frame)
    """
    xx = np.broadcast_to(np.arange(shape[1], dtype=float), shape)
    ramp = (xx - xx[mask].mean()) / (shape[1] / 2.0)
    if residual_frac == 0:
        return np.zeros(shape), 0.0
    meds, _ = block_medians(ramp, mask, block_px)
    amplitude = residual_frac * level / float(np.nanmax(np.abs(meds)))
    return amplitude * ramp, amplitude


def chop_pairs(n):
    """Consecutive pairs of n chop positions: (0, 1), (1, 2), ..., (n-1, 0)."""
    return [(i, (i + 1) % n) for i in range(n)]


def _centroid(frame, seed_xy, half_px, r_noise_px):  # pylint: disable=too-many-locals
    """
    Centroid (x, y) of a positive PSF near seed_xy (photutils centroid_2dg on a cutout
    of half-size half_px, its median subtracted), and its noise sigma (x, y): the
    first-moment error, sigma_pix x sqrt(sum (x - xc)^2) / flux, over the pixels
    within r_noise_px, with sigma_pix from the cutout outside that radius.
    """
    x0, y0 = int(round(seed_xy[0])), int(round(seed_xy[1]))
    ylo, xlo = max(y0 - half_px, 0), max(x0 - half_px, 0)
    yhi, xhi = y0 + half_px + 1, x0 + half_px + 1
    cut = frame[ylo:yhi, xlo:xhi].astype(float)
    cut = cut - np.median(cut)
    xc, yc = centroid_2dg(cut)
    yy, xx = np.indices(cut.shape)
    rr2 = (xx - xc) ** 2 + (yy - yc) ** 2
    inner = rr2 <= r_noise_px**2
    sigma_pix = 1.4826 * np.median(np.abs(cut[~inner] - np.median(cut[~inner])))
    flux = float(np.sum(cut[inner]))
    sx = sigma_pix * np.sqrt(np.sum((xx[inner] - xc) ** 2)) / abs(flux)
    sy = sigma_pix * np.sqrt(np.sum((yy[inner] - yc) ** 2)) / abs(flux)
    return np.array([xc + xlo, yc + ylo]), np.array([sx, sy])


def pm_psf_positions(  # pylint: disable=too-many-locals
    diff, mask, smooth_px=2.0, half_px=15, r_noise_px=8
):
    """
    The positive and negative PSF of a chop-pair difference frame: seeded at the max /
    min of a Gaussian-smoothed copy (within mask), centred by _centroid (on diff and
    -diff).

    OUTPUTS:
    - ndarray: (x, y) of the positive PSF [px]; ndarray: its sigma (x, y)
    - ndarray: (x, y) of the negative PSF [px]; ndarray: its sigma (x, y)
    """
    smoothed = gaussian_filter(np.where(mask, diff, 0.0), smooth_px)
    i_pos = np.unravel_index(np.argmax(smoothed), smoothed.shape)
    i_neg = np.unravel_index(np.argmin(smoothed), smoothed.shape)
    ypos, xpos = int(i_pos[0]), int(i_pos[1])
    yneg, xneg = int(i_neg[0]), int(i_neg[1])
    pos, pos_sig = _centroid(diff, (xpos, ypos), half_px, r_noise_px)
    neg, neg_sig = _centroid(-diff, (xneg, yneg), half_px, r_noise_px)
    return pos, pos_sig, neg, neg_sig


def separation(p_a, s_a, p_b, s_b):
    """Distance between two positions and its noise (projected on their direction)."""
    delta = np.asarray(p_a, float) - np.asarray(p_b, float)
    dist = float(np.hypot(*delta))
    unit = delta / dist if dist > 0 else np.array([1.0, 0.0])
    var = np.sum(unit**2 * (np.asarray(s_a) ** 2 + np.asarray(s_b) ** 2))
    return dist, float(np.sqrt(var))


def throws_and_amplitudes(positions, sigmas):
    """
    Throws (distances between consecutive positions, cyclic) and amplitudes (distances
    from the mean position), with their noise, in the units of positions.

    OUTPUTS:
    - ndarray, ndarray: throws, their sigmas
    - ndarray, ndarray: amplitudes, their sigmas
    """
    positions = np.asarray(positions, float)
    sigmas = np.asarray(sigmas, float)
    throws, throw_sig = [], []
    for i, j in chop_pairs(len(positions)):
        dist, sig = separation(positions[i], sigmas[i], positions[j], sigmas[j])
        throws.append(dist)
        throw_sig.append(sig)
    centre = positions.mean(axis=0)
    centre_sig = np.sqrt(np.sum(sigmas**2, axis=0)) / len(positions)
    amps, amp_sig = [], []
    for pos, sig in zip(positions, sigmas):
        dist, s_dist = separation(pos, sig, centre, centre_sig)
        amps.append(dist)
        amp_sig.append(s_dist)
    return np.array(throws), np.array(throw_sig), np.array(amps), np.array(amp_sig)


def _psf_free(mask, points_xy, radius_px):
    """mask without the pixels within radius_px of each point (x, y)."""
    yy, xx = np.indices(mask.shape)
    out = mask.copy()
    for x, y in points_xy:
        out &= (xx - x) ** 2 + (yy - y) ** 2 > radius_px**2
    return out


def _bin(image, factor):
    return characterization.block_mean(np.asarray(image, float), factor)


# ---------------------------------------------------------------- stages


def analysis_config(observing):
    """The IMG-RAD-11 parameters (observing['img_rad_11'])."""
    return observing["img_rad_11"]


def populate_run(state, observing):
    """
    Set up one run from a data state: its chop sequence (file_names, one per chop
    position, sorted by the CHOPPOS card), their primary headers, the detector's pixel
    scale (pixel_scales in the common observing config) and the limits and analysis
    parameters from the IMG-RAD-11 observing config (warning if a header's limit
    differs).

    OUTPUTS:
    - ChopRunResult
    """
    cfg = analysis_config(observing)
    req_id = state["req_id"]
    files = list(state["file_names"])
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"Missing chop frames: {missing}")
    headers = [fits.getheader(f, 0) for f in files]
    order = np.argsort([int(h["CHOPPOS"]) for h in headers])
    files = [files[i] for i in order]
    headers = [headers[i] for i in order]
    limits = dict(cfg["limits"].get(req_id) or {})
    run_name = (
        state.get("run_name") or f"{req_id}_{state['instrument']}_{state['case']}"
    )
    logging.info(
        "Run %s: %d chop positions (%s, ...)",
        run_name,
        len(files),
        os.path.basename(files[0]),
    )
    analysis_common.log_injected_truth(headers[0])
    for quantity, header_limit in analysis_common.injected_limits(headers[0]).items():
        if quantity in limits and float(header_limit) != float(limits[quantity]):
            logging.warning(
                "! ------- %s: limit on %s is %s in the SIM header, %s in the config",
                run_name,
                quantity,
                header_limit,
                limits[quantity],
            )
    return ChopRunResult(
        run_name=run_name,
        req_id=req_id,
        instrument=state["instrument"],
        case=state["case"],
        det_key=state["det_key"],
        file_names=files,
        headers=headers,
        results_dir=state["results_write_dir"],
        limits=limits,
        analysis_cfg=cfg,
        pixel_scale_mas=float(observing["pixel_scales"][state["det_key"]]),
    )


def _raw(file_name):
    data, _ = load_fits_data(file_name, hdu_index="RAW_READOUT")
    return data.astype(float)


@pipeline_stage(
    name="img_rad_11_metis_1098_check",
    depends_on=("generate_background_systematics_sim",),
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="METIS-1098: chop throw from +/- PSFs of chop-pair differences",
)
def metis_1098_check(result):  # pylint: disable=too-many-locals
    """
    Decide METIS-1098 (chopper throw >= 5 arcsec; limit with a 0.1 arcsec tolerance)
    from the run's chop frames with the PSF: per consecutive pair (i, j), the
    difference RAW_READOUT_i - RAW_READOUT_j, its positive PSF (position i) and
    negative PSF (position j) (pm_psf_positions) and their separation (the throw of the
    pair) in arcsec; each position is the mean of its two estimates (as the + of one
    pair and the - of the previous one). The smallest throw must be >= the limit, with
    n_sigma of its noise. Characterization only: the amplitudes, and the residual
    background of each difference (median over the active region without the PSFs, /
    the background level of the first frame) vs. that of the dedicated-background
    method (BCKGD_SUBTED of the frame).

    OUTPUTS:
    - ChopRunResult, with measured/sigma['throw'] (min) etc., verdicts['METIS-1098']
    """
    cfg = result.analysis_cfg
    scale = result.pixel_scale_mas / 1000.0  # arcsec per px
    n = len(result.file_names)
    estimates = [[] for _ in range(n)]
    for i, j in chop_pairs(n):
        raw_i, raw_j = _raw(result.file_names[i]), _raw(result.file_names[j])
        mask = active_region(raw_i, cfg["mask_frac_of_median"], cfg["mask_erosion_px"])
        diff = raw_i - raw_j
        pos, pos_sig, neg, neg_sig = pm_psf_positions(
            diff,
            mask,
            cfg["psf_smooth_px"],
            cfg["centroid_half_px"],
            cfg["centroid_noise_radius_px"],
        )
        estimates[i].append((pos, pos_sig))
        estimates[j].append((neg, neg_sig))
        free = _psf_free(mask, (pos, neg), cfg["psf_mask_radius_px"])
        level = background_level(raw_i, free)
        resid_chop = float(np.median(diff[free])) / level
        bckgd, _ = load_fits_data(result.file_names[i], hdu_index="BCKGD_SUBTED")
        resid_dedicated = float(np.median(bckgd[free])) / level
        throw_px, throw_px_sig = separation(pos, pos_sig, neg, neg_sig)
        result.pairs.append(
            {
                "pair": f"{i + 1}-{j + 1}",
                "throw": throw_px * scale,
                "throw_sigma": throw_px_sig * scale,
                "pos": pos,
                "neg": neg,
                "level": level,
                "resid_chop": resid_chop,
                "resid_dedicated": resid_dedicated,
            }
        )
        result.maps.append(_bin(np.where(mask, diff, np.nan), cfg["plot_bin_px"]))
        logging.info(
            "  pair %d-%d: + at (%.2f, %.2f), - at (%.2f, %.2f) px; throw %.4f +/- "
            "%.4f arcsec; residual background %.3g (chop) vs. %.3g (dedicated) of "
            "the level %.5g ADU",
            i + 1,
            j + 1,
            pos[0],
            pos[1],
            neg[0],
            neg[1],
            throw_px * scale,
            throw_px_sig * scale,
            resid_chop,
            resid_dedicated,
            level,
        )
        del raw_i, raw_j, diff, bckgd
    positions = np.array([np.mean([e[0] for e in est], axis=0) for est in estimates])
    pos_sigmas = np.array(
        [
            np.sqrt(np.sum([e[1] ** 2 for e in est], axis=0)) / len(est)
            for est in estimates
        ]
    )
    result.positions, result.position_sigmas = positions, pos_sigmas
    throws, throw_sig, amps, amp_sig = throws_and_amplitudes(positions, pos_sigmas)
    k = int(np.argmin(throws))
    result.measured.update(
        {
            "throw": float(throws[k] * scale),
            "throw_mean": float(np.mean(throws) * scale),
            "amplitude": float(np.mean(amps) * scale),
            "resid_chop_max": float(max(abs(p["resid_chop"]) for p in result.pairs)),
            "resid_dedicated_max": float(
                max(abs(p["resid_dedicated"]) for p in result.pairs)
            ),
        }
    )
    result.sigma.update(
        {
            "throw": float(throw_sig[k] * scale),
            "throw_mean": float(np.sqrt(np.sum(throw_sig**2)) / len(throws) * scale),
            "amplitude": float(np.sqrt(np.sum(amp_sig**2)) / len(amps) * scale),
        }
    )
    limit = float(result.limits["throw"])
    # throw must be >= limit: verdict_with_noise tests "<=", so flip the signs
    result.verdicts["METIS-1098"] = analysis_common.verdict_with_noise(
        -result.measured["throw"], result.sigma["throw"], -limit, cfg["n_sigma"]
    )
    logging.info(
        "METIS-1098: smallest throw %.4f +/- %.4f arcsec (limit >= %.2f): %s; "
        "amplitude %.4f arcsec (characterization)",
        result.measured["throw"],
        result.sigma["throw"],
        limit,
        result.verdicts["METIS-1098"],
        result.measured["amplitude"],
    )
    true_throw = result.header.get("THROW")
    if true_throw is not None:
        logging.info(
            "  injected throw %.4f arcsec; measured - injected = %.4g arcsec",
            float(true_throw),
            result.measured["throw_mean"] - float(true_throw),
        )
    return result


@pipeline_stage(
    name="img_rad_11_metis_5481_check",
    depends_on=("generate_background_systematics_sim",),
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="METIS-5481: residual background of chopped closed-aperture frames",
)
def metis_5481_check(result):  # pylint: disable=too-many-locals
    """
    Decide METIS-5481 (the thermal background can be measured and subtracted) from the
    run's frames without PSF (BB aperture closed): the background level B of each frame
    is the median of RAW_READOUT over the active region; per consecutive pair, the
    difference is split into square blocks (block_px), and the residual is the largest
    |block median| / B of the first frame (block_residual). residual_frac, the largest
    over the pairs, must not exceed the limit, with n_sigma of its noise. Also logged:
    the median of each difference over the whole active region / B.

    OUTPUTS:
    - ChopRunResult, with measured/sigma['residual_frac'], measured['background_level']
      and verdicts['METIS-5481']
    """
    cfg = result.analysis_cfg
    n = len(result.file_names)
    levels = []
    best = (-np.inf, np.nan)
    for i, j in chop_pairs(n):
        raw_i, raw_j = _raw(result.file_names[i]), _raw(result.file_names[j])
        mask = active_region(raw_i, cfg["mask_frac_of_median"], cfg["mask_erosion_px"])
        level = background_level(raw_i, mask)
        levels.append(level)
        diff = raw_i - raw_j
        frac, frac_sig, frac_map = block_residual(diff, mask, cfg["block_px"], level)
        overall = float(np.median(diff[mask])) / level
        result.pairs.append(
            {
                "pair": f"{i + 1}-{j + 1}",
                "level": level,
                "residual_frac": frac,
                "residual_sigma": frac_sig,
                "median_frac": overall,
            }
        )
        result.maps.append(frac_map)
        logging.info(
            "  pair %d-%d: background level %.5g ADU; max |block median| / level "
            "%.3g +/- %.2g; median over the active region / level %.3g",
            i + 1,
            j + 1,
            level,
            frac,
            frac_sig,
            overall,
        )
        if frac > best[0]:
            best = (frac, frac_sig)
        del raw_i, raw_j, diff
    result.measured.update(
        {
            "residual_frac": float(best[0]),
            "background_level": float(np.mean(levels)),
            "median_frac_max": float(max(abs(p["median_frac"]) for p in result.pairs)),
        }
    )
    result.sigma["residual_frac"] = float(best[1])
    limit = float(result.limits["residual_frac"])
    result.verdicts["METIS-5481"] = analysis_common.verdict_with_noise(
        result.measured["residual_frac"],
        result.sigma["residual_frac"],
        limit,
        cfg["n_sigma"],
    )
    logging.info(
        "METIS-5481: residual background %.3g +/- %.2g of the level (limit <= %.3g%s):"
        " %s",
        result.measured["residual_frac"],
        result.sigma["residual_frac"],
        limit,
        ", PLACEHOLDER" if result.limits.get("is_placeholder") else "",
        result.verdicts["METIS-5481"],
    )
    return result


@pipeline_stage(
    name="img_rad_11_plot_run",
    depends_on=("img_rad_11_metis_1098_check", "img_rad_11_metis_5481_check"),
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="FYI plots: chop-pair differences / residual-background maps",
)
def plot_run(result):
    """
    FYI plot in result.results_dir: per chop pair, METIS-1098 the (binned) difference
    frame with the + / - PSF positions; METIS-5481 the map of block median / background
    level.

    OUTPUTS:
    - str: written plot file
    """
    os.makedirs(result.results_dir, exist_ok=True)
    n = len(result.maps)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False)
    bin_px = result.analysis_cfg["plot_bin_px"]
    for ax, pair, img in zip(axes[0], result.pairs, result.maps):
        if result.req_id == "METIS-1098":
            lim = np.nanpercentile(np.abs(img), 99.5)
            im = ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            for pt, mk in ((pair["pos"], "+"), (pair["neg"], "x")):
                ax.plot(pt[0] / bin_px, pt[1] / bin_px, mk, color="k", ms=10, mew=1.5)
            ax.set_title(f"pair {pair['pair']}: throw {pair['throw']:.3f}\"")
            fig.colorbar(im, ax=ax, shrink=0.8, label="ADU")
        else:
            lim = max(np.nanmax(np.abs(img)), 1e-12)
            im = ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(f"pair {pair['pair']}: max |res| {pair['residual_frac']:.2g}")
            fig.colorbar(im, ax=ax, shrink=0.8, label="block median / background")
        ax.set_xticks([])
        ax.set_yticks([])
    verdict = result.verdicts.get(result.req_id, "NOT EVALUATED")
    fig.suptitle(f"IMG-RAD-11 {result.run_name}: {result.req_id} {verdict}")
    fig.tight_layout()
    out = os.path.join(result.results_dir, f"{result.run_name}_chop_pairs.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    logging.info("Saved %s", out)
    return out


@pipeline_stage(
    name="img_rad_11_test_outcome",
    depends_on=("img_rad_11_metis_1098_check", "img_rad_11_metis_5481_check"),
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="IMG-RAD-11 pass/fail",
)
def log_test_outcome(result):
    """
    Log the outcome of the run's requirement (as decided by metis_1098_check or
    metis_5481_check) and compare it with the injected truth (EXPECTED).

    OUTPUTS:
    - ChopRunResult, with verdict_overall and consistent set
    """
    logging.info("--------------------------------------------------")
    logging.info(
        "Run %s: %s, instrument %s, case %s",
        result.run_name,
        result.req_id,
        result.instrument,
        result.case,
    )
    result.verdict_overall = result.verdicts.get(result.req_id, "NOT EVALUATED")
    result.consistent = analysis_common.compare_with_expected(
        result.req_id, result.verdict_overall, result.header
    )
    logging.info("IMG RAD 11 %s: %s", result.req_id, result.verdict_overall)
    logging.info("--------------------------------------------------")
    return result


SPECS = {
    "throw": {
        "description": "smallest chop throw (distance between consecutive chop "
        "positions) from the +/- PSFs of the chop-pair differences",
        "unit": "arcsec",
        "req_id": "METIS-1098",
        "limit": (">=", "throw"),
    },
    "throw_mean": {"description": "mean chop throw", "unit": "arcsec"},
    "amplitude": {
        "description": "mean chop amplitude (distance of the positions from their "
        "mean)",
        "unit": "arcsec",
    },
    "resid_chop_max": {
        "description": "largest |median of a chop-pair difference| over the active "
        "region without the PSFs, / background level",
    },
    "resid_dedicated_max": {
        "description": "the same for the dedicated-background method (raw - "
        "closed-aperture background, BCKGD_SUBTED)",
    },
    "residual_frac": {
        "description": "largest |block median| of the chop-pair differences of "
        "closed-aperture frames, / background level",
        "req_id": "METIS-5481",
        "limit": ("<=", "residual_frac"),
    },
    "background_level": {
        "description": "background level: median of the closed-aperture raw readout "
        "over the active region",
        "unit": "ADU",
    },
    "median_frac_max": {
        "description": "largest |median of a chop-pair difference over the active "
        "region| / background level",
    },
}


@pipeline_stage(
    name="img_rad_11_characterization",
    depends_on=("img_rad_11_metis_1098_check", "img_rad_11_metis_5481_check"),
    cluster=CLUSTER_CHOP,
    cluster_color=COLOR_CHOP,
    label="Characterization product (chop throw, residual background)",
)
def characterization_product(result):  # pylint: disable=too-many-locals
    """
    The run's characterization data product (modules/characterization.py): the throw,
    amplitude and residual-background quantities (summary), per chop pair a table
    (CHOP_PAIRS), and for METIS-1098 the chop positions on the detector
    (CHOP_POSITIONS).

    OUTPUTS:
    - str: the written FITS file
    """
    quantities = characterization.quantities_from(
        result.measured,
        result.sigma,
        SPECS,
        verdicts=result.verdicts,
        limits=result.limits,
    )
    scale = result.pixel_scale_mas / 1000.0
    extra = []
    if result.req_id == "METIS-1098":
        extra.append(
            characterization.table_hdu(
                "CHOP_PAIRS",
                [
                    ("pair", [p["pair"] for p in result.pairs], "", "chop pair i-j"),
                    ("throw", [p["throw"] for p in result.pairs], "arcsec", "throw"),
                    (
                        "throw_sigma",
                        [p["throw_sigma"] for p in result.pairs],
                        "arcsec",
                        "noise of the throw",
                    ),
                    (
                        "resid_chop",
                        [p["resid_chop"] for p in result.pairs],
                        "",
                        "median of the difference (PSFs masked) / background",
                    ),
                    (
                        "resid_dedicated",
                        [p["resid_dedicated"] for p in result.pairs],
                        "",
                        "median of BCKGD_SUBTED (PSF masked) / background",
                    ),
                ],
                comments=(
                    "Per chop pair (consecutive positions i-j around the square).",
                ),
            )
        )
        if result.positions is not None:
            extra.append(
                characterization.table_hdu(
                    "CHOP_POSITIONS",
                    [
                        (
                            "choppos",
                            np.arange(1, len(result.positions) + 1),
                            "",
                            "chop position",
                        ),
                        ("x", result.positions[:, 0], "pix", "PSF centre x"),
                        ("y", result.positions[:, 1], "pix", "PSF centre y"),
                        ("x_sigma", result.position_sigmas[:, 0], "pix", "noise of x"),
                        ("y_sigma", result.position_sigmas[:, 1], "pix", "noise of y"),
                        (
                            "x_arcsec",
                            (result.positions[:, 0] - result.positions[:, 0].mean())
                            * scale,
                            "arcsec",
                            "x relative to the mean position",
                        ),
                        (
                            "y_arcsec",
                            (result.positions[:, 1] - result.positions[:, 1].mean())
                            * scale,
                            "arcsec",
                            "y relative to the mean position",
                        ),
                    ],
                    comments=(
                        "PSF centre at each chop position (mean of its two "
                        "estimates from the chop-pair differences).",
                    ),
                )
            )
    else:
        extra.append(
            characterization.table_hdu(
                "CHOP_PAIRS",
                [
                    ("pair", [p["pair"] for p in result.pairs], "", "chop pair i-j"),
                    (
                        "level",
                        [p["level"] for p in result.pairs],
                        "ADU",
                        "background level of frame i",
                    ),
                    (
                        "residual_frac",
                        [p["residual_frac"] for p in result.pairs],
                        "",
                        "max |block median of the difference| / level",
                    ),
                    (
                        "residual_sigma",
                        [p["residual_sigma"] for p in result.pairs],
                        "",
                        "noise of residual_frac",
                    ),
                    (
                        "median_frac",
                        [p["median_frac"] for p in result.pairs],
                        "",
                        "median of the difference over the active region / level",
                    ),
                ],
                comments=("Per chop pair of closed-aperture frames (no PSF).",),
            )
        )
    return characterization.write_characterization(
        result.results_dir,
        "IMG-RAD-11",
        result.run_name,
        quantities,
        sim_header=result.header,
        input_files=tuple(result.file_names),
        extra_hdus=extra,
        cards=(
            ("REQ", result.req_id, "Requirement of the run"),
            ("INSTRUM", result.instrument, "Instrument set-up"),
            ("FILTER", str(result.header.get("FILTER", "")), "Filter"),
            ("PIXSCALE", result.pixel_scale_mas, "Pixel scale (mas/px)"),
            (
                "PLACEHLD",
                bool(result.limits.get("is_placeholder", False)),
                "Limit is a placeholder",
            ),
        ),
        comments=(
            "IMG-RAD-11 background subtraction with chopper: chop throw from the "
            "+/- PSFs of chop-pair differences (METIS-1098), residual background of "
            "chop-pair differences of closed-aperture frames (METIS-5481). Chopping "
            "is emulated in the SIM by shifting the WCU pinhole.",
        ),
        verdicts={result.req_id: result.verdicts.get(result.req_id, "NOT EVALUATED")},
    )


def log_summary(results):
    """
    Log a table of all runs (requirement, instrument, case, measured quantity,
    verdict, expected, consistency with the injected truth).

    OUTPUTS:
    - int: number of runs inconsistent with the injected truth
    """
    logging.info("==================================================")
    logging.info("IMG-RAD-11 SUMMARY")
    logging.info(
        "%-11s %-6s %-6s %-26s %-13s %-9s %s",
        "requirement",
        "instr",
        "case",
        "measured",
        "verdict",
        "expected",
        "consistent",
    )
    for res in results:
        if res.req_id == "METIS-1098":
            meas = f"throw {res.measured.get('throw', np.nan):.4f}\""
        else:
            meas = f"residual {res.measured.get('residual_frac', np.nan):.3g}"
        logging.info(
            "%-11s %-6s %-6s %-26s %-13s %-9s %s",
            res.req_id,
            res.instrument,
            res.case,
            meas,
            res.verdict_overall,
            res.header.get("EXPECTED", "-"),
            {True: "yes", False: "NO", None: "-"}[res.consistent],
        )
    n_bad = sum(1 for res in results if res.consistent is False)
    logging.info(
        "%s of %s runs inconsistent with the injected truth", n_bad, len(results)
    )
    logging.info("==================================================")
    return n_bad

"""
Unit tests for the LSS-RAD-12 analysis (modules/backbone_lss_rad_12_filter_transmission.py)
on synthetic arrays.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "main_scripts", _ROOT / "misc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from modules import backbone_lss_rad_12_filter_transmission as filt  # noqa: E402


def test_slit_mask_picks_the_slit_rows_and_columns():
    frame = np.zeros((100, 80))
    frame[20:80, 30:50] = 1000.0  # slit: columns 30-49, signal in rows 20-79
    mask = filt.slit_mask(frame, percent=20, smooth_px=1, min_row_frac=0.01)
    assert mask[50, 40] and not mask[50, 10] and not mask[10, 40]
    assert mask[20:80, 32:48].all()


def test_curve_on_map_and_red_side():
    lam = np.linspace(3.0, 4.0, 101)
    trans = np.where((lam > 3.4) & (lam < 3.6), 0.9, 0.0)
    lam_map = np.array([[3.2, 3.5, 3.7, np.nan]])
    on_map = filt.curve_on_map((lam, trans), lam_map)
    assert on_map[0, 0] == 0.0 and on_map[0, 1] == pytest.approx(0.9)
    assert np.isnan(on_map[0, 3])
    red, edge = filt.red_side_mask(lam_map, (lam, trans))
    assert 3.55 < edge < 3.65
    assert red[0, 2] and not red[0, 1] and not red[0, 3]


def test_leakage_and_honest_verdict():
    rng = np.random.default_rng(0)
    rate_spec = np.full((50, 50), 1000.0)
    region = np.zeros((50, 50), bool)
    region[10:40, 10:40] = True
    # true leakage 1e-3 with little noise: recovered
    rate_f = 1.0 + rng.normal(0.0, 0.01, rate_spec.shape)
    value, sigma, n = filt.leakage(rate_f, rate_spec, region)
    assert n == 900 and value == pytest.approx(1e-3, rel=0.01) and sigma < 1e-5
    # pure noise (zero true leakage) much larger than the limit per pixel: the
    # summed leakage is consistent with zero and its sigma reflects the noise
    rate_f = rng.normal(0.0, 1.0, rate_spec.shape)
    value, sigma, _ = filt.leakage(rate_f, rate_spec, region)
    assert abs(value) < 4 * sigma
    assert sigma == pytest.approx(1.0 / np.sqrt(900) / 1000.0, rel=0.1)


def test_row_deviation_mean_and_error():
    dev = np.zeros((4, 10))
    dev[1] = 0.05
    region = np.ones((4, 10), bool)
    region[3] = False
    mean, sem = filt.row_deviation(dev, region)
    assert mean[1] == pytest.approx(0.05) and sem[1] == pytest.approx(0.0)
    assert np.isnan(mean[3])


def _grid_frame(dim_factor=1.0, noise=1.0, seed=1):
    rng = np.random.default_rng(seed)
    shape = (400, 400)
    yy, xx = np.indices(shape)
    frame = rng.normal(0.0, noise, shape)
    positions = [(x, y) for x in range(60, 360, 60) for y in range(60, 360, 60)]
    for i, (x0, y0) in enumerate(positions):
        amp = 2.0e4 * (dim_factor if i == 7 else 1.0)
        frame += amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.7**2))
    return frame


FOV_CFG = {
    "fwhm_px": 4.0,
    "detect_nsigma": 20,
    "r_ap_px": 8,
    "r_in_px": 12,
    "r_out_px": 18,
}


@pytest.mark.parametrize("dim_factor, expected", [(1.0, "PASS"), (0.98, "FAIL")])
def test_grid_photometry_deviation(dim_factor, expected):
    frame = _grid_frame(dim_factor)
    positions, _, std = filt.grid_spots(frame, FOV_CFG)
    assert len(positions) == 25 and std == pytest.approx(1.0, rel=0.1)
    flux, sigma = filt.aperture_fluxes(frame, positions, FOV_CFG, 4.0, 100)
    dev, dev_sig, _, _ = filt.max_photometric_deviation(flux, sigma)
    from modules import analysis_common  # pylint: disable=import-outside-toplevel

    verdict = analysis_common.verdict_with_noise(dev, dev_sig, 0.01, 3)
    assert verdict == expected
    if expected == "FAIL":
        assert dev == pytest.approx(0.02, abs=0.003)


def test_exposure_scale_divides_out_the_bb_aperture_mask():
    # the BB signal scales with DIT x BB_APER: frames behind MASK06 (0.6) and OPEN
    # give the same rate
    assert filt.exposure_scale({"DIT": 0.5, "BB_APER": 0.6}) == pytest.approx(0.3)
    assert filt.exposure_scale({"DIT": 0.5}) == pytest.approx(0.5)


def test_run_names_unique_for_repeated_filters():
    names = {
        filt._run_name(  # pylint: disable=protected-access
            {"band": "N", "step": step, "filter": "N3"}, "ratio"
        )
        for step in (13, 14, 15)
    }
    assert names == {"ratio_N_step13_N3", "ratio_N_step14_N3", "ratio_N_step15_N3"}

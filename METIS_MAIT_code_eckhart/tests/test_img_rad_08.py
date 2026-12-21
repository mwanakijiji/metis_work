"""
Unit tests for the IMG-RAD-08 point vs. extended slope analysis
(modules/backbone_img_rad_08_point.py), on synthetic frames.
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "main_scripts", _ROOT / "misc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from modules import analysis_common  # noqa: E402
from modules import backbone_img_rad_08_point as rad08  # noqa: E402


def _gauss(shape, x0, y0, sigma, total):
    yy, xx = np.indices(shape)
    img = np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / sigma**2)
    return total * img / (2 * np.pi * sigma**2)


def test_aperture_flux_gaussian_with_background():
    img = _gauss((201, 201), 100.3, 99.6, 3.0, 1e4) + 5.0
    flux, noise = rad08.aperture_flux(img, (100.3, 99.6), 20, 40, 60)
    assert np.isclose(flux, 1e4, rtol=1e-4)
    assert noise >= 0


def test_centroid_near_finds_offset_source():
    rng = np.random.default_rng(1)
    img = _gauss((301, 301), 160.4, 137.8, 3.0, 1e5) + rng.normal(0, 0.1, (301, 301))
    x, y = rad08.centroid_near(img, 100)
    assert abs(x - 160.4) < 0.2 and abs(y - 137.8) < 0.2


def test_kernel_aperture_fraction_interpolates(tmp_path):
    """Two kernel wavelengths with different widths: the fraction is interpolated."""
    hdus = [fits.PrimaryHDU()]
    fracs = {}
    for lam, sigma in ((3.0, 4.0), (4.0, 8.0)):
        img = _gauss((129, 129), 64, 64, sigma, 1.0)
        hdu = fits.ImageHDU(img)
        hdu.header["WAVELENG"] = lam
        hdus.append(hdu)
        flux, _ = rad08.aperture_flux(img, (64, 64), 8, 30, 50)
        fracs[lam] = flux / img.sum()
    path = tmp_path / "PSF_TEST.fits"
    fits.HDUList(hdus).writeto(path)
    assert rad08.find_psf_kernel("TEST", [str(tmp_path)]) == str(path)
    assert rad08.find_psf_kernel("NOPE", [str(tmp_path)]) is None
    mid = rad08.kernel_aperture_fraction(str(path), 3.5, 8, 30, 50)
    assert np.isclose(mid, 0.5 * (fracs[3.0] + fracs[4.0]))
    assert fracs[3.0] > fracs[4.0]


def test_fit_log_slope_power_law():
    lam = np.array([3.29e-6, 3.82e-6, 4.06e-6])
    rate = 5.0 * (lam / 3.82e-6) ** -2.3
    fit = rad08.fit_log_slope(lam, rate, rate * 1e-3)
    assert np.isclose(fit["slope"], -2.3)
    # noise of the slope scales with the relative noise
    fit2 = rad08.fit_log_slope(lam, rate, rate * 2e-3)
    assert np.isclose(fit2["slope_err"], 2 * fit["slope_err"])


def test_slope_rel_diff_and_verdicts():
    value, sig = rad08.slope_rel_diff(0.5, 0.003, 0.5 + 0.105, 0.004, 1.05)
    assert np.isclose(value, 0.1)
    assert np.isclose(sig, 0.005 / 1.05)
    assert analysis_common.verdict_with_noise(value, sig, 0.03, 3) == "FAIL"
    value, sig = rad08.slope_rel_diff(0.5, 1e-4, 0.5 + 0.0105, 1e-4, 1.05)
    assert analysis_common.verdict_with_noise(value, sig, 0.03, 3) == "PASS"


def test_exposure_scale():
    hdr = fits.Header({"DIT": 0.04, "ND_FILT": "ND_OD2", "BB_APER": 0.25})
    assert np.isclose(rad08.exposure_scale(hdr), 0.04 * 1e-2 * 0.25)
    hdr = fits.Header({"DIT": 2.0, "ND_FILT": "None"})
    assert np.isclose(rad08.exposure_scale(hdr), 2.0)


def test_fit_slopes_cancels_filter_response():
    """
    The instrument's per-filter response (here Br_alpha 10x fainter, a narrow filter)
    is not a power law; with different relative noise for the two sources, separate
    fits would give different slopes. fit_slopes measures the difference from the
    ratio, so it gives back the injected tilt only.
    """
    filters = ["short-L", "Lp", "Br_alpha"]
    lam = dict(zip(filters, [3.29e-6, 3.82e-6, 4.06e-6]))
    response = dict(zip(filters, [1.3, 1.8, 0.11]))
    alpha, rel_diff, ref = 1.05, 0.01, 3.82e-6
    point, ext = {}, {}
    for f in filters:
        rate = 1e8 * response[f] * (lam[f] / ref) ** alpha
        point[f] = {"rate": rate, "sigma": rate * [9e-4, 7e-4, 1.1e-3][filters.index(f)]}
        rate_e = 0.67 * rate * (lam[f] / ref) ** (rel_diff * alpha)
        ext[f] = {"rate": rate_e, "sigma": rate_e * [2.2e-6, 1.9e-6, 2.4e-6][filters.index(f)]}
    res = rad08.SlopeRunResult(
        run_name="t", case="pass", filters=filters, point_files={}, extended_files={},
        header=fits.Header({"SLOPE_PT": alpha}), results_dir="", limits={
            "slope_rel_diff": 0.03}, analysis_cfg={"n_sigma": 3}, lam_c_m=lam,
        point=point, extended=ext,
    )
    res = rad08.slope_stability_check(rad08.fit_slopes(res))
    assert np.isclose(res.measured["slope_rel_diff"], rel_diff, rtol=1e-6)
    assert np.isclose(
        res.measured["s_extended"] - res.measured["s_point"], rel_diff * alpha
    )
    assert res.verdicts["SLOPE-STABILITY"] == "PASS"

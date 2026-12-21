"""
Unit tests for the LSS-OPT-10 analysis (modules/backbone_lss_opt_10_resolving_power.py)
on synthetic long-slit laser frames.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "main_scripts", _ROOT / "misc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from modules import backbone_lss_opt_10_resolving_power as res  # noqa: E402

CFG = {
    "slit_frac": 0.3,
    "smooth_px": 5,
    "edge_trim_px": 3,
    "n_segments": 2,
    "detect_nsigma": 10,
    "min_sep_px": 40,
    "line_half_window_px": 30,
    "n_boot": 20,
    "match_tol_um": 0.01,
    "gain_e_per_adu": {"L": 1e6},
    "n_sigma": 3,
    "limits": {"METIS-1222": {"resolving_power": 200}},
}
DLAM = 1e-3  # um per row
LAM0 = 3.0


def synthetic_frame(width=6.0, sigma=1.5, rows=(150, 300, 450), noise=1.0, seed=1):
    """Laser frame: lines (box*Gaussian along the rows) in slit columns 40-159."""
    rng = np.random.default_rng(seed)
    ny, nx = 600, 200
    frame = rng.normal(0.0, noise, (ny, nx))
    profile = sum(
        res.line_model(np.arange(ny), 2000.0, row, width, sigma, 0.0) for row in rows
    )
    frame[:, 40:160] += profile[:, None]
    lam_map = np.repeat((LAM0 + DLAM * np.arange(ny))[:, None], nx, axis=1)
    return frame, lam_map


def test_model_fwhm_limits():
    assert res.model_fwhm(1e-3, 2.0) == pytest.approx(res.FWHM_PER_SIGMA * 2.0, 1e-3)
    assert res.model_fwhm(8.0, 1e-3) == pytest.approx(8.0, 1e-3)
    fwhm = res.model_fwhm(5.0, 1.5)
    assert 5.0 < fwhm < 5.0 + res.FWHM_PER_SIGMA * 1.5


def test_sigma_for_fwhm_inverts_model_fwhm():
    sigma = res.sigma_for_fwhm(6.0, 12.0)
    assert res.model_fwhm(6.0, sigma) == pytest.approx(12.0, 1e-6)
    with pytest.raises(ValueError):
        res.sigma_for_fwhm(6.0, 5.0)


def test_line_model_integral():
    rows = np.arange(-50, 51, 0.1)
    assert np.sum(res.line_model(rows, 7.0, 0.0, 6.0, 1.5, 0.0)) * 0.1 == (
        pytest.approx(7.0, 1e-4)
    )


def test_slit_columns_and_segments():
    frame, _ = synthetic_frame()
    cols = res.find_slit_columns(frame, CFG)
    assert cols.min() >= 40 and cols.max() <= 159 and cols.size > 100
    segments = res.slit_segments(cols, 3)
    assert len(segments) == 3 and sum(s.size for s in segments) == cols.size


@pytest.mark.parametrize("width,sigma", [(6.0, 1.5), (0.5, 3.0), (8.0, 0.2)])
def test_fit_line_recovers_fwhm_and_honest_error(width, sigma):
    frame, lam_map = synthetic_frame(width, sigma, noise=3.0)
    cols = np.arange(40, 160)
    spectrum, noise = res.segment_spectrum(frame, cols, 1e6, 1)
    fit = res.fit_line(
        spectrum, noise, 300, 30, res.row_wavelengths(lam_map, cols), n_boot=30
    )
    truth = res.model_fwhm(width, sigma)
    assert np.isfinite(fit["fwhm_px_err"]) and fit["fwhm_px_err"] < 0.1 * truth
    assert abs(fit["fwhm_px"] - truth) < 4 * fit["fwhm_px_err"] + 1e-3
    assert fit["lam_um"] == pytest.approx(LAM0 + 300 * DLAM, abs=0.2 * DLAM)
    assert fit["dlam_dpx"] == pytest.approx(DLAM, 1e-6)


def test_resolving_power_and_deconvolution():
    assert res.resolving_power(3.0, 10.0, 1e-3) == pytest.approx(300.0)
    assert res.deconvolved_r(3.0, 5e-3, 3e-3) == pytest.approx(3.0 / 4e-3)
    assert np.isnan(res.deconvolved_r(3.0, 2e-3, 3e-3))


def test_lasers_and_matching():
    assert res.lasers_of(fits.Header({"LASERS": "3.3900,4.1500"})) == [3.39, 4.15]
    assert res.lasers_of(fits.Header()) == []
    assert res.match_expected(3.392, [3.39, 4.15], 0.01) == 3.39
    assert res.match_expected(3.5, [3.39, 4.15], 0.01) is None


def _write_run(tmp_path, frame, lam_map, header_cards):
    hdr = fits.Header({"NDIT": 1, "SAT_ADU": 1e9, **header_cards})
    lam_hdu = fits.ImageHDU(lam_map.astype(np.float32), name="WAVELENGTH_MAP")
    lam_hdu.header["WAVEMIN"] = LAM0
    lam_hdu.header["WAVEMAX"] = LAM0 + DLAM * frame.shape[0]
    path = tmp_path / "run.fits"
    fits.HDUList(
        [
            fits.PrimaryHDU(header=hdr),
            fits.ImageHDU(frame.astype(np.float32), name="BCKGD_SUBTED"),
            lam_hdu,
        ]
    ).writeto(path)
    return str(path)


def _run(path):
    state = {
        "file_name_abs": path,
        "band": "L",
        "det_key": "img_lm",
        "results_write_dir": str(Path(path).parent),
        "run_name": "test",
    }
    result = res.populate_run(state, {"lss_opt_10": CFG})
    return res.metis_1222_check(res.measure_lines(result))


@pytest.mark.parametrize("r_target,verdict", [(250, "PASS"), (150, "FAIL")])
def test_injected_r_is_recovered_with_the_right_verdict(tmp_path, r_target, verdict):
    frame, lam_map = synthetic_frame()
    nominal, _ = res.measure_frame_lines(frame, lam_map, CFG, 1e6, 1, n_segments=1)
    broadened, _ = res.broaden_lines(frame, nominal, r_target)
    lasers = ",".join(f"{LAM0 + DLAM * r:.4f}" for r in (150, 300, 450))
    result = _run(_write_run(tmp_path, broadened, lam_map, {"LASERS": lasers}))
    assert len(result.lines) == 3 * CFG["n_segments"]
    assert all(line["expected_um"] is not None for line in result.lines)
    assert result.measured["R_min"] == pytest.approx(r_target, rel=0.05)
    assert result.verdicts["METIS-1222"] == verdict


def test_missing_expected_line_is_inconclusive(tmp_path):
    frame, lam_map = synthetic_frame()  # nominal R ~ 300-500, all lines pass
    lasers = ",".join(f"{LAM0 + DLAM * r:.4f}" for r in (150, 300, 450, 550))
    result = _run(_write_run(tmp_path, frame, lam_map, {"LASERS": lasers}))
    assert result.verdicts["METIS-1222"] == "INCONCLUSIVE"


def test_no_lines_is_inconclusive(tmp_path):
    frame = np.random.default_rng(0).normal(0.0, 1.0, (600, 200))
    _, lam_map = synthetic_frame()
    result = _run(_write_run(tmp_path, frame, lam_map, {"LASERS": "3.1500"}))
    assert result.verdicts["METIS-1222"] == "INCONCLUSIVE"

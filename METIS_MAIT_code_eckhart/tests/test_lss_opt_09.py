"""
Unit tests for the LSS-OPT-09 analysis
(modules/backbone_lss_opt_09_wavelength_calibration.py) on synthetic long-slit laser
frames.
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

from modules import backbone_lss_opt_09_wavelength_calibration as wav  # noqa: E402
from modules import backbone_lss_opt_10_resolving_power as lines_mod  # noqa: E402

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
    "poly_order": 2,
    "min_snr": 50,
    "gain_e_per_adu": {"L": 1e6},
    "n_sigma": 3,
    "limits": {
        "METIS-1360": {"max_error_res_el": 0.2, "slit_repeatability_mas_ptv": 0.77}
    },
}
OBSERVING = {"lss_opt_09": CFG, "pixel_scales": {"img_lm": 5.0}}
ROWS = (100.0, 220.0, 340.0, 460.0, 560.0)
NY, NX = 640, 160


def lam_of_row(row):
    """True (slightly non-linear) wavelength solution [um]."""
    return 3.0 + 1e-3 * np.asarray(row, dtype=float) + 2e-7 * np.asarray(row) ** 2


def laser_frame(rows=ROWS, flux=3000.0, noise=1.0, seed=1):
    """Lines (box*Gaussian along the rows) at rows, in slit columns 30-129."""
    rng = np.random.default_rng(seed)
    frame = rng.normal(0.0, noise, (NY, NX))
    profile = sum(
        lines_mod.line_model(np.arange(NY), flux, row, 5.0, 1.3, 0.0) for row in rows
    )
    frame[:, 30:130] += profile[:, None]
    return frame


def write_run(tmp_path, calib, obs, lasers_rows=ROWS, name="run.fits"):
    lam_map = np.repeat(lam_of_row(np.arange(NY))[:, None], NX, axis=1)
    hdr = fits.Header(
        {
            "NDIT": 1,
            "SAT_ADU": 1e9,
            "LASERS": ",".join(f"{lam_of_row(r):.6f}" for r in lasers_rows),
        }
    )
    path = tmp_path / name
    fits.HDUList(
        [
            fits.PrimaryHDU(header=hdr),
            fits.ImageHDU(obs.astype(np.float32), name="BCKGD_SUBTED"),
            fits.ImageHDU(calib.astype(np.float32), name="CALIB_BCKGD_SUBTED"),
            fits.ImageHDU(lam_map.astype(np.float32), name="WAVELENGTH_MAP"),
        ]
    ).writeto(path)
    return str(path)


def run(path):
    state = {
        "file_name_abs": path,
        "band": "L",
        "slit": "C-38_1",
        "det_key": "img_lm",
        "results_write_dir": str(Path(path).parent),
        "run_name": "test",
    }
    result = wav.populate_run(state, OBSERVING)
    result = wav.wavelength_calibration(result)
    result = wav.apply_solution(result)
    return wav.metis_1360_check(result)


def test_wavelength_solution_exact_for_a_quadratic():
    rows = np.array(ROWS)
    sol = wav.wavelength_solution(rows, lam_of_row(rows), np.full(5, 1e-5), 2)
    lam, sig, disp = wav.evaluate_solution(sol, 300.0)
    assert lam == pytest.approx(float(lam_of_row(300.0)), abs=1e-9)
    assert disp == pytest.approx(1e-3 + 4e-7 * 300.0, rel=1e-6)
    assert 0 < sig < 1e-4
    assert np.nanmax(np.abs(wav.leave_one_out_um(sol))) < 1e-9


def test_wavelength_solution_reduces_order_and_needs_two_lines():
    sol = wav.wavelength_solution([10.0, 20.0], [3.0, 3.01], [1e-4, 1e-4], 2)
    assert sol["order"] == 1
    assert np.all(np.isnan(wav.leave_one_out_um(sol)))
    assert wav.wavelength_solution([10.0], [3.0], [1e-4], 2) is None


def test_shift_rows_moves_lines_and_conserves_flux():
    frame = laser_frame(noise=0.0)
    shifted = wav.shift_rows(frame, 0.7)
    cols = np.arange(30, 130)
    spec0 = frame[:, cols].sum(axis=1)
    spec1 = shifted[:, cols].sum(axis=1)
    window = slice(300, 380)
    rows = np.arange(NY)[window]
    c0 = np.sum(rows * spec0[window]) / spec0[window].sum()
    c1 = np.sum(rows * spec1[window]) / spec1[window].sum()
    assert c1 - c0 == pytest.approx(0.7, abs=0.01)
    assert spec1.sum() == pytest.approx(spec0.sum(), rel=1e-4)


def test_shift_for_error_uses_the_narrowest_line():
    assert wav.shift_for_error([8.0, 6.0, 7.0], 0.2) == pytest.approx(1.2)


def test_reference_passes_with_small_error(tmp_path):
    result = run(write_run(tmp_path, laser_frame(seed=1), laser_frame(seed=2)))
    assert len(result.solutions) == CFG["n_segments"]
    assert len(result.obs_lines) == len(ROWS) * CFG["n_segments"]
    assert result.measured["max_error_res_el"] < 0.05
    assert result.verdicts["METIS-1360"] == "PASS"
    assert result.verdicts["LINE-SNR"] == "PASS"
    assert result.measured["calib_loo_max_res_el"] < 0.1


@pytest.mark.parametrize("inj,verdict", [(0.1, "PASS"), (0.3, "FAIL")])
def test_injected_shift_is_recovered(tmp_path, inj, verdict):
    calib = laser_frame(seed=1)
    obs = laser_frame(seed=2)
    nominal, _ = lines_mod.measure_frame_lines(
        obs, np.repeat(lam_of_row(np.arange(NY))[:, None], NX, axis=1), CFG, 1e6, 1,
        n_segments=1,
    )
    shift = wav.shift_for_error([d["fwhm_px"] for d in nominal], inj)
    result = run(write_run(tmp_path, calib, wav.shift_rows(obs, shift)))
    assert result.measured["max_error_res_el"] == pytest.approx(inj, abs=0.02)
    assert result.verdicts["METIS-1360"] == verdict
    # goal: slit shift in mas = mean line shift x pixel scale
    assert result.measured["slit_shift_mas"] == pytest.approx(5.0 * shift, rel=0.05)
    assert result.verdicts["METIS-1360 goal"] == "FAIL"  # > 0.77 mas


def test_missing_observation_line_is_inconclusive(tmp_path):
    obs = laser_frame(rows=ROWS[:-1], seed=2)  # last line missing
    result = run(write_run(tmp_path, laser_frame(seed=1), obs))
    assert result.verdicts["METIS-1360"] == "INCONCLUSIVE"


def test_faint_lines_fail_the_snr_goal(tmp_path):
    faint = 4.0  # flux per column: S/N ~ 20 over the slit
    result = run(
        write_run(
            tmp_path, laser_frame(flux=faint, seed=1), laser_frame(flux=faint, seed=2)
        )
    )
    assert result.measured["min_snr"] < 50
    assert result.verdicts["LINE-SNR"] == "FAIL"

"""
Unit tests for the IMG-OPT-08 ADC chromatic behaviour analysis
(modules/backbone_img_opt_08_adc_chromatic.py) on synthetic pinhole long-slit laser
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

from modules import backbone_img_opt_08_adc_chromatic as adc  # noqa: E402

NY, NX = 600, 80
X0 = 40.3  # spot column, ADC out
ROWS = (80.0, 190.0, 300.0, 410.0, 520.0)
D_NOM = (-1.2, -0.6, 0.0, 0.45, 0.8)  # nominal ADC displacement [px]


def lam_of_row(row):
    return 3.0 + 2e-3 * np.asarray(row, dtype=float)


LAMS = [round(float(lam_of_row(r)), 4) for r in ROWS]


def nominal_cfg(span=None):
    out = [{"lam_um": lam, "x_px": X0, "y_px": r} for lam, r in zip(LAMS, ROWS)]
    zd = [
        {"lam_um": lam, "x_px": X0 + d, "y_px": r}
        for lam, r, d in zip(LAMS, ROWS, D_NOM)
    ]
    return {
        "L": {
            "adc_out": {"lines": out},
            "adc_zd41": {"dispersion_span_px": span, "lines": zd},
        }
    }


CFG = {
    "smooth_px": 3,
    "col_half_window_px": 10,
    "row_half_window_px": 8,
    "detect_nsigma": 10,
    "min_sep_px": 50,
    "match_tol_um": 0.01,
    "gain_e_per_adu": {"L": 1e6},
    "min_lines": 3,
    "n_mc": 200,
    "n_sigma": 3,
    "saturation_frac": 0.8,
    "limits": {"METIS-2757": {"residual_rms_frac": 0.03}},
    "nominal_adc": nominal_cfg(),
}
OBSERVING = {"img_opt_08": CFG}


def spot_signal(rows=ROWS, flux=2e5, sigma=1.7):
    """Noise-free Gaussian spots at (X0, row)."""
    yy, xx = np.mgrid[0:NY, 0:NX]
    frame = np.zeros((NY, NX))
    for row in rows:
        frame += (
            flux
            / (2 * np.pi * sigma**2)
            * np.exp(-0.5 * (((xx - X0) / sigma) ** 2 + ((yy - row) / sigma) ** 2))
        )
    return frame


def noisy(frame, seed, noise=1.0):
    return frame + np.random.default_rng(seed).normal(0.0, noise, frame.shape)


def lam_rows():
    return lam_of_row(np.arange(NY))


def adc_signal(inject, rows=ROWS):
    span = np.ptp(D_NOM)
    shift = adc.displacement_per_row(lam_rows(), LAMS, D_NOM, inject, span, LAMS)
    return adc.shift_along_slit(spot_signal(rows), shift)


def write(tmp_path, name, frame, lasers=LAMS):
    lam_map = np.repeat(lam_rows()[:, None], NX, axis=1)
    hdr = fits.Header(
        {"NDIT": 1, "SAT_ADU": 1e9, "LASERS": ",".join(f"{v:.4f}" for v in lasers)}
    )
    path = tmp_path / name
    fits.HDUList(
        [
            fits.PrimaryHDU(header=hdr),
            fits.ImageHDU(frame.astype(np.float32), name="BCKGD_SUBTED"),
            fits.ImageHDU(lam_map.astype(np.float32), name="WAVELENGTH_MAP"),
        ]
    ).writeto(path)
    return str(path)


def run(tmp_path, adc_frame, base_frame=None):
    base_frame = noisy(spot_signal(), 1) if base_frame is None else base_frame
    state = {
        "file_name_abs": write(tmp_path, "adc.fits", adc_frame),
        "baseline_file_abs": write(tmp_path, "out.fits", base_frame),
        "band": "L",
        "adc_key": "adc_zd41",
        "results_write_dir": str(tmp_path),
        "run_name": "test",
    }
    result = adc.populate_run(state, OBSERVING)
    result = adc.measure_spots(result)
    return adc.metis_2757_check(result)


def test_shift_along_slit_moves_spot_and_conserves_flux():
    frame = spot_signal()
    shifted = adc.shift_along_slit(frame, np.full(NY, 0.37))
    cols = np.arange(NX)
    before = (frame.sum(axis=0) * cols).sum() / frame.sum()
    after = (shifted.sum(axis=0) * cols).sum() / shifted.sum()
    assert after - before == pytest.approx(0.37, abs=2e-3)
    assert shifted.sum() == pytest.approx(frame.sum(), rel=1e-4)


def test_perturbation_pattern_is_mean_free_unit_rms():
    pattern = adc.perturbation_pattern(LAMS, LAMS)
    assert np.mean(pattern) == pytest.approx(0.0, abs=1e-12)
    assert np.sqrt(np.mean(pattern**2)) == pytest.approx(1.0)


def test_residual_metric():
    d_nom = np.array(D_NOM)
    assert adc.residual_metric(d_nom, d_nom, 2.0)[0] == pytest.approx(0.0)
    # a constant offset is alignment, not chromatic: removed
    metric, _, offset, _ = adc.residual_metric(d_nom + 0.5, d_nom, 2.0)
    assert metric == pytest.approx(0.0, abs=1e-12)
    assert offset == pytest.approx(0.5)
    resid = np.array([0.1, -0.1, 0.1, -0.1, 0.0])
    assert adc.residual_metric(d_nom + resid, d_nom, 2.0)[0] == pytest.approx(
        np.sqrt(np.mean((resid - resid.mean()) ** 2)) / 2.0
    )


def test_nominal_table_and_span():
    table = adc.nominal_table(CFG["nominal_adc"], "L", "adc_zd41")
    assert [v["d_nom"] for v in table.values()] == pytest.approx(D_NOM)
    assert adc.dispersion_span(CFG["nominal_adc"], "L", "adc_zd41") == pytest.approx(
        np.ptp(D_NOM)
    )
    assert adc.dispersion_span(nominal_cfg(span=5.0), "L", "adc_zd41") == 5.0


@pytest.mark.parametrize("inject", [0.0, 0.01, 0.08])
def test_injection_is_recovered_noise_free(tmp_path, inject):
    result = run(tmp_path, adc_signal(inject), base_frame=spot_signal())
    assert result.measured["residual_rms_frac"] == pytest.approx(inject, abs=2e-3)


@pytest.mark.parametrize(
    "inject, verdict", [(0.0, "PASS"), (0.01, "PASS"), (0.08, "FAIL")]
)
def test_verdicts_with_noise(tmp_path, inject, verdict):
    result = run(tmp_path, noisy(adc_signal(inject), 2))
    assert result.verdicts["METIS-2757"] == verdict
    assert result.measured["n_lines"] == len(ROWS)


def test_missing_line_is_inconclusive(tmp_path):
    result = run(tmp_path, noisy(adc_signal(0.0, rows=ROWS[:-1]), 2))
    assert result.verdicts["METIS-2757"] == "INCONCLUSIVE"


def test_characterization_product(tmp_path):
    from modules import characterization

    result = run(tmp_path, noisy(adc_signal(0.01), 2))
    out = adc.characterization_product(result)
    summary = characterization.read_summary(out)
    assert summary["residual_rms_frac"]["verdict"] == "PASS"
    assert len(fits.getdata(out, "LINES")) == len(ROWS)

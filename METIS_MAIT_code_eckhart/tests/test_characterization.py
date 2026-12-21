"""
Unit tests for the characterization data products (modules/characterization.py) and
LSS-OPT-10's (backbone_lss_opt_10_resolving_power.characterization_product).
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "main_scripts", _ROOT / "misc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from modules import characterization as char  # noqa: E402
from modules import backbone_lss_opt_10_resolving_power as res  # noqa: E402


def _write(tmp_path):
    quantities = [
        char.quantity("R_min", 583.2, "minimum R", sigma=0.4, req_id="METIS-1222",
                      limit=">= 200", verdict="PASS"),
        char.quantity("FWHM_px_median", 6.97, "median FWHM", unit="pix"),
        char.quantity("n_fits", 24, "number of fits"),
    ]
    extra = [
        char.table_hdu(
            "LINES",
            [("lambda", [3.39, 3.6], "um", "line wavelength"),
             ("R", [600.0, 590.0], "", "resolving power")],
            comments=("One row per line.",),
        ),
        char.image_hdu("MAP", np.ones((4, 5)), "adu", comments=("A map.",)),
    ]
    header = fits.Header({"CASE": "pass", "SIMVER": "x", "EXPECTED": "PASS"})
    return char.write_characterization(
        str(tmp_path), "TEST-01", "run_a", quantities, sim_header=header,
        input_files=("/some/dir/in.fits",), extra_hdus=extra,
        cards=(("BANDSET", "L", "Band"),), comments=("Test product.",),
    )


def test_product_layout_and_metadata(tmp_path):
    path = _write(tmp_path)
    assert Path(path).name == "characterization_TEST-01_run_a.fits"
    with fits.open(path) as hdul:
        assert [h.name for h in hdul] == ["PRIMARY", "CHARACTERIZATION", "LINES", "MAP"]
        hdr = hdul[0].header
        assert hdr["PRODCATG"] == "CHARACTERIZATION"
        assert hdr["TEST_ID"] == "TEST-01" and hdr["RUN"] == "run_a"
        assert hdr["CASE"] == "pass" and hdr["EXPECTED"] == "PASS"
        assert hdr["INFILE1"] == "in.fits"
        assert hdr["VREQ1"] == "METIS-1222" and hdr["VERDICT1"] == "PASS"
        assert hdr["BANDSET"] == "L"
        assert np.isclose(hdr["HIERARCH QC R MIN"], 583.2)
        summary = hdul["CHARACTERIZATION"]
        assert summary.columns.names == [c[0] for c in char.SUMMARY_COLUMNS]
        assert summary.header["TCOMM1"] == char.SUMMARY_COLUMNS[0][2]
        lines = hdul["LINES"]
        assert lines.columns["lambda"].unit == "um"
        assert lines.header["TCOMM2"] == "resolving power"
        assert "One row per line." in str(lines.header["COMMENT"])
        assert hdul["MAP"].header["BUNIT"] == "adu"


def test_read_summary_round_trip(tmp_path):
    summary = char.read_summary(_write(tmp_path))
    assert set(summary) == {"R_min", "FWHM_px_median", "n_fits"}
    assert np.isclose(summary["R_min"]["value"], 583.2)
    assert np.isclose(summary["R_min"]["sigma"], 0.4)
    assert summary["R_min"]["verdict"] == "PASS"
    assert summary["FWHM_px_median"]["unit"] == "pix"
    assert np.isnan(summary["n_fits"]["sigma"]) and summary["n_fits"]["req_id"] == ""


def test_readme_generated_from_metadata(tmp_path):
    path = _write(tmp_path)
    text = Path(path).with_suffix(".md").read_text(encoding="utf-8")
    assert text.startswith("# TEST-01 characterization: run run_a")
    for snippet in (
        "## Extension `CHARACTERIZATION`",
        "| R_min | 583.2 | 0.4 |",
        "## Extension `LINES`",
        "| lambda | um | line wavelength |",
        "Image, shape (4, 5), unit `adu`.",
        "Test product.",
        "| BANDSET | L | Band |",
    ):
        assert snippet in text, snippet


def test_lss_opt_10_characterization_product(tmp_path):
    line = {
        "lam_um": 3.39, "expected_um": 3.39, "segment": 0, "n_cols": 300,
        "center": 1201.1, "center_err": 0.01, "fwhm_px": 6.97, "fwhm_px_err": 0.02,
        "width": 6.0, "sigma": 1.5, "dlam_dpx": 7.4e-4, "R": 657.0, "R_err": 2.0,
        "R_inst": 700.0, "snr": 3e4, "chi2_red": 1.1,
    }
    other = {**line, "lam_um": 3.6, "expected_um": None, "R": 600.0}
    result = res.ResolvingPowerResult(
        run_name="L_reference", band="L", det_key="img_lm", file_name="x.fits",
        header=fits.Header({"CASE": "reference", "LINEFWHM": 0.0024}),
        results_dir=str(tmp_path), limits={"resolving_power": 200},
        analysis_cfg={}, expected_lines_um=[3.39, 3.6], lines=[line, other],
        spectrum={"spectrum": np.ones(10), "noise": np.ones(10),
                  "lam_rows": np.linspace(3, 4, 10), "cols": np.arange(5)},
        measured={"R_min": 600.0, "R_min_lam_um": 3.6, "R_median": 628.5,
                  "lines_span_um": (3.39, 3.6), "trace_span_um": (2.9, 4.2),
                  "n_lines_found": 2, "n_slit_cols": 5},
        sigma={"R_min": 2.0}, verdicts={"METIS-1222": "PASS"},
    )
    path = res.characterization_product(result)
    summary = char.read_summary(path)
    assert summary["R_min"]["verdict"] == "PASS"
    assert summary["R_min"]["limit"] == ">= 200"
    assert np.isclose(summary["R_max"]["value"], 657.0)
    assert np.isclose(summary["trace_lambda_max"]["value"], 4.2)
    lines = fits.getdata(path, "LINES")
    assert len(lines) == 2 and np.isnan(lines["lambda_exp"][1])
    assert len(fits.getdata(path, "SPECTRUM")) == 10
    assert Path(path).with_suffix(".md").exists()


def test_quantities_from_specs_limits_and_verdicts():
    rows = char.quantities_from(
        {"a": 0.01, "b": 3, "arr": np.ones(3), "skip": 1.0},
        {"a": 0.002},
        {
            "a": {"description": "A", "unit": "mas", "req_id": "R-1",
                  "limit": ("<=", "a")},
            "b": {"description": "B", "req_id": "R-2", "verdict": "R-2 part",
                  "limit": ">= 2"},
            "arr": {"description": "not a scalar"},
            "missing": {"description": "not measured"},
        },
        verdicts={"R-1": "PASS", "R-2 part": "FAIL"},
        limits={"a": 0.03},
    )
    assert [r["quantity"] for r in rows] == ["a", "b"]
    assert rows[0]["limit"] == "<= 0.03" and rows[0]["verdict"] == "PASS"
    assert np.isclose(rows[0]["sigma"], 0.002) and np.isnan(rows[1]["sigma"])
    assert rows[1]["limit"] == ">= 2" and rows[1]["verdict"] == "FAIL"


def test_verdicts_argument_adds_rows_for_requirements_without_quantity(tmp_path):
    path = char.write_characterization(
        str(tmp_path), "TEST-02", "r", [char.quantity("x", 1.0, "x", req_id="R-1",
                                                       verdict="PASS")],
        verdicts={"R-1": "FAIL", "R-2": "NOT EVALUATED"},
    )
    hdr = fits.getheader(path, 0)
    assert (hdr["VREQ1"], hdr["VERDICT1"]) == ("R-1", "FAIL")
    assert (hdr["VREQ2"], hdr["VERDICT2"]) == ("R-2", "NOT EVALUATED")
    summary = char.read_summary(path)
    assert summary["verdict_R-2"]["verdict"] == "NOT EVALUATED"
    assert np.isnan(summary["verdict_R-2"]["value"])
    assert "verdict_R-1" not in summary


def test_image_hdu_dtype():
    hdu = char.image_hdu("LABELS", np.arange(6).reshape(2, 3), "", dtype=np.int32)
    assert hdu.data.dtype.kind == "i"


def test_img_rad_08_characterization_product(tmp_path):
    from modules import backbone_img_rad_08_point as rad08

    filters = ["short-L", "Lp"]
    point_files, ext_files = {}, {}
    for f in filters:
        for kind, store in (("point", point_files), ("flat", ext_files)):
            p = tmp_path / f"{kind}_{f}.fits"
            fits.PrimaryHDU(header=fits.Header({"PSF_KERN": "K", "CASE": "pass"})
                            ).writeto(p)
            store[f] = str(p)
    res = rad08.SlopeRunResult(
        run_name="pass", case="pass", filters=filters, point_files=point_files,
        extended_files=ext_files, header=fits.Header({"CASE": "pass",
                                                      "EXPECTED": "PASS"}),
        results_dir=str(tmp_path), limits={"slope_rel_diff": 0.03},
        analysis_cfg={"r_ap_px": 30}, lam_c_m={"short-L": 3.29e-6, "Lp": 3.82e-6},
        point={f: {"xy": (1.0, 2.0), "flux": 10.0, "ap_frac": 0.9, "rate": 5.0,
                   "sigma": 0.1} for f in filters},
        extended={f: {"mean": 2.0, "rate": 1.0, "sigma": 0.01} for f in filters},
        measured={"slope_rel_diff": 0.005, "slope_diff": 0.005, "alpha": 1.0,
                  "slope_extended_corrected": 1.005, "s_point": 0.1,
                  "s_extended": 0.105},
        sigma={"slope_rel_diff": 0.006, "slope_diff": 0.006},
        verdicts={"SLOPE-STABILITY": "PASS"},
    )
    path = rad08.characterization_product(res)
    summary = char.read_summary(path)
    assert summary["slope_rel_diff"]["limit"] == "<= 0.03"
    assert summary["slope_rel_diff"]["verdict"] == "PASS"
    table = fits.getdata(path, "FILTERS")
    assert list(table["filter"]) == filters
    assert np.allclose(table["ratio"], 0.2)
    assert fits.getval(path, "INFILE4") == "flat_Lp.fits"


def test_stray_light_characterization_parts():
    from modules import stray_light_common as slc

    seg = np.zeros((20, 20), dtype=np.int32)
    seg[2:5, 2:5] = 1
    res = slc.StrayLightResult(
        file_absname="/x/frame.fits", filter_name="Lp", detector="LM",
        image=np.zeros((20, 20)), segment_map=seg, psf_max=100.0,
        background_rms=0.5, segmentation_method="combined",
        centroids={"x_center_pix_fullarray_normsamp": 10.0,
                   "y_center_pix_fullarray_normsamp": 11.0},
        regions=[slc.StrayLightRegion(label=1, spatial_scale=1.7,
                                      peak_irradiance=0.02, total_flux=0.1,
                                      area_pix=9, surface_brightness=0.011,
                                      metis_9522_limit=4.5)],
    )
    quantities, hdus, cards = slc.characterization_parts(res)
    names = {q["quantity"]: q["value"] for q in quantities}
    assert names["n_regions"] == 1 and names["psf_x"] == 10.0
    assert [h.name for h in hdus] == ["REGIONS", "SEGMENT_MAP"]
    assert np.isclose(hdus[0].data["peak_frac"][0], 2e-4)
    assert hdus[1].data.dtype.kind == "i"
    assert ("FILTER", "Lp", "Filter") in cards


def test_block_mean_ignores_nans():
    img = np.arange(16, dtype=float).reshape(4, 4)
    img[0, 0] = np.nan
    img[2:, 2:] = np.nan
    out = char.block_mean(img, 2)
    assert out.shape == (2, 2)
    assert np.isclose(out[0, 0], (1 + 4 + 5) / 3)
    assert np.isnan(out[1, 1])

"""
Unit tests for the requirement scenarios of the SIM scripts (modules/sim_common.py) and
the per-test injections (that what is injected is what the ANALYSIS measures).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

# the SIM scripts and modules import pipeline_registry from misc/
_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "main_scripts", _ROOT / "misc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import LSS_OPT_09_wavelength_calibration_SIM as sim_lss09  # noqa: E402
import LSS_OPT_10_spectral_resolving_power_SIM as sim_lss10  # noqa: E402
import LSS_RAD_12_imaging_filter_transmission_SIM as sim_lss12  # noqa: E402
import IMG_OPT_01_METIS_AIT_img_cal_fov_SIM as sim01  # noqa: E402
import IMG_OPT_02_METIS_AIT_img_cal_distortion_SIM as sim02  # noqa: E402
import IMG_OPT_03_METIS_AIT_img_cal_psf_quality_SIM as sim03  # noqa: E402
import IMG_OPT_04_METIS_AIT_img_stray_light_SIM as sim04  # noqa: E402
import IMG_OPT_05_optomechanical_stability_SIM as sim_opt05  # noqa: E402
import IMG_OPT_06_METIS_AIT_out_of_field_SIM as sim06  # noqa: E402
import IMG_OPT_07_pupil_imaging_SIM as sim_opt07  # noqa: E402
import IMG_RAD_07_photometric_performance_SIM as sim07  # noqa: E402
import IMG_RAD_08_point_vs_extended_slope_SIM as sim_rad08  # noqa: E402
import IMG_RAD_09_nominal_background_behavior_SIM as sim09  # noqa: E402
import IMG_RAD_11_background_systematics_w_chopper_SIM as sim_rad11  # noqa: E402
from modules import sim_common  # noqa: E402
from modules import config_common  # noqa: E402
from modules.config_common import load_observing_config  # noqa: E402
from modules import backbone_img_rad_09_nom as nom  # noqa: E402
from modules import rsrf_common  # noqa: E402

LIMIT_LE = {"x": {"value": 1.0, "pass_if": "<="}}
LIMIT_GE = {"x": {"value": 1.0, "pass_if": ">="}}
LIMIT_IN = {"x": {"value": [10.0, 11.0], "pass_if": "in"}}


@pytest.mark.parametrize(
    "limit, value, expected",
    [
        (LIMIT_LE, 0.5, "PASS"),
        (LIMIT_LE, 1.0, "PASS"),
        (LIMIT_LE, 2.0, "FAIL"),
        (LIMIT_GE, 2.0, "PASS"),
        (LIMIT_GE, 0.5, "FAIL"),
        (LIMIT_IN, 10.5, "PASS"),
        (LIMIT_IN, 9.5, "FAIL"),
        (LIMIT_IN, 11.5, "FAIL"),
    ],
)
def test_expected_outcome(limit, value, expected):
    assert sim_common.expected_outcome(limit, {"x": value}) == expected


def test_expected_outcome_fails_if_any_quantity_fails():
    limit = {**LIMIT_LE, "y": {"value": 1.0, "pass_if": ">="}}
    assert sim_common.expected_outcome(limit, {"x": 0.5, "y": 2.0}) == "PASS"
    assert sim_common.expected_outcome(limit, {"x": 0.5, "y": 0.5}) == "FAIL"


def test_check_cases():
    req_cfg = {
        "limit": LIMIT_IN,
        "cases": {
            "pass": {"inject": {"x": 10.5}},
            "fail": {"inject": {"x": 11.5}},
            "fail_low": {"inject": {"x": 9.5}},
        },
    }
    assert sim_common.check_cases("R", req_cfg) == {
        "pass": "PASS",
        "fail": "FAIL",
        "fail_low": "FAIL",
    }


@pytest.mark.parametrize(
    "cases",
    [
        {"pass": {"inject": {"x": 0.5}}},  # no 'fail' case
        {"pass": {"inject": {"x": 2.0}}, "fail": {"inject": {"x": 3.0}}},  # wrong side
        {"pass": {"inject": {"x": 0.5}}, "fail": {"inject": {}}},  # nothing injected
    ],
)
def test_check_cases_exits_on_bad_cases(cases):
    with pytest.raises(SystemExit):
        sim_common.check_cases("R", {"limit": LIMIT_LE, "cases": cases})


def test_resolve_for_detector():
    req_cfg = {
        "simulate": True,
        "limit": LIMIT_LE,
        "by_detector": {"img_n": {"limit": LIMIT_GE}},
    }
    assert sim_common.resolve_for_detector(req_cfg, "img_lm")["limit"] == LIMIT_LE
    resolved_n = sim_common.resolve_for_detector(req_cfg, "img_n")
    assert resolved_n["limit"] == LIMIT_GE and "by_detector" not in resolved_n
    assert req_cfg["limit"] == LIMIT_LE  # not modified


def test_requirement_cards():
    req_cfg = {
        "req_id": "METIS-1",
        "limit": {**LIMIT_IN, "y": {"value": 2.0, "pass_if": "<="}},
    }
    cards = {
        key: value
        for key, value, _ in sim_common.requirement_cards(
            "R", req_cfg, "pass", {"x": 10.5, "y": 1.0}, "PASS", "simver"
        )
    }
    assert cards["REQ_ID"] == "METIS-1" and cards["EXPECTED"] == "PASS"
    assert cards["REQ_LIM1"] == "10,11" and cards["PASS_IF1"] == "in"
    assert cards["REQ_LIM2"] == 2.0 and cards["INJ_VAL2"] == 1.0
    assert cards["REQ_PLH"] is False


def test_requirement_applies():
    lm = {"obs_mode": "wcu_img_lm"}
    assert sim_common.requirement_applies({}, "a", lm)
    assert not sim_common.requirement_applies({"instruments": ["b"]}, "a", lm)
    assert not sim_common.requirement_applies({"detectors": ["img_n"]}, "a", lm)


def test_scenario_configs_are_consistent():
    # every simulated requirement of every SIM scenario has valid cases (for each
    # detector it is resolved for) and a simulator
    scenarios = {
        "config_file_IMG_OPT_01_METIS_AIT_img_cal_fov_SIM.yaml": sim01.SIMULATORS,
        "config_file_IMG_OPT_02_distortion_SIM.yaml": sim02.SIMULATORS,
        "config_file_IMG_OPT_03_SIM.yaml": sim03.SIMULATORS,
        "config_file_IMG_OPT_04_stray_light_SIM.yaml": sim04.SIMULATORS,
        "config_file_IMG_OPT_05_optomechanical_stability_SIM.yaml": (
            sim_opt05.SIMULATORS
        ),
        "config_file_IMG_OPT_06_outoffield_stray_light_SIM.yaml": sim06.SIMULATORS,
        "config_file_IMG_OPT_07_pupil_imaging_SIM.yaml": sim_opt07.SIMULATORS,
        "config_file_IMG_RAD_07_phot_performance_SIM.yaml": sim07.SIMULATORS,
        "config_file_IMG_RAD_08_point_vs_extended_slope_SIM.yaml": (
            sim_rad08.SIMULATORS
        ),
        "config_file_IMG_RAD_09_nominal_background_SIM.yaml": sim09.SIMULATORS,
        "config_file_IMG_RAD_11_background_systematics_SIM.yaml": (
            sim_rad11.SIMULATORS
        ),
        "config_file_LSS_RAD_12_filter_transmission_SIM.yaml": (
            sim_lss12.SIMULATORS
        ),
        "config_file_LSS_OPT_10_resolving_power_SIM.yaml": sim_lss10.SIMULATORS,
        "config_file_LSS_OPT_09_wavelength_calibration_SIM.yaml": (
            sim_lss09.SIMULATORS
        ),
    }
    for file_name, simulators in scenarios.items():
        with open(_ROOT / "config" / file_name, encoding="utf-8") as file:
            scenario = yaml.safe_load(file)
        instruments = sim_common.scenario_instruments(scenario)
        for req_key, req_cfg in scenario["requirements"].items():
            if not req_cfg.get("simulate"):
                continue
            if simulators is not None:
                assert req_key in simulators, (file_name, req_key)
            if "cases" not in req_cfg:
                # reference frames (e.g. TABLE-4-1, GRID-FRAMES): no limit or cases
                continue
            applies_to = [
                name
                for name, inst in instruments.items()
                if sim_common.requirement_applies(req_cfg, name, inst)
            ]
            assert applies_to, (file_name, req_key)
            for name in applies_to:
                det_key = sim_common.detector_key(instruments[name]["obs_mode"])
                sim_common.check_cases(
                    req_key, sim_common.resolve_for_detector(req_cfg, det_key)
                )


def test_load_observing_config_merge_order(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "a.yaml").write_text("pixel_scales: {img_lm: 1.0}\nk: a\n")
    (tmp_path / "config" / "b.yaml").write_text("k: b\n")
    common = Path(_ROOT / "config" / "config_file_common_observing_params.yaml")
    (tmp_path / "config" / common.name).write_text(common.read_text())
    merged = load_observing_config(
        str(tmp_path) + "/", "config/a.yaml", "config/b.yaml"
    )
    assert merged["k"] == "b"  # later files win
    assert merged["pixel_scales"] == {"img_lm": 1.0}  # test file over the common one
    assert merged["saturation_adu"]["img_lm"] == 25000  # from the common one


def _gaussian_psf(shape, center, sigma, amplitude=1.0):
    yy, xx = np.indices(shape)
    return amplitude * np.exp(
        -((yy - center[0]) ** 2 + (xx - center[1]) ** 2) / (2 * sigma**2)
    )


@pytest.mark.parametrize("factor", [0.92, 0.6])
def test_inject_strehl_lowers_peak_and_conserves_flux(factor):
    signal = _gaussian_psf((121, 121), (60, 60), sigma=1.5, amplitude=1000.0)
    signal_new, s = sim03.inject_strehl(signal, factor, halo_sigma_pix=4.0)
    assert 0.0 < s < 1.0
    assert np.max(signal_new) == pytest.approx(factor * np.max(signal), rel=1e-6)
    assert np.sum(signal_new) == pytest.approx(np.sum(signal), rel=1e-6)


def test_inject_strehl_rejects_factor_above_one():
    with pytest.raises(ValueError):
        sim03.inject_strehl(np.ones((5, 5)), 1.2, halo_sigma_pix=1.0)


@pytest.mark.parametrize("direction", ["+x", "-y"])
def test_scaled_out_of_field_scatter(direction):
    scatter = sim06.scaled_out_of_field_scatter((64, 80), 1e5, 1e4, direction)
    assert 1e5 / np.max(scatter) == pytest.approx(1e4)


@pytest.mark.parametrize("pixel_scale_mas, fov_injected", [(5.47, 11.5), (6.79, 12.0)])
def test_dither_positions_give_injected_fov(pixel_scale_mas, fov_injected):
    # as the ANALYSIS (backbone_img_opt_01_fov.fov_calc): pixel scale from the corner
    # separations taken to be 2 * the nominal dither offset, times illuminated pixels
    offset, n_pix = 3.0, 1920
    fov_true = pixel_scale_mas / 1000.0 * n_pix
    positions_pix = (
        sim01.dither_positions(offset, fov_true, fov_injected)
        / (pixel_scale_mas / 1000.0)
    )
    sides_pix = np.linalg.norm(positions_pix - np.roll(positions_pix, -1, axis=0), axis=1)
    fov_measured = np.mean(2 * offset / sides_pix * n_pix)
    assert fov_measured == pytest.approx(fov_injected)


def test_artefact_labels_avoid_psf():
    cfg = {"seed": 4, "n_shapes": 5, "pixels_per_shape": [30, 60]}
    labels = sim04.artefact_labels((200, 200), cfg, psf_yx=(100, 100), exclusion_pix=40)
    yy, xx = np.indices(labels.shape)
    assert not np.any(labels[(yy - 100) ** 2 + (xx - 100) ** 2 < 40**2])
    assert sorted(np.unique(labels)) == list(range(int(labels.max()) + 1))


def test_artefact_image_amplitudes_and_flux():
    labels = np.zeros((50, 50), dtype=np.int32)
    labels[10:20, 10:20] = 1
    labels[30:34, 30:40] = 2
    image = sim04.artefact_image(labels, [2.0, 5.0])
    assert image[15, 15] == pytest.approx(2.0)  # interior keeps the amplitude
    assert np.sum(image) == pytest.approx(2.0 * 100 + 5.0 * 40)  # flux conserved


# IMG-RAD-07 METIS-3300: flux steps from ND filters x DIT (fixed BB aperture)
ND_TRANS = {"ND_OD3": 1e-3, "ND_OD4": 1e-4, "ND_OD5": 1e-5}
MINDIT = 0.04


def test_exposure_steps_are_linear():
    steps = sim07.exposure_steps(3.0, 15)
    assert len(steps) == 15 and steps[-1] == pytest.approx(3.0)
    assert np.allclose(np.diff(steps), 3.0 / 15)


def test_max_exposure_puts_peak_at_limit():
    # probe: peak 2305 ADU at T 1e-3, DIT 0.04 s
    peak_per_exposure = 2305.0 / (1e-3 * 0.04)
    e_max = sim07.max_exposure(2305.0, 1e-3, 0.04, 20000.0, 0.03)
    assert peak_per_exposure * e_max == pytest.approx(20000.0 / 1.03)
    with pytest.raises(ValueError):
        sim07.max_exposure(0.0, 1e-3, 0.04, 20000.0, 0.03)


def test_choose_nd_and_dit():
    # long enough with the least attenuating ND
    assert sim07.choose_nd_and_dit(1e-4, ND_TRANS, MINDIT) == (
        "ND_OD3",
        pytest.approx(0.1),
    )
    # OD3 would need DIT 0.02 s < mindit -> OD4 at 0.2 s
    assert sim07.choose_nd_and_dit(2e-5, ND_TRANS, MINDIT) == (
        "ND_OD4",
        pytest.approx(0.2),
    )
    # too short even with OD5
    with pytest.raises(ValueError):
        sim07.choose_nd_and_dit(1e-7, ND_TRANS, MINDIT)


def test_metis_3300_steps_legal_and_unsaturated():
    # measured: BB open, ND_OD3, DIT 0.04 s -> raw peak ~2305 ADU; saturation 25000
    saturation = 25000.0
    peak_probe, t_probe, dit_probe = 2305.0, 1e-3, 0.04
    max_raw = sim_common.MAX_RAW_FRAC * saturation
    e_max = sim07.max_exposure(peak_probe, t_probe, dit_probe, max_raw, 0.03)
    peak_per_exposure = peak_probe / (t_probe * dit_probe)
    peaks = []
    for exposure in sim07.exposure_steps(e_max, 15):
        name, dit = sim07.choose_nd_and_dit(exposure, ND_TRANS, MINDIT)
        assert dit >= MINDIT
        assert ND_TRANS[name] * dit == pytest.approx(exposure)
        peaks.append(peak_per_exposure * exposure * 1.01 * 1.01)  # fail-case injection
    assert max(peaks) <= max_raw
    assert np.allclose(np.diff(peaks), peaks[0])  # smooth (linear) progression


# IMG-RAD-07 METIS-3291: RSRF


def test_rsrf_error_pattern_mean_zero_max_one():
    lam_eval = np.linspace(2.9, 4.2, 500)
    pattern = sim07.rsrf_error_pattern(lam_eval, lam_eval)
    assert np.mean(pattern) == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(pattern)) == pytest.approx(1.0)
    # clipped (constant) outside the evaluated range
    outside = sim07.rsrf_error_pattern(np.array([2.0, 2.9, 4.2, 5.0]), lam_eval)
    assert outside[0] == pytest.approx(outside[1])
    assert outside[3] == pytest.approx(outside[2])


@pytest.mark.parametrize("rsrf_error", [0.01, 0.06])
def test_metis_3291_injection_is_measured_rsrf_error(rsrf_error):
    # as the SIM: raw = frame + a * P(lambda) * (frame - dark), measured from
    # raw - dark as max |rsrf / RSRF_REF - 1| over the evaluated rows
    ny, nx = 300, 40
    lam_map = np.repeat(np.linspace(2.8, 4.3, ny)[:, None], nx, axis=1)
    dark = np.full((ny, nx), 100.0)
    signal = np.zeros((ny, nx))
    signal[:, 15:25] = 1000.0 * (1.0 + 0.3 * np.sin(lam_map[:, 15:25]))
    frame = dark + signal

    spec = rsrf_common.slit_spectrum(signal, lam_map, 2.85, 4.25)
    rows = spec.in_range
    evaluate = rows & (spec.lam_rows > 2.9) & (spec.lam_rows < 4.2)
    s_perfect = np.linspace(1.0, 2.0, ny) * 1e4
    alpha = np.full(ny, 0.7)
    rsrf_ref = np.full(ny, np.nan)
    rsrf_ref[rows] = rsrf_common.rsrf(spec.spectrum[rows], s_perfect[rows], alpha[rows])

    lam_eval = spec.lam_rows[evaluate]
    raw = frame + rsrf_error * sim07.rsrf_error_pattern(lam_map, lam_eval) * signal
    s_case = (raw - dark)[:, spec.slit_cols].sum(axis=1)
    rsrf_case = np.full(ny, np.nan)
    rsrf_case[rows] = rsrf_common.rsrf(s_case[rows], s_perfect[rows], alpha[rows])
    assert sim07.rsrf_deviation(rsrf_case, rsrf_ref, evaluate) == pytest.approx(
        rsrf_error, rel=1e-9
    )


def test_alpha_fcn_integral_fraction():
    filt_lam = np.linspace(2.5, 4.5, 2001)
    ripple = 1.0 + 0.03 * np.sin(40.0 * filt_lam)
    lam = np.linspace(3.0, 4.0, 200)
    s_perfect = np.exp(-lam)
    alpha_fcn, _ = rsrf_common.make_alpha_fcn(filt_lam, ripple, lam, s_perfect, 0.7)
    assert np.sum(s_perfect * alpha_fcn(lam)) == pytest.approx(0.7 * np.sum(s_perfect))


def test_scale_to_integral():
    s_perfect, norm = rsrf_common.scale_to_integral(
        np.array([1.0, 2.0]), np.array([3.0, 3.0]), 2.0
    )
    assert np.sum(s_perfect) == pytest.approx(12.0) and norm == pytest.approx(4.0)


# IMG-RAD-09: point-source noise of the background (aperture sums)


def test_aperture_radius_px():
    # lambda/D for 3.82 um on 39.146 m is ~20.1 mas, i.e. ~3.68 px at 5.47 mas/px
    radius = nom.aperture_radius_px(3.82e-6, 39.146, 5.47, 1.0)
    assert radius == pytest.approx(3.68, abs=0.01)


def test_aperture_noise_of_white_noise():
    # the sum of N independent pixels of sigma s has noise s * sqrt(N)
    rng = np.random.default_rng(1)
    frame = rng.normal(0.0, 2.0, (600, 600))
    mask = np.ones(frame.shape, bool)
    _, n_pix = nom.aperture_sums(frame, mask, 4.0, 12.0)
    noise, n_ap = nom.aperture_noise(frame, mask, 4.0, 12.0)
    assert n_ap > 1000
    assert noise == pytest.approx(2.0 * np.sqrt(n_pix), rel=0.05)


def test_rad_09_injection_scales_noise_to_injected_level():
    # as the SIM: raw = B + factor x (A - B) with factor = injected / natural, so the
    # aperture noise of raw - B (in flux units) is the injected level
    rng = np.random.default_rng(2)
    a = 1000.0 + rng.normal(0.0, 3.0, (400, 400))
    b = 1000.0 + rng.normal(0.0, 3.0, (400, 400))
    mask = np.ones(a.shape, bool)
    dit, calib = 0.3, 2.0
    natural = nom.noise_to_flux(nom.aperture_noise(a - b, mask, 3.7, 11.0)[0], dit, calib)
    injected = 1.7 * natural
    raw = b + injected / natural * (a - b)
    measured = nom.noise_to_flux(nom.aperture_noise(raw - b, mask, 3.7, 11.0)[0], dit, calib)
    assert measured == pytest.approx(injected, rel=1e-9)


# ---------------------------------------------------------------- METIS-3291 L/M/N


def test_saturation_of_obs_mode_override():
    observing = {
        "saturation_adu": {"img_lm": 25000, "img_n": 13930},
        "saturation_adu_by_obs_mode": {"wcu_lss_n": 12857},
    }
    assert sim_common.saturation_of(observing, "img_n", "wcu_lss_n") == 12857
    assert sim_common.saturation_of(observing, "img_n", "wcu_img_n") == 13930
    assert sim_common.saturation_of(observing, "img_lm") == 25000
    assert sim_common.saturation_of({}, "img_lm", "wcu_lss_l") is None
    # an instrument set-up's own saturation_adu (non-default readout mode) wins
    inst = {"obs_mode": "wcu_lss_n", "saturation_adu": 13930}
    assert sim_common.saturation_of(observing, "img_n", "wcu_lss_n", inst) == 13930
    assert sim_common.saturation_of(observing, "img_n", "wcu_lss_n", {}) == 12857


@pytest.mark.parametrize(
    "obs_mode, obs_filter",
    [("wcu_lss_l", "L_spec"), ("wcu_lss_m", "M_spec"), ("wcu_lss_n", "N_spec")],
)
def test_lss_filter_ripple_and_alpha(obs_mode, obs_filter):
    observing = load_observing_config(str(_ROOT) + "/")
    if not Path(sim_common.IRDB_DIR).is_dir():
        pytest.skip("no IRDB")
    det_key = sim_common.detector_key(obs_mode)
    filter_file = rsrf_common.filter_file_of(
        observing, det_key, obs_filter, sim_common.IRDB_DIR
    )
    assert filter_file.is_file()
    assert sim_common.saturation_of(observing, det_key, obs_mode) is not None
    filt_lam, ripple, in_band = rsrf_common.filter_ripple(filter_file, 0.005, 0.1, 0.9)
    assert in_band.sum() > 100
    assert np.all(ripple[~in_band] == 1.0)
    lam = filt_lam[in_band][::10]
    s_perfect = np.ones_like(lam)
    alpha_fcn, _ = rsrf_common.make_alpha_fcn(filt_lam, ripple, lam, s_perfect, 0.7)
    assert np.sum(s_perfect * alpha_fcn(lam)) == pytest.approx(0.7 * lam.size)


# ---------------------------------------------------------------- IMG-OPT-05 METIS-5422


def test_pupil_image_area_range_and_subpixel_centroid():
    shape, diameter = (300, 300), 200.0
    centre = np.array([149.5, 149.5])
    disk = sim_opt05.pupil_image(shape, centre, diameter)
    assert disk.min() >= 0.0 and disk.max() <= 1.0
    assert disk.sum() == pytest.approx(np.pi * (diameter / 2) ** 2, rel=1e-3)
    yy, xx = np.indices(shape)
    for shift in (np.array([0.03, -0.02]), np.array([0.2, 0.07])):
        moved = sim_opt05.pupil_image(shape, centre + shift, diameter)
        centroid = np.array(
            [(xx * moved).sum() / moved.sum(), (yy * moved).sum() / moved.sum()]
        )
        # the centroid follows the shift to ~0.1% of the shift (not just ~1e-3 px)
        np.testing.assert_allclose(centroid - centre, shift, rtol=0.01, atol=1e-4)


def test_jitter_track_rms_exact_and_zero_mean():
    rng = np.random.default_rng(1)
    dx, dy = sim_opt05.jitter_track(10, 0.05, rng)
    assert dx.shape == dy.shape == (10,)
    assert abs(dx.mean()) < 1e-12 and abs(dy.mean()) < 1e-12
    assert sim_opt05.track_rms(dx, dy) == pytest.approx(0.05, rel=1e-12)


def test_frame_times_and_label():
    times = sim_opt05.frame_times(3600, 10)
    assert times[0] == 0.0 and times[-1] == pytest.approx(3600.0)
    np.testing.assert_allclose(np.diff(times), 400.0)
    assert sim_opt05.timescale_label(10) == "10s"
    assert sim_opt05.timescale_label(3600.0) == "3600s"


def test_nd_filter_transmission():
    assert config_common.nd_filter_transmission(None) == 1.0
    assert config_common.nd_filter_transmission("None") == 1.0
    assert config_common.nd_filter_transmission("open") == 1.0
    assert np.isclose(config_common.nd_filter_transmission("ND_OD2"), 1e-2)
    assert np.isclose(config_common.nd_filter_transmission("ND-1.4"), 10**-1.4)
    with pytest.raises(ValueError):
        config_common.nd_filter_transmission("Lp")


def test_flux_calibration_pinned_to_common_config():
    """The flux <-> ADU conversions live only in the common observing config."""
    observing = load_observing_config(
        str(_ROOT) + "/",
        "config/config_file_IMG_04_stray_light_observing.yaml",
        "config/config_file_IMG_RAD_09_nominal_background_observing.yaml",
    )
    cal = config_common.flux_calibration(observing)
    assert cal["is_placeholder"] is True
    assert set(cal["adu_per_s_per_jy"]) == {"img_lm", "img_n"}
    # IMG-OPT-04's former 1e8 counts/Jy at its LM frames' DIT
    counts = config_common.counts_per_jy(observing, "img_lm", 0.04329, "None")
    assert np.isclose(counts, 1e8, rtol=1e-3)
    # with an ND filter
    assert np.isclose(
        config_common.counts_per_jy(observing, "img_lm", 0.04329, "ND_OD2"),
        counts / 100,
    )
    # no test-specific config redefines them
    for path in (_ROOT / "config").glob("config_file_*.yaml"):
        if path.name == "config_file_common_observing_params.yaml":
            continue
        text = path.read_text(encoding="utf-8")
        for key in ("flux_calibration:", "jy_to_counts:", "flux_per_adu_per_s:"):
            assert key not in text, (path.name, key)
    # IMG-RAD-09 gets the common calibration merged into its parameters
    rad09 = nom.analysis_config(observing)
    assert rad09["flux_per_adu_per_s"] == cal["flux_per_adu_per_s"]
    assert rad09["flux_calibration_is_placeholder"] is True


def test_rad08_segment_slope():
    """IMG-RAD-08: segment_slope of f_nu ~ lambda**1.05 is 1.05."""
    import astropy.units as u  # pylint: disable=import-outside-toplevel
    from synphot import Empirical1D, SourceSpectrum  # noqa: E501  # pylint: disable=import-outside-toplevel
    from synphot import units as su  # pylint: disable=import-outside-toplevel

    wave = np.linspace(2.5, 5.0, 2001) * u.um
    fnu = (wave.value / 3.82) ** 1.05 * u.Jy
    spec = SourceSpectrum(
        Empirical1D, points=wave, lookup_table=su.convert_flux(wave, fnu, su.PHOTLAM)
    )
    alpha = sim_rad08.segment_slope(spec, 3.29e-6, 4.06e-6)
    assert np.isclose(alpha, 1.05, rtol=1e-3)


def test_rad08_tilt_injection_is_measured_slope_rel_diff():
    """
    IMG-RAD-08: the flat's per-filter tilt factor (lambda_c / ref)**(rel x alpha),
    measured as the ANALYSIS does (fit_log_slope of point and flat rates,
    slope_rel_diff), gives back the injected slope_rel_diff.
    """
    from modules import backbone_img_rad_08_point as rad08  # noqa: E501  # pylint: disable=import-outside-toplevel

    lam = np.array([3.29e-6, 3.82e-6, 4.06e-6])  # short-L, Lp, Br_alpha
    ref, alpha = 3.82e-6, 1.05
    # instrumental rates: arbitrary response x the intrinsic slope
    response = np.array([0.7, 1.0, 0.85])
    point = response * (lam / ref) ** alpha * 1e4
    assert np.isclose(sim_rad08.tilt_factor(ref, ref, 0.3), 1.0)
    for rel_diff in (0.01, 0.10):
        factors = [sim_rad08.tilt_factor(x, ref, rel_diff * alpha) for x in lam]
        flat = 37.0 * point * np.array(factors)
        fit_p = rad08.fit_log_slope(lam, point, point * 1e-4)
        fit_e = rad08.fit_log_slope(lam, flat, flat * 1e-4)
        value, sig = rad08.slope_rel_diff(
            fit_p["slope"], fit_p["slope_err"], fit_e["slope"], fit_e["slope_err"], alpha
        )
        assert np.isclose(value, rel_diff, rtol=1e-6)
        assert 0 < sig < 0.01


def test_lss_rad_12_bb_aperture_masks_and_table_steps():
    with open(
        _ROOT / "config" / "config_file_LSS_RAD_12_filter_transmission_SIM.yaml",
        encoding="utf-8",
    ) as file:
        scenario = yaml.safe_load(file)
    req = scenario["requirements"]["FILTER-FRAMES"]
    assert sim_lss12.bb_aperture_of(req, None) == ("OPEN", 1.0)
    mask, aperture = sim_lss12.bb_aperture_of(req, "MASK06")
    assert mask == "MASK06" and 0.0 < aperture < 1.0
    with pytest.raises(ValueError):
        sim_lss12.bb_aperture_of(req, "MASK99")
    # Table 1-4: steps 1-15 on each detector (LM: L then M grism), 16-30 imaging
    inst = scenario["instruments"]
    lm = [e["step"] for e in inst["L"]["steps"] + inst["M"]["steps"]]
    assert lm == list(range(1, 16))
    assert [e["step"] for e in inst["N"]["steps"]] == list(range(1, 16))
    img = sorted(
        inst[name]["step"] for name in scenario["requirements"]["FOV-FRAMES"]["instruments"]
    )
    assert img == list(range(16, 31))


@pytest.mark.parametrize("r_inj", [150.0, 250.0])
def test_lss_opt_10_injection_is_the_measured_resolving_power(r_inj):
    # LSS-OPT-10: broaden_lines widens the lines to the injected R in the quantity
    # measure_frame_lines measures (FWHM of the box*Gaussian fit, lambda / (R x
    # dispersion)), conserving flux
    from modules import backbone_lss_opt_10_resolving_power as res

    cfg = {
        "slit_frac": 0.3,
        "smooth_px": 5,
        "edge_trim_px": 3,
        "n_segments": 1,
        "detect_nsigma": 10,
        "min_sep_px": 40,
        "line_half_window_px": 40,
        "n_boot": 5,
    }
    ny, nx = 500, 120
    rng = np.random.default_rng(3)
    lam_map = np.repeat((4.0 + 1e-3 * np.arange(ny))[:, None], nx, axis=1)
    line = res.line_model(np.arange(ny), 5000.0, 150, 5.0, 1.2, 0.0)
    line += res.line_model(np.arange(ny), 5000.0, 350, 5.0, 1.2, 0.0)
    frame = rng.normal(0.0, 0.5, (ny, nx))
    frame[:, 20:100] += line[:, None]
    nominal, _ = res.measure_frame_lines(frame, lam_map, cfg, 1e6, 1)
    broadened, info = res.broaden_lines(frame, nominal, r_inj)
    assert all(d["R_nominal"] > r_inj for d in info)
    assert broadened[:, 20:100].sum() == pytest.approx(frame[:, 20:100].sum(), 1e-3)
    measured, _ = res.measure_frame_lines(broadened, lam_map, cfg, 1e6, 1)
    assert [d["R"] for d in measured] == pytest.approx([r_inj, r_inj], rel=0.02)


def test_lss_in_band_lasers():
    class _Wcu:  # pylint: disable=too-few-public-methods
        meta = {
            "laser_l_wave": 3.39,
            "laser_m_wave": 5.26,
            "laser_n_wave": [8.0, 9.0],
            "laser_t_wave": [3.0, 4.19, 4.7],
        }

    from modules import lss_common

    lines = lss_common.in_band_lasers({"wcu_source": _Wcu()}, 2.9, 4.2, 0.02)
    assert lines == [3.0, 3.39]


@pytest.mark.parametrize("inj", [0.1, 0.3])
def test_lss_opt_09_injection_is_the_measured_error(inj):
    # LSS-OPT-09: shift_rows by shift_for_error moves the lines so that the largest
    # |line shift| / FWHM (the error METIS-1360 measures, for a solution from the
    # unshifted frame) is the injected number of resolution elements
    from modules import backbone_lss_opt_09_wavelength_calibration as wav
    from modules import backbone_lss_opt_10_resolving_power as res

    cfg = {
        "slit_frac": 0.3,
        "smooth_px": 5,
        "edge_trim_px": 3,
        "n_segments": 1,
        "detect_nsigma": 10,
        "min_sep_px": 40,
        "line_half_window_px": 30,
        "n_boot": 5,
    }
    ny, nx = 500, 120
    lam_map = np.repeat((4.0 + 1e-3 * np.arange(ny))[:, None], nx, axis=1)
    frame = np.random.default_rng(4).normal(0.0, 0.05, (ny, nx))
    for row, width in ((150, 5.0), (350, 8.0)):  # two line widths
        frame[:, 20:100] += res.line_model(np.arange(ny), 5000.0, row, width, 1.2, 0.0)[
            :, None
        ]
    before, _ = res.measure_frame_lines(frame, lam_map, cfg, 1e6, 1)
    shift = wav.shift_for_error([d["fwhm_px"] for d in before], inj)
    after, _ = res.measure_frame_lines(wav.shift_rows(frame, shift), lam_map, cfg, 1e6, 1)
    errors = [(a["center"] - b["center"]) / b["fwhm_px"] for a, b in zip(after, before)]
    assert max(abs(e) for e in errors) == pytest.approx(inj, rel=0.01)


def test_lss_opt_09_scenario_covers_every_slit_once():
    with open(
        _ROOT / "config" / "config_file_LSS_OPT_09_wavelength_calibration_SIM.yaml",
        encoding="utf-8",
    ) as file:
        scenario = yaml.safe_load(file)
    reqs = scenario["requirements"]
    listed = reqs["METIS-1360"]["instruments"] + reqs["ALL-SLITS"]["instruments"]
    assert sorted(listed) == sorted(scenario["instruments"])  # each set-up once
    slits = {"A-19_0", "B-28_6", "C-38_1", "D-57_1", "E-114_2"}
    for band in ("L", "M", "N"):
        got = {
            inst["properties"]["!OBS.slit"]
            for inst in scenario["instruments"].values()
            if inst["band"] == band
        }
        assert got == slits, band


@pytest.mark.parametrize("inj", [0.01, 0.08])
def test_img_opt_08_injection_is_the_measured_residual(inj):
    # IMG-OPT-08: displacement_per_row + shift_along_slit move the laser spots so that
    # the residual from the nominal ADC displacement (mean removed) has rms / span =
    # the injected residual_rms_frac, as metis_2757_check measures it
    from modules import backbone_img_opt_08_adc_chromatic as adc

    cfg = {
        "smooth_px": 3,
        "col_half_window_px": 10,
        "row_half_window_px": 8,
        "detect_nsigma": 10,
        "min_sep_px": 50,
        "match_tol_um": 0.01,
    }
    ny, nx, x0 = 500, 60, 30.2
    rows = (60, 160, 260, 360, 460)
    lam_rows = 3.0 + 2e-3 * np.arange(ny)
    lams = [float(lam_rows[r]) for r in rows]
    d_nom = [-0.7, -0.3, 0.0, 0.25, 0.45]
    yy, xx = np.mgrid[0:ny, 0:nx]
    frame = sum(
        1e4 * np.exp(-0.5 * (((xx - x0) / 1.7) ** 2 + ((yy - r) / 1.7) ** 2))
        for r in rows
    )
    span = float(np.ptp(d_nom))
    shift = adc.displacement_per_row(lam_rows, lams, d_nom, inj, span, lams)
    lam_map = np.repeat(lam_rows[:, None], nx, axis=1)
    before = adc.measure_frame_spots(frame, lam_map, cfg, 1e6, 1)
    after = adc.measure_frame_spots(
        adc.shift_along_slit(frame, shift), lam_map, cfg, 1e6, 1
    )
    d_meas = [a["x"] - b["x"] for a, b in zip(after, before)]
    measured = adc.residual_metric(d_meas, d_nom, span)[0]
    assert measured == pytest.approx(inj, abs=1e-3)


def test_img_opt_08_scenario_adc_out_baseline_per_band():
    with open(
        _ROOT / "config" / "config_file_IMG_OPT_08_adc_chromatic_SIM.yaml",
        encoding="utf-8",
    ) as file:
        scenario = yaml.safe_load(file)
    inst = scenario["instruments"]
    reqs = scenario["requirements"]
    for name in reqs["ADC-OUT"]["instruments"]:
        assert inst[name]["adc_key"] == "adc_out"
        assert inst[name]["properties"]["!OBS.adc"] is False
    for name in reqs["METIS-2757"]["instruments"]:
        assert inst[name]["adc_key"] in ("adc_zd25", "adc_zd41")
        assert inst[name]["properties"]["!OBS.adc"] == "const_90"
    bands_out = {inst[n]["band"] for n in reqs["ADC-OUT"]["instruments"]}
    bands_adc = {inst[n]["band"] for n in reqs["METIS-2757"]["instruments"]}
    assert bands_out == bands_adc == {"L", "M"}

"""
Unit tests for the IMG-RAD-11 analysis (modules/backbone_img_rad_11_bckgrd.py) and the
chop pattern / tilt injection of its SIM, on synthetic arrays.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "main_scripts", _ROOT / "misc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import IMG_RAD_11_background_systematics_w_chopper_SIM as sim11  # noqa: E402
from modules import analysis_common  # noqa: E402
from modules import backbone_img_rad_11_bckgrd as chop  # noqa: E402

PIXEL_SCALE_MAS = 5.47
SHAPE = (1024, 1024)
LEVEL = 1000.0


def _frame(rng, psf_xy=None, noise=3.0, amp=3000.0):
    yy, xx = np.indices(SHAPE)
    frame = LEVEL + rng.normal(0.0, noise, SHAPE)
    if psf_xy is not None:
        x0, y0 = psf_xy
        frame += amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 2.0**2))
    frame[:4], frame[-4:], frame[:, :4], frame[:, -4:] = 0, 0, 0, 0  # ref. pixels
    return frame


def test_chop_positions_square():
    pos = sim11.chop_positions(5.0)
    throws, _, amps, _ = chop.throws_and_amplitudes(pos, np.zeros_like(pos))
    assert throws == pytest.approx([5.0] * 4)
    assert amps == pytest.approx([5.0 / np.sqrt(2.0)] * 4)


@pytest.mark.parametrize("side, expected", [(5.5, "PASS"), (5.0, "PASS"), (4.0, "FAIL")])
def test_throw_from_pm_psfs(side, expected):
    rng = np.random.default_rng(1)
    centre = np.array(SHAPE[::-1]) / 2.0
    pix = sim11.chop_positions(side) / (PIXEL_SCALE_MAS / 1000.0) + centre
    frames = [_frame(rng, p) for p in pix]
    mask = chop.active_region(frames[0])
    estimates = [[] for _ in frames]
    for i, j in chop.chop_pairs(len(frames)):
        pos, pos_sig, neg, neg_sig = chop.pm_psf_positions(frames[i] - frames[j], mask)
        estimates[i].append((pos, pos_sig))
        estimates[j].append((neg, neg_sig))
        assert pos == pytest.approx(pix[i], abs=0.05)
        assert neg == pytest.approx(pix[j], abs=0.05)
    positions = np.array([np.mean([e[0] for e in est], axis=0) for est in estimates])
    sigmas = np.array([np.mean([e[1] for e in est], axis=0) for est in estimates])
    throws, throw_sig, _, _ = chop.throws_and_amplitudes(positions, sigmas)
    throw = throws.min() * PIXEL_SCALE_MAS / 1000.0
    assert throw == pytest.approx(side, abs=0.002)
    sig = throw_sig[np.argmin(throws)] * PIXEL_SCALE_MAS / 1000.0
    assert analysis_common.verdict_with_noise(-throw, sig, -4.9, 3) == expected


def test_tilt_injection_is_measured_residual():
    rng = np.random.default_rng(2)
    f1, f2 = _frame(rng, noise=1.0), _frame(rng, noise=1.0)
    mask = chop.active_region(f1)
    level = chop.background_level(f1, mask)
    tilt, amplitude = chop.tilt_for_residual(SHAPE, mask, 128, level, 3e-3)
    assert amplitude > 0
    frac, sig, _ = chop.block_residual(f1 - (f2 + tilt), mask, 128, level)
    assert frac == pytest.approx(3e-3, rel=0.02)
    assert analysis_common.verdict_with_noise(frac, sig, 1e-3, 3) == "FAIL"


def test_identical_backgrounds_give_no_residual():
    rng = np.random.default_rng(3)
    f1, f2 = _frame(rng), _frame(rng)
    mask = chop.active_region(f1)
    level = chop.background_level(f1, mask)
    frac, sig, _ = chop.block_residual(f1 - f2, mask, 128, level)
    assert frac < 4 * sig  # consistent with no residual (max over blocks)
    assert analysis_common.verdict_with_noise(frac, sig, 1e-3, 3) == "PASS"

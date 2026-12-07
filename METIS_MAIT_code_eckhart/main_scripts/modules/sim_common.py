"""
Machinery shared by the SIM scripts: ScopeSim set-up, the WCU OpticalTrain, darks and
readouts, and the requirement scenarios (limits, cases on either side of them, and the
FITS files with the requirement and the injected truth in the header).

A scenario config (config/config_file_<test>_SIM.yaml) has
- instruments: filter -> WCU / instrument set-up (obs_filter, fp_mask, pp_mask,
  psf_kernel, nd_filter, obs_mode, dit, ndit, intrapixel_capacitance); or a single
  'instrument:' block (as for IMG-RAD-07)
- requirements: requirement key -> {simulate, description, limit, cases, ...}, where
  - limit: quantity -> {value, pass_if ('<=', '>=' or 'in' with value [lo, hi]), unit}
  - cases: case filter -> {inject: {quantity: injected value}}; a 'pass' and a 'fail'
    case are required, and must be on the right side of the limit
  - by_detector (optional): detector key ('img_lm', 'img_n') -> keys (e.g. limit,
    cases) overriding the ones above for instruments on that detector
  - instruments (optional): names of the instruments to simulate this requirement for
    (default: all)
  - detectors (optional): detector keys to simulate this requirement for (default: all)
Each SIM script maps requirement keys to simulator functions and calls run_scenario.

Integration: run_scenario shortens the configured DIT of each instrument, if needed, so
that the raw readout with the WCU black-body aperture fully open peaks at <=
MAX_RAW_FRAC of the detector saturation level (limit_dit_to_saturation), and every case
file gets the peak of its raw readout / saturation in the header (PEAKFRAC), with a
warning in the log if it is above MAX_RAW_FRAC.

Each case file is named <test prefix>_<requirement>_<instrument>_<case>[_...].fits,
where <instrument> is the instrument name (or the filter, for a single 'instrument:'),
and has a header-only primary HDU with the requirement cards (see requirement_cards),
then BCKGD_SUBTED (= RAW_READOUT - BACKGROUND), RAW_READOUT and BACKGROUND, as float32,
plus any extra extensions of the test.
"""

import copy
import logging
import os
import subprocess
import sys

import numpy as np
import scopesim as sim
import yaml
from astropy import units as u
from astropy.io import fits
from synphot import Empirical1D, SourceSpectrum

from .helpers import pipe_2_log, setup_logging
from .paths import irdb_dir

BB_TEMP = 1000 * u.K

# IRDB (METIS/, ELT/, Armazones/ packages) location, absolute; set in config/paths.yaml
IRDB_DIR = irdb_dir()

# obs_mode -> detector key used in the observing config (pixel_scales, saturation_adu)
DETECTOR_KEYS = {
    "wcu_img_lm": "img_lm",
    "wcu_img_n": "img_n",
    # long-slit modes read out on the imager detectors (same saturation levels)
    "wcu_lss_l": "img_lm",
    "wcu_lss_m": "img_lm",
    "wcu_lss_n": "img_n",
}

# simulated raw readouts must peak at <= this fraction of saturation; DITs are tuned to
# aim at TARGET_RAW_FRAC, which leaves room for noise and for injected signal
MAX_RAW_FRAC = 0.8
TARGET_RAW_FRAC = 0.7


def start_sim_logging(stem, log_subdir, log_stub, now):
    """Log file <stem>logs/<log_subdir>/log_<log_stub>_<timestamp>.txt."""
    log_dir = os.path.join(stem, "logs", log_subdir)
    log_file_name = os.path.join(
        log_dir, f"log_{log_stub}_{now.strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    )
    setup_logging(log_dir=log_dir, log_file_name=log_file_name, now=now)


def setup_scopesim():
    """Point ScopeSim at the local IRDB and log the versions of things."""
    logging.info("IRDB directory: %s", IRDB_DIR)
    if not os.path.isdir(os.path.join(IRDB_DIR, "METIS")):
        logging.warning(
            "No METIS package in %s; download the IRDB packages by uncommenting the "
            "sim.download_packages line in the SIM script's main()",
            IRDB_DIR,
        )
    sim.link_irdb(IRDB_DIR)
    # keep commented out: it re-extracts the packages over the IRDB on every run
    # sim.download_packages(["METIS", "ELT", "Armazones"])
    pipe_2_log(sim.bug_report, msg="ScopeSim bug report")


def detector_key(obs_mode):
    """Detector key ('img_lm' or 'img_n') of a WCU imaging obs_mode."""
    if obs_mode not in DETECTOR_KEYS:
        raise ValueError(f"No detector key for obs_mode {obs_mode!r}")
    return DETECTOR_KEYS[obs_mode]


def sanity_check_user_inputs(metis, obs_filter, fp_mask, pp_mask):
    """Exit if the filter/masks the OpticalTrain uses do not match the user inputs."""
    checks = (
        ("OBS filter", "!OBS.filter_name", obs_filter),
        ("WCU FP mask", "!WCU.current_fpmask", fp_mask),
        ("OBS PP mask", "!OBS.pupil_mask", pp_mask),
    )
    for label, key, user_value in checks:
        if metis.cmds.get(key) != user_value:
            logging.error(
                "! ------- %s: %s does not match user input: %s",
                label,
                metis.cmds.get(key),
                user_value,
            )
            sys.exit(1)
    logging.info("User filter inputs match instrument inputs")


def sim_version():
    """Short string of the ScopeSim, IRDB METIS and code versions (for SIMVER)."""
    parts = [f"ss{sim.__version__}"]
    try:
        pkgs_path = sim.rc.__config__["!SIM.file.local_packages_path"]
        with open(
            os.path.join(pkgs_path, "METIS", "version.yaml"), encoding="utf-8"
        ) as file:
            parts.append(f"irdb{yaml.safe_load(file)['version']}")
    except Exception:  # pylint: disable=broad-except
        parts.append("irdb?")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()
        parts.append(f"git{commit}")
    except Exception:  # pylint: disable=broad-except
        parts.append("git?")
    return " ".join(parts)[:68]


def passes_limit(value, spec):
    """True if value is on the passing side of one limit spec {value, pass_if}."""
    if spec["pass_if"] == "<=":
        return value <= float(spec["value"])
    if spec["pass_if"] == ">=":
        return value >= float(spec["value"])
    if spec["pass_if"] == "in":
        lo, hi = (float(v) for v in spec["value"])
        return lo <= value <= hi
    raise ValueError(f"Unknown pass_if: {spec['pass_if']!r}")


def expected_outcome(limit, inject):
    """
    'PASS' if every injected quantity is on the passing side of its limit, else 'FAIL'.

    INPUTS:
    - limit (dict): quantity -> {value, pass_if ('<=', '>=' or 'in'), ...}
    - inject (dict): quantity -> injected value
    """
    for quantity, spec in limit.items():
        if not passes_limit(float(inject[quantity]), spec):
            return "FAIL"
    return "PASS"


def check_cases(req_key, req_cfg):
    """
    Check the cases of a requirement: a 'pass' and a 'fail' case exist, every case
    injects every limited quantity, and the 'pass'/'fail' cases are on the right side
    of the limit. Exits otherwise.

    OUTPUTS:
    - dict: case name -> EXPECTED ('PASS' or 'FAIL')
    """
    limit = req_cfg["limit"]
    cases = req_cfg["cases"]
    if "pass" not in cases or "fail" not in cases:
        logging.error("%s: needs both a 'pass' and a 'fail' case", req_key)
        sys.exit(1)
    expected = {}
    for case, case_cfg in cases.items():
        missing = set(limit) - set(case_cfg["inject"])
        if missing:
            logging.error("%s case %s: no injected %s", req_key, case, sorted(missing))
            sys.exit(1)
        expected[case] = expected_outcome(limit, case_cfg["inject"])
        if case in ("pass", "fail") and expected[case] != case.upper():
            logging.error(
                "%s case %s: injected %s is %s, not %s, w.r.t. the limit %s",
                req_key,
                case,
                case_cfg["inject"],
                expected[case],
                case.upper(),
                limit,
            )
            sys.exit(1)
        logging.info(
            "%s case %s: inject %s -> expected %s",
            req_key,
            case,
            case_cfg["inject"],
            expected[case],
        )
    return expected


def resolve_for_detector(req_cfg, det_key):
    """
    Requirement config for one detector: a copy of req_cfg with the keys in
    req_cfg['by_detector'][det_key] (if any) overriding the top-level ones.
    """
    resolved = copy.deepcopy(req_cfg)
    overrides = resolved.pop("by_detector", {}) or {}
    resolved.update(overrides.get(det_key, {}))
    return resolved


def requirement_cards(req_key, req_cfg, case, inject, expected, simver):
    """FITS header cards with the requirement and the injected truth."""
    cards = [
        ("REQ_ID", req_cfg.get("req_id", req_key), "Requirement simulated"),
        ("CASE", case, "Case of the scenario"),
        ("EXPECTED", expected, "Expected outcome vs. requirement"),
        (
            "REQ_PLH",
            bool(req_cfg.get("limit_is_placeholder", False)),
            "Requirement limit is a placeholder",
        ),
        ("SIMVER", simver, "ScopeSim, IRDB, code versions"),
    ]
    limit = req_cfg["limit"]
    numbered = len(limit) > 1
    for i, (quantity, spec) in enumerate(limit.items(), start=1):
        n = str(i) if numbered else ""
        if isinstance(spec["value"], (list, tuple)):
            lim = ",".join(f"{float(v):g}" for v in spec["value"])
        else:
            lim = float(spec["value"])
        cards += [
            (f"REQ_QTY{n}", quantity, f"Quantity ({spec.get('unit', '')})"),
            (f"REQ_LIM{n}", lim, "Requirement limit"),
            (f"PASS_IF{n}", spec["pass_if"], "Pass if measured <op> REQ_LIM"),
            (f"INJ_VAL{n}", float(inject[quantity]), "Injected value"),
        ]
    return cards


def psf_kernel_of(instrument):
    """
    ScopeSim PSF kernel (METIS_psfs/PSF_<kernel>.fits): the configured psf_kernel, else
    <pp_mask>_WCU (only the PPS masks have _WCU kernels, without the ELT spiders).
    """
    return instrument.get("psf_kernel") or instrument["pp_mask"] + "_WCU"


def build_optical_train(instrument):
    """
    ScopeSim OpticalTrain for one WCU set-up (pupil mask and matching PSF kernel set,
    IPC on or off).
    """
    properties = {
        "!OBS.filter_name": instrument["obs_filter"],
        "!WCU.current_fpmask": instrument["fp_mask"],
        "!OBS.pupil_mask": instrument["pp_mask"],
        "!SIM.psf.interp_order": 1,
    }
    if instrument.get("nd_filter") is not None:
        properties["!OBS.nd_filter_name"] = instrument["nd_filter"]
    # extra ScopeSim settings of the set-up (e.g. "!OBS.slit", "!OBS.adc",
    # "!OBS.detector_readout_mode"), overriding the mode's defaults
    properties.update(instrument.get("properties") or {})
    cmd = sim.UserCommands(
        use_instrument="METIS",
        set_modes=[instrument["obs_mode"]],
        properties=properties,
    )
    metis = sim.OpticalTrain(cmd)

    # WCU temperatures (bb_temp, is_temp, wcu_temp [K]), if set (default: the IRDB's
    # metis_wcu_config.yaml)
    if instrument.get("wcu_temperatures"):
        metis["wcu_source"].set_temperature(**instrument["wcu_temperatures"])
        logging.info("WCU temperatures: %s K", instrument["wcu_temperatures"])

    # WCU lamp ('bb' (default), 'laser' or 'off') and the tunable laser's lines, if set
    if instrument.get("wcu_lamp") or instrument.get("tunable_laser_um") is not None:
        set_wcu_lamp(
            metis,
            instrument.get("wcu_lamp") or "bb",
            instrument.get("tunable_laser_um"),
        )

    if not instrument.get("intrapixel_capacitance", True):
        metis["ipc"].include = False
        logging.info("Turning off inter-pixel capacitance")
    else:
        logging.info("Using default inter-pixel capacitance")

    # Set the pupil mask (transmission) and the matching PSF kernel (ScopeSim doesn't
    # link the two)
    psf_kernel = psf_kernel_of(instrument)
    metis["pupil_masks"].change_mask(instrument["pp_mask"])
    metis["psf"].update(pupil_mask=psf_kernel)
    logging.info("WCU PP mask: %s; PSF kernel: %s", instrument["pp_mask"], psf_kernel)

    pipe_2_log(
        lambda m=metis: m.effects.pprint_all(),
        msg="Optical train effects (initial)",
    )
    sanity_check_user_inputs(
        metis,
        obs_filter=instrument["obs_filter"],
        fp_mask=instrument["fp_mask"],
        pp_mask=instrument["pp_mask"],
    )
    return metis


def set_wcu_lamp(metis, lamp, tunable_laser_um=None):
    """
    Switch the WCU lamp ('bb', 'laser' or 'off'; metis_wcu_config.yaml) and, if
    tunable_laser_um is given, set the tunable laser's line(s) [um] first (an empty
    list moves it out of every band: ScopeSim's dummy 0.001 um). The 'laser' lamp is
    all WCU lasers at once (fixed L 3.39 um, M 5.26 um, the N-band lasers and the
    tunable one); which lines are seen depends on the band. ScopeSim 0.11.2 has no
    WCUSource.tune_laser, so the lines are then set in the effect's meta (as
    tune_laser does, without its 1-30 um validation).
    """
    wcu = metis["wcu_source"]
    if tunable_laser_um is not None:
        waves = [float(w) for w in np.atleast_1d(tunable_laser_um)] or [0.001]
        if hasattr(wcu, "tune_laser"):
            wcu.tune_laser(waves, force=True)
        else:
            wcu.meta["laser_t_wave"] = waves
        logging.info("WCU tunable laser: %s um", waves)
    wcu.set_lamp(lamp)  # recomputes the lamp and FP-mask emission
    logging.info("WCU lamp: %s", lamp)


def set_fpmask_shift(metis, shift_xy_arcsec):
    """Shift the WCU focal-plane mask to (x, y) arcsec (absolute position)."""
    metis["wcu_source"].set_fpmask(shift=np.asarray(shift_xy_arcsec), angle=0.0)
    logging.info("WCU FP mask shifted to (x, y) = %s arcsec", shift_xy_arcsec)


def readout_frame(metis, bb_aperture, instrument, source=None):
    """
    Observe with the WCU black-body aperture at bb_aperture; read out one frame. If a
    ScopeSim Source is given, it is observed too (in WCU modes on top of the WCU
    background sources, and through the WCU source's transmission curve).
    """
    metis["wcu_source"].set_bb_aperture(value=float(bb_aperture))
    metis.observe(source)
    hdul = metis.readout(ndit=instrument["ndit"], dit=instrument["dit"], reset=False)[0]
    logging.info(
        "Read out frame%s: BB aperture %.4f, DIT %s s, NDIT %s, median %.4g, max %.4g "
        "counts",
        " (with a Source)" if source is not None else "",
        bb_aperture,
        instrument["dit"],
        instrument["ndit"],
        float(np.median(hdul[1].data)),
        float(np.max(hdul[1].data)),
    )
    return hdul[1].data.astype(float), hdul[0].header


def wcu_bb_spectrum(metis, bb_aperture=1.0):
    """
    Snapshot of the WCU source emission (the spectrum the WCU gives the FP-mask holes,
    i.e. the pinhole: black body through the integrating sphere, incl. its own
    emission; surface brightness in PHOTLAM per arcsec2) at black-body aperture
    bb_aperture, as a fixed SourceSpectrum on the emission's wavelength grid (the
    live one changes with the aperture). The aperture is left at bb_aperture.

    OUTPUTS:
    - synphot.SourceSpectrum
    """
    wcu = metis["wcu_source"]
    wcu.set_bb_aperture(value=float(bb_aperture))
    emission = wcu.emission
    wave = emission.waveset
    return SourceSpectrum(Empirical1D, points=wave, lookup_table=emission(wave))


def set_nd_filter(metis, filter):
    """Put ND filter `filter` (one of the ND wheel's, e.g. 'ND_OD3') in the beam."""
    metis["nd_filter_wheel"].change_filter(filter)
    logging.info("ND filter: %s", filter)


def nd_transmission(metis, filter):
    """
    Transmission of ND filter `filter` of the ND wheel: the plateau of its (grey) curve.

    Raises ValueError if the curve is not grey (nonzero values differing by > 1%).
    """
    trans = np.asarray(metis["nd_filter_wheel"].filters[filter].table["transmission"])
    plateau = trans[trans > 0]
    if plateau.size == 0 or np.max(plateau) > 1.01 * np.min(plateau):
        raise ValueError(f"ND filter {filter} is not grey: transmissions {plateau}")
    return float(np.median(plateau))


def detector_mindit(metis):
    """Minimum DIT (s) of the detector readout mode (!DET.mindit)."""
    return float(metis.cmds["!DET.mindit"])


def take_darks(metis, instrument):
    """
    Two independent darks (black-body aperture closed): dark_1 to extract the signal
    from the illuminated frames, dark_2 to write out as BACKGROUND.
    """
    dark_1, _ = readout_frame(metis, 0.0, instrument)
    dark_2, _ = readout_frame(metis, 0.0, instrument)
    logging.info(
        "Std of dark_2 - dark_1: %.4g counts%s",
        float(np.std(dark_2 - dark_1)),
        "" if np.std(dark_2 - dark_1) > 0 else " -- NOT INDEPENDENT READOUTS!",
    )
    return dark_1, dark_2


def limit_dit_to_saturation(  # noqa: E501  # pylint: disable=too-many-arguments,too-many-positional-arguments
    metis,
    instrument,
    saturation_adu,
    max_frac=MAX_RAW_FRAC,
    target_frac=TARGET_RAW_FRAC,
    max_iter=6,
    readout_fn=readout_frame,
    trial_ndit=1,
):
    """
    Shorten the DIT, if needed, so that the peak of the raw readout (aperture fully
    open) is <= max_frac * saturation_adu. Never lengthens it.

    Each trial takes a dark and an illuminated readout at the current DIT. If the raw
    peak is too high, the DIT is rescaled to aim at target_frac * saturation, assuming
    the signal is linear in DIT on top of the dark level:
        dit_new = dit * (target_frac * sat - median(dark)) / (peak - median(dark)),
    at most halving the DIT per trial if the peak is at saturation (the readout may be
    clipped there, which makes the linear estimate too optimistic). The readouts are
    per DIT (ScopeSim averages over NDIT), so NDIT is left as it is; the trials use
    trial_ndit (default 1: quick, and the noisier peak errs on the safe side; None for
    the configured NDIT).

    INPUTS:
    - metis: OpticalTrain
    - instrument (dict): instrument config, with 'dit' and 'ndit' (not modified)
    - saturation_adu (float): saturation level (ADU per DIT)
    - max_frac, target_frac (float): limit and aim for the raw peak, as fractions of
      saturation
    - max_iter (int): maximum number of trials
    - readout_fn: readout function, readout_fn(metis, bb_aperture, instrument) ->
      (frame, header); injectable for tests
    - trial_ndit (int or None): NDIT of the trial readouts

    OUTPUTS:
    - dict: a copy of instrument with 'dit' set to the tuned DIT
    - dict: dit_cfg, dit, peak_frac (raw peak / saturation of the last trial), n_trials

    Raises ValueError if the dark level alone is >= target_frac * saturation, and
    RuntimeError if no DIT within max_iter trials is short enough.
    """
    tuned = dict(instrument)
    dit_cfg = float(instrument["dit"])
    sat = float(saturation_adu)
    for trial in range(1, max_iter + 1):
        trial_inst = dict(tuned)
        if trial_ndit is not None:
            trial_inst["ndit"] = trial_ndit
        dark, _ = readout_fn(metis, 0.0, trial_inst)
        raw, _ = readout_fn(metis, 1.0, trial_inst)
        dark_level = float(np.median(dark))
        peak = float(np.max(raw))
        dit = float(tuned["dit"])
        logging.info(
            "DIT trial %s: DIT %.5g s -> raw peak %.4g ADU = %.3f of saturation "
            "(limit %.2f); dark median %.4g ADU",
            trial,
            dit,
            peak,
            peak / sat,
            max_frac,
            dark_level,
        )
        if peak <= max_frac * sat:
            if dit != dit_cfg:
                logging.info(
                    "DIT shortened from %.5g s to %.5g s (raw peak %.3f of saturation)",
                    dit_cfg,
                    dit,
                    peak / sat,
                )
            return tuned, {
                "dit_cfg": dit_cfg,
                "dit": dit,
                "peak_frac": peak / sat,
                "n_trials": trial,
            }
        if dark_level >= target_frac * sat:
            raise ValueError(
                f"Dark level {dark_level:.4g} ADU is >= {target_frac} of saturation "
                f"({sat:.4g} ADU) at DIT {dit:.5g} s: no DIT keeps the raw peak below "
                f"{max_frac} of saturation"
            )
        dit_new = dit * (target_frac * sat - dark_level) / (peak - dark_level)
        if peak >= 0.999 * sat:
            dit_new = min(dit_new, 0.5 * dit)
        tuned["dit"] = dit_new
    raise RuntimeError(
        f"Raw peak still > {max_frac} of saturation after {max_iter} DIT trials "
        f"(last DIT {tuned['dit']:.5g} s, configured {dit_cfg:.5g} s)"
    )


def smooth_pattern(shape, kind="tilt_and_radial"):
    """
    Smooth illumination pattern over the frame with mean 0 and max |P| = 1, so that
    flat * (1 + a * P) deviates from its mean by at most a.
    """
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x = (xx - (nx - 1) / 2) / (nx / 2)
    y = (yy - (ny - 1) / 2) / (ny / 2)
    if kind == "tilt_and_radial":
        pattern = 0.6 * x + 0.3 * y + 0.4 * (x**2 + y**2)
    elif kind == "saddle":  # a different pattern, for changes between flux steps
        pattern = x * y + 0.3 * x
    else:
        raise ValueError(f"Unknown pattern kind: {kind}")
    pattern = pattern - pattern.mean()
    return pattern / np.max(np.abs(pattern))


def instrument_tag(instrument):
    """Instrument label in file filters: its scenario filter, else the filter."""
    return instrument.get("filter") or instrument["obs_filter"]


def write_case_file(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    out_dir,
    test_prefix,
    req_key,
    instrument,
    case,
    suffix,
    raw,
    background,
    primary_header,
    cards,
    extra_hdus=(),
    saturation_adu=None,
):
    """
    Write one case: primary header (ScopeSim's + set-up + requirement cards), then
    BCKGD_SUBTED (raw - background), RAW_READOUT and BACKGROUND, as float32, then
    extra_hdus (astropy HDUs, written as given). If saturation_adu is given, the header
    also gets SAT_ADU and PEAKFRAC (max of the raw readout / saturation), and a warning
    is logged if PEAKFRAC > MAX_RAW_FRAC.

    OUTPUTS:
    - str: path of the written file
    """
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(header=primary_header),
            fits.ImageHDU(
                data=(raw - background).astype(np.float32), name="BCKGD_SUBTED"
            ),
            fits.ImageHDU(data=raw.astype(np.float32), name="RAW_READOUT"),
            fits.ImageHDU(data=background.astype(np.float32), name="BACKGROUND"),
        ]
        + list(extra_hdus)
    )
    hdr = hdul[0].header
    hdr["FILTER"] = (instrument["obs_filter"], "Observing filter")
    hdr["WCU_FP"] = (instrument["fp_mask"], "WCU focal plane mask")
    hdr["WCU_PP"] = (instrument["pp_mask"], "WCU pupil plane mask")
    hdr["PSF_KERN"] = (psf_kernel_of(instrument), "ScopeSim PSF kernel")
    hdr["ND_FILT"] = (str(instrument.get("nd_filter")), "ND filter")
    hdr["BB_TEMP"] = (BB_TEMP.value, "BB temperature")
    hdr["NDIT"] = (instrument["ndit"], "Number of DITs")
    hdr["DIT"] = (instrument["dit"], "Det integration time")
    if "dit_cfg" in instrument:
        hdr["DIT_CFG"] = (instrument["dit_cfg"], "Configured DIT before tuning")
    for key, value, comment in cards:
        hdr[key] = (value, comment)

    file_name = os.path.join(
        out_dir,
        f"{test_prefix}_{req_key}_{instrument_tag(instrument)}_{case}{suffix}.fits",
    )
    if saturation_adu is not None:
        peak_frac = float(np.max(raw)) / float(saturation_adu)
        hdr["SAT_ADU"] = (float(saturation_adu), "Saturation level (ADU/DIT)")
        hdr["PEAKFRAC"] = (peak_frac, "max(RAW_READOUT) / saturation")
        if peak_frac > MAX_RAW_FRAC:
            logging.warning(
                "! ------- %s: raw readout peaks at %.3f of saturation (> %.2f)",
                os.path.basename(file_name),
                peak_frac,
                MAX_RAW_FRAC,
            )

    os.makedirs(out_dir, exist_ok=True)
    hdul.writeto(file_name, overwrite=True)
    logging.info("Saved %s", file_name)
    return file_name


class SimContext:  # pylint: disable=too-many-instance-attributes
    """
    What a requirement simulator needs for one instrument set-up: the OpticalTrain,
    the instrument config (DIT already tuned), the merged observing config, the
    detector saturation level, where and how to write (incl. an optional directory for
    FYI plots), and (cached, so requirements simulated for the same instrument share
    them) two independent darks and a full-aperture illuminated frame.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        metis,
        instrument,
        observing,
        out_dir,
        test_prefix,
        simver,
        plot_dir=None,
    ):
        self.metis = metis
        self.instrument = instrument
        self.observing = observing
        self.out_dir = out_dir
        self.test_prefix = test_prefix
        self.simver = simver
        self.plot_dir = plot_dir
        self.det_key = detector_key(instrument["obs_mode"])
        self.saturation_adu = saturation_of(
            observing, self.det_key, instrument["obs_mode"], instrument
        )
        self._darks = None
        self._lit = None

    def darks(self):
        """(dark_1, dark_2): see take_darks."""
        if self._darks is None:
            self._darks = take_darks(self.metis, self.instrument)
        return self._darks

    def lit_frame(self):
        """(frame, header): readout with the WCU black-body aperture fully open."""
        if self._lit is None:
            self._lit = readout_frame(self.metis, 1.0, self.instrument)
        return self._lit

    def write_case(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, req_key, case, suffix, raw, cards, extra_hdus=(), subdir=""
    ):
        """
        write_case_file with dark_2 as BACKGROUND, the lit frame's header and the
        saturation check, into out_dir (or its subdirectory subdir, if given).
        """
        _, dark_2 = self.darks()
        _, header = self.lit_frame()
        return write_case_file(
            os.path.join(self.out_dir, subdir),
            self.test_prefix,
            req_key,
            self.instrument,
            case,
            suffix,
            raw,
            dark_2,
            header,
            cards,
            extra_hdus=extra_hdus,
            saturation_adu=self.saturation_adu,
        )


def write_reference_frame(ctx, req_key, req_cfg):
    """
    Simulator for scenario entries without a requirement (no limit or cases): the
    unmodified illuminated ScopeSim frame, with dark_2 as BACKGROUND, as
    <prefix>_<req_key>_<instrument>_reference.fits.

    OUTPUTS:
    - list[str]: written files
    """
    del req_cfg  # no limit or cases
    flat, _ = ctx.lit_frame()
    return [
        ctx.write_case(
            req_key,
            "reference",
            "",
            flat,
            [
                ("REQ_ID", "none", "No requirement simulated"),
                ("CASE", "reference", "Unmodified ScopeSim frame"),
                ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
            ],
        )
    ]


def saturation_of(observing, det_key, obs_mode=None, instrument=None):
    """
    Saturation level (ADU per DIT), or None: the instrument set-up's own
    saturation_adu, if set (e.g. a set-up with a non-default detector readout mode);
    else that of obs_mode in saturation_adu_by_obs_mode of the observing config (modes
    whose detector readout mode differs from the imaging default, e.g. the LSS modes);
    else that of the detector in saturation_adu.
    """
    if instrument and instrument.get("saturation_adu") is not None:
        return float(instrument["saturation_adu"])
    by_mode = (observing or {}).get("saturation_adu_by_obs_mode") or {}
    if obs_mode in by_mode:
        return float(by_mode[obs_mode])
    try:
        return float(observing["saturation_adu"][det_key])
    except (KeyError, TypeError):
        return None


def scenario_instruments(scenario):
    """name -> instrument config, from 'instruments:' or a single 'instrument:'."""
    if "instruments" in scenario:
        return {
            filter: {**cfg, "filter": filter}
            for filter, cfg in scenario["instruments"].items()
        }
    return {None: dict(scenario["instrument"])}


def sim_plot_dir(stem, sim_script):
    """
    Directory for a SIM script's FYI plots: <stem>sim_plots/<script name>/.

    INPUTS:
    - stem (str): project root (project_root())
    - sim_script (str): path of the SIM script (its __file__)

    OUTPUTS:
    - str: the directory, ending in '/'
    """
    name = os.path.splitext(os.path.basename(sim_script))[0]
    return os.path.join(stem, "sim_plots", name, "")


def requirement_applies(req_cfg, filter, instrument):
    """True if a requirement is to be simulated for this instrument."""
    names = req_cfg.get("instruments")
    if names is not None and filter not in names:
        return False
    detectors = req_cfg.get("detectors")
    if detectors is not None and detector_key(instrument["obs_mode"]) not in detectors:
        return False
    return True


def run_scenario(  # noqa: E501  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    scenario, simulators, observing, out_dir, test_prefix, plot_dir=None
):
    """
    Run the requirement simulators of a scenario config: for each instrument, one
    OpticalTrain, with the DIT shortened if needed so the raw readout (aperture fully
    open) peaks at <= MAX_RAW_FRAC of saturation (limit_dit_to_saturation); for each
    requirement with simulate: true that applies to it, the requirement's simulator,
    simulator(ctx, req_key, req_cfg) -> list of written files, with req_cfg resolved
    for the instrument's detector (see resolve_for_detector).

    INPUTS:
    - scenario (dict): the scenario config
    - simulators (dict): requirement key -> simulator function
    - observing (dict): merged observing config (common + test-specific)
    - out_dir (str): directory to write to
    - test_prefix (str): file name prefix, e.g. 'IMG_OPT_04'
    - plot_dir (str or None): directory for FYI plots (ctx.plot_dir), if any; see
      sim_plot_dir

    OUTPUTS:
    - dict: (requirement key, instrument name) -> list of written files
    """
    to_simulate = {}

    # collect the METIS requirements to simulate
    for req_key, req_cfg in scenario["requirements"].items():
        if not req_cfg.get("simulate", False):
            logging.info(
                "%s: not simulated (%s)", req_key, req_cfg.get("reason", "no reason")
            )
            continue
        if req_key not in simulators:
            logging.error("%s: simulate is true, but there is no simulator", req_key)
            sys.exit(1)
        to_simulate[req_key] = req_cfg

    # log stuff
    simver = sim_version()
    logging.info("SIMVER: %s", simver)
    logging.info(
        "! -- ScopeSim assumes blackbody injection efficiency of 1., but true "
        "value is expected to be between ~1/6 and 1."
    )

    written = {}
    dit_summary = []

    # loop over each scenario: filter, instrument configuration
    for filter, instrument_setup in scenario_instruments(scenario).items():
        applicable = {
            req_key: req_cfg
            for req_key, req_cfg in to_simulate.items()
            if requirement_applies(req_cfg, filter, instrument_setup)
        }
        if not applicable:
            logging.info("Instrument setup %s: no requirements to simulate", filter)
            continue
        logging.info("##################################################")
        logging.info("Instrument setup %s: %s", filter, instrument_setup)
        metis = build_optical_train(instrument_setup)

        # check saturation
        saturation = saturation_of(
            observing,
            detector_key(instrument_setup["obs_mode"]),
            instrument_setup["obs_mode"],
            instrument_setup,
        )
        if saturation is None:
            logging.warning(
                "Instrument %s: no saturation_adu in the observing config; DIT not "
                "checked against saturation",
                filter,
            )
        else:
            # Shorten the configured DIT, if needed, so the raw readout with the WCU
            # black-body aperture fully open, through this set-up's FP mask (so the
            # PSF(s) of a pinhole/grid mask, plus the background), peaks at <=
            # MAX_RAW_FRAC (0.8) of saturation (trial readouts at NDIT 1; aims at
            # TARGET_RAW_FRAC, never lengthens the DIT). All requirement simulators
            # for this set-up then use the tuned DIT. Every case file has the DIT
            # used in its header (DIT, and ScopeSim's ESO DET DIT), the configured
            # one as DIT_CFG, and the raw peak / saturation of the written frame as
            # PEAKFRAC; the change is also in the DIT summary at the end of the log.
            instrument_setup, dit_info = limit_dit_to_saturation(
                metis, instrument_setup, saturation
            )
            instrument_setup["dit_cfg"] = dit_info["dit_cfg"]
            dit_summary.append((filter, instrument_setup, dit_info))

        # initialize the general simulator context
        ctx = SimContext(
            metis,
            instrument_setup,
            observing,
            out_dir,
            test_prefix,
            simver,
            plot_dir=plot_dir,
        )
        # Execute simulations for each requirement (if simulate: true, and listed
        # for it by 'instruments' / 'detectors'): look up its function in the SIM
        # script's SIMULATORS dict and call it with the shared ctx (same OpticalTrain,
        # tuned DIT, cached darks and lit frame) and the requirement's config, with any
        # by_detector overrides for this detector merged in. It writes its case files
        # and returns their paths, collected per (requirement, set-up).
        for req_key, req_cfg in applicable.items():
            logging.info("==================================================")
            logging.info("%s (%s): %s", req_key, filter, req_cfg["description"])
            # resolve_for_detector: merge requirements
            # simulators: dict containing the simulator functions for each requirement
            # req_cfg: configuration for this requirement
            # ctx.det_key: the detector
            # written: dict collecting the written files per (requirement, set-up)
            written[(req_key, filter)] = simulators[req_key](
                ctx, req_key, resolve_for_detector(req_cfg, ctx.det_key)
            )

    logging.info("==================================================")
    for filter, instrument_setup, info in dit_summary:
        logging.info(
            "DIT %s: %.5g -> %.5g s%s (NDIT %s); trial raw peak %.3f of saturation",
            filter if filter is not None else instrument_setup["obs_filter"],
            info["dit_cfg"],
            info["dit"],
            " (shortened)" if info["dit"] != info["dit_cfg"] else "",
            instrument_setup["ndit"],
            info["peak_frac"],
        )
    for (req_key, filter), files in written.items():
        logging.info("%s (%s): %s files written", req_key, filter, len(files))
    return written


def log_stub_inputs(scenario, keys=("fp_mask", "pp_mask")):
    """
    For stub SIMs: log what is still TBD, i.e. the instruments' set-up entries in keys
    that are null (e.g. focal- and pupil-plane masks) and the requirements not
    simulated (with their reason).

    OUTPUTS:
    - int: number of instruments with an entry TBD
    """
    n_tbd = 0
    for filter, instrument in scenario_instruments(scenario).items():
        missing = [key for key in keys if instrument.get(key) is None]
        if missing:
            n_tbd += 1
            logging.warning(
                "! ------- Instrument %s (%s, %s): %s TBD",
                filter,
                instrument["obs_mode"],
                instrument["obs_filter"],
                " and ".join(missing),
            )
    for req_key, req_cfg in scenario["requirements"].items():
        if not req_cfg.get("simulate", False):
            logging.info(
                "%s: not simulated (%s)", req_key, req_cfg.get("reason", "no reason")
            )
    return n_tbd

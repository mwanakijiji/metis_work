"""
The observing config common to all IMG AIT tests, with each test's own observing config
merged on top.
"""

import logging
import os
import re

from .helpers import load_config_and_pipe

COMMON_OBSERVING_CONFIG = "config/config_file_common_observing_params.yaml"


def load_observing_config(stem, *test_config_files):
    """
    Load the common observing config, then merge each test-specific config on top, in
    order (top-level keys of later files override earlier ones).

    INPUTS
    ----------
    stem : str
        Project root (METIS_MAIT_code_eckhart/), prepended to relative paths.
    *test_config_files : str
        Test-specific observing configs, relative to stem or absolute.

    OUTPUTS
    -------
    dict
        The merged observing config.
    """
    merged = {}
    for file_name in (COMMON_OBSERVING_CONFIG,) + test_config_files:
        path = file_name if os.path.isabs(file_name) else os.path.join(stem, file_name)
        config = load_config_and_pipe(config_file_choice=path, print_one_line=False)
        overridden = sorted(set(merged) & set(config or {}))
        if overridden:
            logging.info("Keys overridden by %s: %s", path, overridden)
        merged.update(config or {})
    return merged


def flux_calibration(observing):
    """
    The flux <-> ADU conversions of the common observing config (flux_calibration;
    PLACEHOLDERS while is_placeholder is true).
    """
    return observing["flux_calibration"]


def nd_filter_transmission(nd_filter):
    """
    Transmission of an ND filter from its name: 1 for none/open, 10**-OD for 'ND_OD<OD>'
    or 'ND-<OD>' (e.g. ND_OD2 -> 0.01, ND-1.4 -> 10**-1.4). Raises ValueError otherwise.
    """
    if nd_filter in (None, "None", "none", "open", ""):
        return 1.0
    match = re.fullmatch(r"ND[_-](?:OD)?(\d+(?:\.\d+)?)", str(nd_filter))
    if match is None:
        raise ValueError(f"Unknown ND filter name: {nd_filter!r}")
    return 10.0 ** -float(match.group(1))


def counts_per_jy(observing, det_key, dit_s, nd_filter=None):
    """
    Counts in a frame (per DIT) per Jy of point-source flux density (whole PSF):
    flux_calibration.adu_per_s_per_jy[det_key] x DIT x ND transmission. Logs a warning
    if the conversion is a placeholder.

    OUTPUTS:
    - float
    """
    cal = flux_calibration(observing)
    adu_per_s_per_jy = float(cal["adu_per_s_per_jy"][det_key])
    value = adu_per_s_per_jy * float(dit_s) * nd_filter_transmission(nd_filter)
    if cal.get("is_placeholder", False):
        logging.warning(
            "Jy-to-counts conversion is a PLACEHOLDER: %.4g ADU/s/Jy (%s) x DIT %.4g s "
            "x ND (%s) = %.4g counts/Jy",
            adu_per_s_per_jy,
            det_key,
            float(dit_s),
            nd_filter,
            value,
        )
    return value

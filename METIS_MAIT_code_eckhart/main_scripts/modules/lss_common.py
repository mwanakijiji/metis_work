"""
WCU laser long-slit machinery shared by the LSS SIMs (LSS-OPT-09 wavelength
calibration, LSS-OPT-10 resolving power): which laser lines fall in a band, the
intrinsic width of ScopeSim's laser lines, and laser / lamp-off readouts.

The WCU 'laser' lamp (ScopeSim WCUSource, IRDB metis_wcu_config.yaml) is all lasers at
once: fixed L 3.39 um, fixed M 5.26 um, the N-band lasers (8.0, 9.0, 10.4, 11.5,
12.4 um) and the tunable QCL (laser_t_wave; set per set-up with
sim_common.set_wcu_lamp); which lines a band sees depends on its spectral trace.
"""

import numpy as np

from . import sim_common

# FWHM / sigma of a Gaussian
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def in_band_lasers(metis, wave_min, wave_max, edge_um):
    """
    WCU laser lines [um] (fixed L and M, N lasers, tunable; from the WCUSource's
    meta) inside [wave_min + edge_um, wave_max - edge_um], sorted.
    """
    meta = metis["wcu_source"].meta
    lines = [meta["laser_l_wave"], meta["laser_m_wave"]]
    for key in ("laser_n_wave", "laser_t_wave"):
        lines += [float(v) for v in np.atleast_1d(meta[key])]
    lo, hi = float(wave_min) + float(edge_um), float(wave_max) - float(edge_um)
    return sorted(float(v) for v in lines if lo <= float(v) <= hi)


def laser_line_fwhm_um(metis):
    """FWHM [um] of ScopeSim's laser lines: Gaussians of sigma 2 x spectral bin."""
    return FWHM_PER_SIGMA * 2.0 * float(metis.cmds["!SIM.spectral.spectral_bin_width"])


def lamp_frames(metis, instrument, n_laser=1):
    """
    n_laser independent laser frames and two independent lamp-off frames (dark_1,
    dark_2), leaving the lamp on 'laser'.

    OUTPUTS:
    - list[ndarray]: laser frames
    - ndarray, ndarray: dark_1, dark_2
    - header: of the first laser frame
    """
    lasers = []
    header = None
    for _ in range(int(n_laser)):
        frame, hdr = sim_common.readout_frame(metis, 1.0, instrument)
        lasers.append(frame)
        header = header if header is not None else hdr
    sim_common.set_wcu_lamp(metis, "off")
    dark_1, _ = sim_common.readout_frame(metis, 1.0, instrument)
    dark_2, _ = sim_common.readout_frame(metis, 1.0, instrument)
    sim_common.set_wcu_lamp(metis, "laser")
    return lasers, dark_1, dark_2, header

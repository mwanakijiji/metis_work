"""
Make simulated data for the LSS-RAD-12 imaging filter transmission test

Reqs.:
- Ref. LSS-RAD-12 Imaging Filter Transmission, E-PRO-MPIA-MET-NNNN 0-2 (20-11-2026),
  Table 1-1 (requirements verified by LSS-RAD-12)

Goal (test description, 1.1): The primary goal of this test is to verify the IMG
filter transmission curves using the LSS. Ideally the WCU flux is accurately known for
each wavelength and its contribution can be removed from the measured signal to extract
a normalized filter transmission curve. Since it is very unlikely that this will be the
case during AIT, a more practical approach is to divide the signal measured for
different IMG filters and compare to the "noiseless" transmission curves acquired in
the lab.

1. METIS-2595 (verified by test at Observatory, best effort in Leiden): METIS shall
provide relative photometric accuracy, after calibration, of better than 1% across 80%
(radial) of the field of view (FOV). This requirement applies to sources which have
been detected at S/N >= 100. (The on-sky absolute flux calibration part of the text is
struck out in the test description.)

2. METIS-2757 (verified by test at Observatory, best effort in Leiden): RSRF accuracy
less than 3%.

3. METIS-3849 (verified by test at subsystem level, best effort in Leiden): The
out-of-band transmission of the imager filters shall be 1e-4 over the wavelength range
where the detector is sensitive, so that the external background originating from
outside the science band remains <=1% of the background inside the science band for
most filters. In addition, the filters IB4.05 and CO_ref shall have a transmission of
1e-5 on the red side of their passband, to ensure optimal performance in APP
coronagraphy. Note that for the narrowest L-band filters (H2O-ice, PAH 3.3, PAH 3.3
ref, Bracket Alpha, Bracket alpha ref) the out-of-band leakage may be up to approx. 10%
of the in-band background.

Responsibles: Roy van Boekel (MPIA, test owner), Danny Gasman (MPIA, analyst), Yannis
Argyriou (KU Leuven, template author). Pre-requisite: functional alignment complete.

Ported from D. Gasman's (MPIA) LSS_RAD_12_simulations.ipynb
(danny_unfinished_work/LSS/LSS_RAD_12_imaging_filter_transmission/
LSS_RAD_12_simulation_analysis/), with the output written as in the other SIMs.

Sequence (test description, Table 1-4 "LSS_RAD_12 configuration table"): to check the
transmission across the full band-pass of each filter, steps 1-15 are long-slit (LSS)
exposures; the relative transmission between filters gives relative
spectrophotometric correction curves for the IMG filters. Steps 16-30 then image a
grid of point sources, to check that the photometry within 80% of the FoV is stable
within 1%. In each step the LM and the N detector expose in parallel; here they are
separate instrument set-ups, and every frame is tagged with its table step (STEP card,
'step<NN>' in the file name). Settings of the table: CFO-PP1 PPS-CFO2; WCU (BB) at
1000 K (integrating sphere and WCU ambient at 300 K); WCU-BB-APER-MASK OPEN or MASK06
per step, mapped to ScopeSim's continuous BB aperture by bb_aperture_masks in the
scenario config (MASK06 = 0.6, a placeholder; BB_MASK and BB_APER cards).

Long-slit frames (FILTER-FRAMES, steps 1-15; config/config_file_LSS_RAD_12_filter_
transmission_SIM.yaml; modes wcu_lss_l (steps 1-11), wcu_lss_m (12-15) on the LM
detector and wcu_lss_n (1-15) on the N detector; CFO-FP2 SLIT-A): per step (steps:),
with the notebook's settings: FP mask open, slit A-19_0, ADC out, detector readout mode
fast (LM) or high_capacity (N), and the test plan's DIT x NDIT (8 s per frame). Per
step, two independent readouts: the raw frame (BB aperture at the step's mask) and a
background frame (aperture closed, same filter, DIT and NDIT). Table 1-4 has a single
closed frame (step 1, full_L / full_N) and no open full_L frame; here every step gets
its own closed BACKGROUND (the background depends on the filter), and step 1 is read
out open too, as the full_L / full_N reference for the filter ratios. The N detector's
repeated steps (full_N in 1 and 12, N3 in 13-15) are independent readouts. Nothing is
injected (no requirement limit yet): each step's frame is a reference frame,
LSS_RAD_12_FILTER-FRAMES_<band>_reference_step<NN>_<filter>.fits, in the usual layout:
header-only primary, then BCKGD_SUBTED (raw - background), RAW_READOUT and BACKGROUND.
The primary header has the filter (FILTER), the step (STEP), the BB aperture mask and
fraction (BB_MASK, BB_APER), the WCU temperatures (BB_TEMP, IS_TEMP, WCU_TEMP), the CFO
focal plane, slit, ADC and readout mode (CFO_FP, SLIT, ADC, DET_MODE), the band
(BANDSET), REQ_ID / CASE ('reference') / SIMVER, and the saturation check (SAT_ADU,
PEAKFRAC). Each long-slit file also has a WAVELENGTH_MAP extension: the wavelength
[um] of every pixel, from ScopeSim's spectral trace (rsrf_common.lss_wavelength_map;
NaN outside the trace's wavelength range). It stands in for the notebook's
lambdaMap_<band>.dat.

Imaging frames (FOV-FRAMES, steps 16-30, for METIS-2595, the relative photometry
across the FoV): per LM filter (one instrument set-up each, img_<filter>; imaging mode
wcu_img_lm; CFO-FP2 FIELD-14), the WCU pinhole grid (grid_lm) through PPS-CFO2, BB at
1000 K behind MASK06, with the ND filters and DITs of the IMG-OPT-02 grid frames; one
raw readout and an independent background readout (aperture closed), written as
LSS_RAD_12_FOV-FRAMES_img_<filter>_reference_step<NN>.fits. The N half of steps 16-30
is not simulated: the WCU has no N-band grid mask, and grid_lm's 25 um pinholes are not
detected above the N background (checked with N2 and Ne_II).
"""

import datetime
import logging

import numpy as np
from astropy.io import fits

from modules import rsrf_common, sim_common
from modules.config_common import load_observing_config
from modules.helpers import load_config_and_pipe
from modules.paths import project_root
from pipeline_registry import (  # pylint: disable=import-error,wrong-import-order
    CLUSTER_LSS_FILT,
    COLOR_LSS_FILT,
    pipeline_stage,
)

TEST_PREFIX = "LSS_RAD_12"


def wcu_cards(ctx, req_key, req_cfg, band):
    """
    Header cards of a reference frame: REQ_ID / CASE / SIMVER, the band, the slit, ADC
    and detector readout mode (from the set-up's properties) and the WCU temperatures
    (BB_TEMP overrides the default card).
    """
    temps = ctx.instrument.get("wcu_temperatures") or {}
    props = ctx.instrument.get("properties") or {}
    cards = [
        ("REQ_ID", req_cfg.get("req_id", req_key), "Requirement simulated"),
        ("CASE", "reference", "Unmodified ScopeSim frame"),
        ("SIMVER", ctx.simver, "ScopeSim, IRDB, code versions"),
        ("BANDSET", band, "Band (instrument set-up)"),
        (
            "CFO_FP",
            str(ctx.instrument.get("cfo_fp", "")),
            "CFO focal plane (Table 1-4)",
        ),
        ("SLIT", str(props.get("!OBS.slit", "default")), "LSS slit"),
        ("ADC", str(props.get("!OBS.adc", "default")), "ADC"),
        (
            "DET_MODE",
            str(props.get("!OBS.detector_readout_mode", "default")),
            "Detector readout mode",
        ),
    ]
    if temps:
        cards += [
            ("BB_TEMP", float(temps["bb_temp"]), "BB temperature (K)"),
            ("IS_TEMP", float(temps["is_temp"]), "Integrating sphere temp. (K)"),
            ("WCU_TEMP", float(temps["wcu_temp"]), "WCU temperature (K)"),
        ]
    return cards


def bb_aperture_of(req_cfg, mask):
    """
    ScopeSim BB aperture (fraction of the BB flux) of a WCU-BB-APER-MASK position, from
    the requirement's bb_aperture_masks (OPEN if mask is None).
    """
    mask = mask or "OPEN"
    masks = req_cfg.get("bb_aperture_masks") or {"OPEN": 1.0}
    if mask not in masks:
        raise ValueError(f"No bb_aperture for WCU BB aperture mask {mask}: {masks}")
    return mask, float(masks[mask])


def step_cards(step, mask, aperture):
    """Header cards of a Table 1-4 step: STEP, BB_MASK, BB_APER."""
    return [
        ("STEP", int(step), "Step in the test's Table 1-4"),
        ("BB_MASK", mask, "WCU-BB-APER-MASK position"),
        ("BB_APER", aperture, "ScopeSim BB aperture (BB flux fraction)"),
    ]


def wavelength_map_hdu(metis, shape, det_key):
    """
    WAVELENGTH_MAP extension: the wavelength [um] of every detector pixel from the
    spectral trace (rsrf_common.lss_wavelength_map), NaN outside the trace's
    wavelength range.
    """
    lam_map, _, trace = rsrf_common.lss_wavelength_map(
        metis, shape, det_key, sim_common.IRDB_DIR
    )
    outside = (lam_map < float(trace.wave_min)) | (lam_map > float(trace.wave_max))
    hdu = fits.ImageHDU(
        np.where(outside, np.nan, lam_map).astype(np.float32), name="WAVELENGTH_MAP"
    )
    hdu.header["BUNIT"] = "um"
    hdu.header["TRACE_ID"] = (str(trace.trace_id), "ScopeSim spectral trace")
    hdu.header["WAVEMIN"] = (float(trace.wave_min), "Trace wavelength min (um)")
    hdu.header["WAVEMAX"] = (float(trace.wave_max), "Trace wavelength max (um)")
    return hdu


@pipeline_stage(
    name="simulate_lss_rad_12_filter_frames",
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="SIM WCU long-slit frames, Table 1-4 steps 1-15",
)
def simulate_filter_transmission(
    ctx, req_key, req_cfg
):  # noqa: E501  # pylint: disable=too-many-locals
    """
    Reference frames for the imager filter transmission: for each Table 1-4 step of
    the instrument set-up (steps: step, filter, bb_mask), a raw readout (BB aperture at
    the step's mask, bb_aperture_of) and an independent background readout (aperture
    closed), at the set-up's DIT x NDIT, written as
    <prefix>_<req_key>_<band>_reference_step<NN>_<filter>.fits (see the module
    docstring).

    OUTPUTS:
    - list[str]: written files
    """
    band = sim_common.instrument_tag(ctx.instrument)
    cards = wcu_cards(ctx, req_key, req_cfg, band)
    lam_hdu = None
    written = []
    for entry in ctx.instrument["steps"]:
        step, filt = int(entry["step"]), entry["filter"]
        mask, aperture = bb_aperture_of(req_cfg, entry.get("bb_mask"))
        ctx.metis["filter_wheel"].change_filter(filt)
        inst = {**ctx.instrument, "obs_filter": filt}
        raw, header = sim_common.readout_frame(ctx.metis, aperture, inst)
        background, _ = sim_common.readout_frame(ctx.metis, 0.0, inst)
        logging.info(
            "%s %s step %d %s (%s, BB aperture %.3g): raw median %.4g, max %.4g; "
            "background median %.4g ADU",
            req_key,
            band,
            step,
            filt,
            mask,
            aperture,
            float(np.median(raw)),
            float(np.max(raw)),
            float(np.median(background)),
        )
        if lam_hdu is None:  # same trace for all filters of the band
            lam_hdu = wavelength_map_hdu(ctx.metis, raw.shape, ctx.det_key)
            logging.info(
                "%s %s: wavelength map %.4g-%.4g um (trace %s)",
                req_key,
                band,
                float(np.nanmin(lam_hdu.data)),
                float(np.nanmax(lam_hdu.data)),
                lam_hdu.header["TRACE_ID"],
            )
        written.append(
            sim_common.write_case_file(
                ctx.out_dir,
                ctx.test_prefix,
                req_key,
                inst,
                "reference",
                f"_step{step:02d}_{filt}",
                raw,
                background,
                header,
                cards + step_cards(step, mask, aperture),
                extra_hdus=[lam_hdu],
                saturation_adu=ctx.saturation_adu,
            )
        )
    return written


@pipeline_stage(
    name="simulate_lss_rad_12_fov_frames",
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="SIM WCU pinhole-grid imaging frames, Table 1-4 steps 16-30",
)
def simulate_fov_frames(ctx, req_key, req_cfg):
    """
    Imaging reference frame of the WCU pinhole grid through the set-up's filter, for
    its Table 1-4 step (step, bb_mask of the set-up; METIS-2595, photometry across the
    FoV): a raw readout (BB aperture at the step's mask) and an independent background
    readout (closed), written as <prefix>_<req_key>_<set-up>_reference_step<NN>
    .fits.

    OUTPUTS:
    - list[str]: written files
    """
    step = int(ctx.instrument["step"])
    mask, aperture = bb_aperture_of(req_cfg, ctx.instrument.get("bb_mask"))
    raw, header = sim_common.readout_frame(ctx.metis, aperture, ctx.instrument)
    background, _ = sim_common.readout_frame(ctx.metis, 0.0, ctx.instrument)
    return [
        sim_common.write_case_file(
            ctx.out_dir,
            ctx.test_prefix,
            req_key,
            ctx.instrument,
            "reference",
            f"_step{step:02d}",
            raw,
            background,
            header,
            wcu_cards(ctx, req_key, req_cfg, ctx.instrument["obs_filter"])
            + step_cards(step, mask, aperture),
            saturation_adu=ctx.saturation_adu,
        )
    ]


# requirement key (in the scenario config) -> function writing its simulated data
SIMULATORS = {
    "FILTER-FRAMES": simulate_filter_transmission,
    "FOV-FRAMES": simulate_fov_frames,
}


@pipeline_stage(
    name="generate_lss_rad_12_sim",
    depends_on=(
        "simulate_lss_rad_12_filter_frames",
        "simulate_lss_rad_12_fov_frames",
    ),
    cluster=CLUSTER_LSS_FILT,
    cluster_color=COLOR_LSS_FILT,
    label="Generate filter-transmission sims",
)
def main():
    """
    Generate LSS-RAD-12 imaging filter transmission simulations, the Table 1-4 sequence
    (long-slit steps 1-15, imaging steps 16-30), as set in the scenario config.
    """
    stem = project_root()
    out_dir = stem + "data/LSS_RAD_12_imaging_filter_transmission_simmed_data/"

    now = datetime.datetime.now()
    sim_common.start_sim_logging(
        stem,
        "LSS_RAD_12_filter_transmission_logs",
        "LSS_RAD_12_imaging_filter_transmission",
        now,
    )
    logging.info("Simmed file output directory: %s", out_dir)
    sim_common.setup_scopesim()

    observing = load_observing_config(stem)
    scenario = load_config_and_pipe(
        config_file_choice=stem
        + "config/config_file_LSS_RAD_12_filter_transmission_SIM.yaml",
        print_one_line=False,
    )
    sim_common.run_scenario(scenario, SIMULATORS, observing, out_dir, TEST_PREFIX)


if __name__ == "__main__":
    main()

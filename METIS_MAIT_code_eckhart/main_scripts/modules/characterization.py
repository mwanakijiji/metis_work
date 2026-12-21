"""
Characterization data products of the ANALYSIS scripts: what a test measured about
the instrument (not only the pass/fail verdicts), in one uniform, self-describing
format for all tests, written to the test's results directory.

Per run, two files:
- <results_dir>/characterization_<TEST_ID>_<run>.fits:
  - primary HDU (header only): the same keywords for every test (PRODCATG, PRODVER,
    TEST_ID, RUN, CASE, DATE-ANA, SIMVER, INFILEn, VERDICTn / VREQn per requirement)
    + test-specific cards, COMMENT cards describing the product, and every scalar
    quantity of the summary table also as a 'HIERARCH QC <NAME>' keyword (as ESO
    pipeline QC parameters);
  - 'CHARACTERIZATION' binary table, the same columns for every test: quantity,
    value, sigma, unit, req_id, limit, verdict, description (one row per scalar
    quantity; req_id / limit / verdict empty for characterization-only quantities);
  - test-specific extensions (tables or images, e.g. per-line fits), each with
    EXTNAME, units (TUNITn / BUNIT), column descriptions (TCOMMn) and COMMENT cards
    (table_hdu, image_hdu);
- <results_dir>/characterization_<TEST_ID>_<run>.md: a README generated from the
  FITS file's metadata only (write_readme), so it cannot disagree with the data.

Read back with read_summary (quantity -> value, sigma, unit) or astropy
(fits.getdata(file, 'CHARACTERIZATION')).
"""

import datetime
import logging
import os
import textwrap

import numpy as np
from astropy.io import fits
from astropy.table import Table
from pipeline_registry import CLUSTER_CHAR, COLOR_CHAR, pipeline_stage

PRODUCT_CATEGORY = "CHARACTERIZATION"
PRODUCT_VERSION = "1.0"
SUMMARY_EXTNAME = "CHARACTERIZATION"
SUMMARY_COLUMNS = (
    ("quantity", "", "name of the measured quantity"),
    ("value", "", "measured value (unit in the 'unit' column)"),
    ("sigma", "", "1-sigma noise of the value (NaN if not estimated)"),
    ("unit", "", "unit of value and sigma (empty: dimensionless or a count)"),
    ("req_id", "", "requirement the quantity is checked against (empty: none)"),
    ("limit", "", "the requirement's limit, e.g. '>= 200' (empty: none)"),
    ("verdict", "", "PASS / FAIL / INCONCLUSIVE against the limit (empty: none)"),
    ("description", "", "what the quantity is and how it was measured"),
)
# header keywords not listed in the README (FITS structure)
_STRUCTURAL = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "XTENSION", "PCOUNT", "GCOUNT")
_STRUCTURAL_PREFIX = ("NAXIS", "TTYPE", "TFORM", "TUNIT", "TCOMM", "TFIELDS", "TDIM")


def quantity(  # pylint: disable=too-many-arguments
    name,
    value,
    description,
    *,
    unit="",
    sigma=np.nan,
    req_id="",
    limit="",
    verdict="",
):
    """One row of the summary table (a scalar quantity), as a dict."""
    return {
        "quantity": str(name),
        "value": float(value) if value is not None else np.nan,
        "sigma": float(sigma) if sigma is not None else np.nan,
        "unit": str(unit),
        "req_id": str(req_id),
        "limit": str(limit),
        "verdict": str(verdict),
        "description": str(description),
    }


def _is_scalar(value):
    return isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_))


def quantities_from(measured, sigma, specs, *, verdicts=None, limits=None):
    """
    Summary rows for the scalar quantities of a result's measured / sigma dicts.

    INPUTS:
    - measured, sigma (dict): quantity -> value (non-scalar values are skipped)
    - specs (dict): quantity -> dict with 'description' and optionally 'unit',
      'req_id' (the requirement), 'verdict' (key in verdicts, default req_id),
      'limit' ((operator, key in limits), e.g. ('<=', 'half_ptv'), or a str);
      quantities of measured that are not in specs are skipped, specs that are not
      in measured too
    - verdicts, limits (dict or None): the result's

    OUTPUTS:
    - list of dict: quantity() rows, in the order of specs
    """
    verdicts = verdicts or {}
    limits = limits or {}
    rows = []
    for name, spec in specs.items():
        value = measured.get(name)
        if value is None or not _is_scalar(value):
            continue
        req_id = spec.get("req_id", "")
        limit = spec.get("limit", "")
        if isinstance(limit, tuple):
            operator, key = limit
            limit = f"{operator} {limits[key]}" if key in limits else ""
        rows.append(
            quantity(
                name,
                value,
                spec["description"],
                unit=spec.get("unit", ""),
                sigma=sigma.get(name) if _is_scalar(sigma.get(name)) else None,
                req_id=req_id,
                limit=limit,
                verdict=verdicts.get(spec.get("verdict", req_id), "") if req_id else "",
            )
        )
    return rows


def add_comments(header, texts):
    """
    COMMENT cards from texts (one paragraph each), wrapped at word boundaries to
    the card width (72 characters), so that no word is split across cards.
    """
    for text in texts:
        for line in textwrap.wrap(str(text), 72) or [""]:
            header["COMMENT"] = line


def _comment_paragraph(header):
    """The COMMENT cards of a header, joined into one paragraph."""
    return " ".join(str(c).strip() for c in header.get("COMMENT", []))


def table_hdu(extname, columns, comments=()):
    """
    A self-describing binary table extension.

    INPUTS:
    - extname (str): EXTNAME
    - columns (list of (name, values, unit, description)): one per column
    - comments (iterable of str): COMMENT cards (what the table is)

    OUTPUTS:
    - fits.BinTableHDU, with TUNITn and TCOMMn (description) per column
    """
    table = Table()
    for name, values, unit, _ in columns:
        table[name] = np.asarray(values)
        if unit:
            table[name].unit = unit
    hdu = fits.table_to_hdu(table)
    hdu.name = extname
    for i, (_, _, _, description) in enumerate(columns, start=1):
        hdu.header[f"TCOMM{i}"] = description
    add_comments(hdu.header, comments)
    return hdu


def image_hdu(extname, data, bunit, comments=(), dtype=np.float32):
    """
    A self-describing image extension: EXTNAME, BUNIT, COMMENT cards (data as dtype,
    e.g. np.int32 for a label map).
    """
    hdu = fits.ImageHDU(np.asarray(data, dtype=dtype), name=extname)
    hdu.header["BUNIT"] = (str(bunit), "Unit of the pixel values")
    add_comments(hdu.header, comments)
    return hdu


def block_mean(image, factor):
    """
    An image averaged over factor x factor blocks, ignoring NaNs (NaN where a block
    has none), to keep full-frame maps in a product small; rows / columns beyond a
    whole number of blocks are dropped.
    """
    f = int(factor)
    image = np.asarray(image, dtype=float)
    ny, nx = image.shape[0] // f, image.shape[1] // f
    blocks = image[: ny * f, : nx * f].reshape(ny, f, nx, f)
    good = np.isfinite(blocks)
    total = np.where(good, blocks, 0.0).sum(axis=(1, 3))
    num = good.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(num > 0, total / num, np.nan)


def summary_hdu(quantities):
    """The CHARACTERIZATION table (SUMMARY_COLUMNS) from quantity() rows."""
    columns = []
    for name, _, description in SUMMARY_COLUMNS:
        values = [q[name] for q in quantities]
        if name in ("value", "sigma"):
            values = np.asarray(values, dtype=float)
        else:
            values = np.asarray(values, dtype=str)
        columns.append((name, values, "", description))
    return table_hdu(
        SUMMARY_EXTNAME,
        columns,
        comments=(
            "Scalar quantities measured by the test: one row each, the same columns "
            "for every test. Rows with a req_id are checked against a requirement.",
        ),
    )


def _qc_keyword(name):
    return "HIERARCH QC " + "".join(c if c.isalnum() else " " for c in name).upper()


def product_file_name(results_dir, test_id, run_name):
    """<results_dir>/characterization_<test_id>_<run_name>.fits"""
    return os.path.join(results_dir, f"characterization_{test_id}_{run_name}.fits")


@pipeline_stage(
    name="write_characterization_product",
    depends_on=(
        "img_opt_01_characterization",
        "img_opt_02_characterization",
        "img_opt_03_characterization",
        "img_04_characterization",
        "img_opt_05_characterization",
        "img_06_characterization",
        "img_opt_08_characterization",
        "img_rad_07_characterization",
        "rad_08_characterization",
        "img_rad_09_characterization",
        "img_rad_11_characterization",
        "lss_opt_09_characterization",
        "lss_opt_10_characterization",
        "lss_rad_12_characterization",
    ),
    cluster=CLUSTER_CHAR,
    cluster_color=COLOR_CHAR,
    label="Characterization FITS product (uniform summary + test extensions)",
)
def write_characterization(  # pylint: disable=too-many-arguments,too-many-locals
    results_dir,
    test_id,
    run_name,
    quantities,
    *,
    sim_header=None,
    input_files=(),
    extra_hdus=(),
    cards=(),
    comments=(),
    verdicts=None,
):
    """
    Write a run's characterization product (module docstring) and its README.

    INPUTS:
    - results_dir (str): the test's results directory
    - test_id (str): e.g. 'LSS-OPT-10'
    - run_name (str): the run (data state)
    - quantities (list of dict): summary rows (quantity())
    - sim_header (fits.Header or None): primary header of the analysed SIM file
      (CASE, SIMVER, REQ_ID, EXPECTED, INJ_VAL are copied, if there)
    - input_files (iterable of str): analysed files (INFILEn, base names)
    - extra_hdus (iterable of HDUs): test-specific extensions (table_hdu, image_hdu)
    - cards (iterable of (key, value, comment)): test-specific primary cards
    - comments (iterable of str): COMMENT cards describing the product
    - verdicts (dict or None): requirement -> verdict, for the VREQn / VERDICTn
      cards (default: the first verdict of each req_id in quantities); a
      requirement that no quantity carries gets a summary row 'verdict_<req>'
      (value NaN), e.g. a NOT EVALUATED one

    OUTPUTS:
    - str: the written FITS file (the README is the same name with .md)
    """
    os.makedirs(results_dir, exist_ok=True)
    primary = fits.PrimaryHDU()
    hdr = primary.header
    hdr["PRODCATG"] = (PRODUCT_CATEGORY, "Data product category")
    hdr["PRODVER"] = (PRODUCT_VERSION, "Characterization product format version")
    hdr["TEST_ID"] = (test_id, "AIT test")
    hdr["RUN"] = (run_name, "Analysis run (data state)")
    hdr["DATE-ANA"] = (
        datetime.datetime.now().isoformat(timespec="seconds"),
        "Date of the analysis",
    )
    sim_header = sim_header if sim_header is not None else fits.Header()
    hdr["CASE"] = (sim_header.get("CASE", "data"), "SIM case (reference/pass/fail)")
    for key in ("SIMVER", "REQ_ID", "EXPECTED", "INJ_VAL", "REQ_QTY"):
        if key in sim_header:
            hdr[key] = (sim_header[key], f"From the SIM file: {key}")
    for i, name in enumerate(input_files, start=1):
        hdr[f"INFILE{i}"] = (os.path.basename(name), "Analysed file")
    quantities = list(quantities)
    if verdicts is None:
        verdicts = {}
        for q in quantities:
            if q["req_id"] and q["verdict"]:
                verdicts.setdefault(q["req_id"], q["verdict"])
    carried = {q["req_id"] for q in quantities}
    for req, verdict in verdicts.items():
        if req not in carried:
            quantities.append(
                quantity(
                    f"verdict_{req}",
                    None,
                    f"verdict of {req} (no measured quantity)",
                    req_id=req,
                    verdict=verdict,
                )
            )
    for i, (req, verdict) in enumerate(verdicts.items(), start=1):
        hdr[f"VREQ{i}"] = (req, "Requirement checked")
        hdr[f"VERDICT{i}"] = (verdict, f"Verdict of {req}")
    for key, value, comment in cards:
        hdr[key] = (value, comment)
    for q in quantities:
        if np.isfinite(q["value"]):
            hdr[_qc_keyword(q["quantity"])] = q["value"]
    add_comments(
        hdr,
        (
            f"{test_id} characterization product: what the test measured about the "
            "instrument. Extension CHARACTERIZATION: one row per scalar quantity "
            "(same columns for every test); further extensions are test-specific "
            "(see their COMMENT and TCOMMn cards). HIERARCH QC keywords repeat the "
            "scalar values.",
        )
        + tuple(comments),
    )
    hdul = fits.HDUList([primary, summary_hdu(quantities)] + list(extra_hdus))
    file_name = product_file_name(results_dir, test_id, run_name)
    hdul.writeto(file_name, overwrite=True)
    logging.info("Saved characterization product %s", file_name)
    write_readme(file_name)
    return file_name


def _md_cell(value):
    if isinstance(value, (float, np.floating)):
        return "NaN" if not np.isfinite(value) else f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_md_cell(v) for v in row) + " |" for row in rows]
    return lines


def _is_structural(key):
    return key in _STRUCTURAL or key.startswith(_STRUCTURAL_PREFIX)


@pipeline_stage(
    name="write_characterization_readme",
    depends_on=("write_characterization_product",),
    cluster=CLUSTER_CHAR,
    cluster_color=COLOR_CHAR,
    label="README (.md) generated from the product's FITS metadata",
)
def write_readme(fits_file, max_rows=60):  # pylint: disable=too-many-locals
    """
    README of a characterization product, generated from its FITS metadata only:
    the primary keywords (value, comment) and COMMENT cards, the summary table, and
    per extension its COMMENT cards, columns (unit, description) and rows (tables
    up to max_rows) or shape and unit (images).

    OUTPUTS:
    - str: the written .md file
    """
    out = []
    with fits.open(fits_file) as hdul:
        hdr = hdul[0].header  # pylint: disable=no-member
        out += [
            f"# {hdr.get('TEST_ID', '')} characterization: run {hdr.get('RUN', '')}",
            "",
            f"Data file: `{os.path.basename(fits_file)}` (this README is generated "
            "from its metadata by `modules/characterization.py`; do not edit).",
            "",
        ]
        out += [_comment_paragraph(hdr), ""]
        out += ["## Primary header", ""]
        rows = [
            (key, hdr[key], hdr.comments[key])
            for key in hdr
            if key not in ("COMMENT", "HISTORY", "")
            and not _is_structural(key)
            and not key.startswith("QC ")
        ]
        out += _md_table(("keyword", "value", "comment"), rows) + [""]
        for hdu in hdul[1:]:
            out += [f"## Extension `{hdu.name}`", ""]
            out += [_comment_paragraph(hdu.header), ""]
            if isinstance(hdu, fits.BinTableHDU):
                cols = hdu.columns
                desc = [
                    (
                        col.name,
                        col.unit or "",
                        hdu.header.get(f"TCOMM{i}", ""),
                    )
                    for i, col in enumerate(cols, start=1)
                ]
                if hdu.name != SUMMARY_EXTNAME:
                    out += ["Columns:", ""]
                    out += _md_table(("column", "unit", "description"), desc) + [""]
                data = hdu.data
                n_rows = 0 if data is None else len(data)
                shown = min(n_rows, max_rows)
                out += [
                    f"{n_rows} rows" + (f" (first {shown})" if shown < n_rows else "")
                ]
                out += [""]
                if shown:
                    out += _md_table(
                        [c.name for c in cols],
                        [tuple(data[i]) for i in range(shown)],
                    )
                    out += [""]
            elif hdu.data is not None:
                out += [
                    f"Image, shape {hdu.data.shape}, unit "
                    f"`{hdu.header.get('BUNIT', '')}`.",
                    "",
                ]
    md_file = os.path.splitext(fits_file)[0] + ".md"
    with open(md_file, "w", encoding="utf-8") as handle:
        handle.write("\n".join(out))
    logging.info("Saved %s", md_file)
    return md_file


def read_summary(fits_file):
    """
    The summary table of a characterization product.

    OUTPUTS:
    - dict: quantity -> {'value', 'sigma', 'unit', 'req_id', 'limit', 'verdict',
      'description'}
    """
    data = fits.getdata(fits_file, SUMMARY_EXTNAME)
    return {
        str(row["quantity"]): {
            name: (float(row[name]) if name in ("value", "sigma") else str(row[name]))
            for name, _, _ in SUMMARY_COLUMNS
            if name != "quantity"
        }
        for row in data
    }

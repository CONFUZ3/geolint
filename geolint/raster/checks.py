"""
Per-file raster checks, band statistics and multi-file consistency.

Every check returns a result in the same shape as the conformance profiles:

    {check_id, title, severity, status, message, details, file, band, fingerprint}

with ``status`` in {'pass', 'fail', 'skip', 'error'}. Failed results become
findings through :func:`geolint.core.findings.collect_findings` (via the
``report['raster']`` section), so severities from ``[severity]`` in
``geolint.toml``, exit codes, SARIF and baselines all work as for vectors.

Pixel-based checks (all-nodata, empty/constant band, NaN, nodata conflict and
statistics) read each band once at a bounded size: rasters larger than the
``raster_stats_max_pixels`` threshold (default 1,000,000 pixels per band) are
read with ``out_shape`` so GDAL serves a decimated read from the closest
overview. Results on such rasters are therefore approximate and flagged with
``sampled: true``.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from geolint.core.config import Config, default_config
from geolint.raster._common import (
    corner_bounds,
    crs_label,
    effective_crs,
    georeferenced,
    nodata_representable,
    open_raster,
    parse_nodata,
    pyproj_crs,
    raw_nodata,
    same_nodata,
    wgs84_bounds,
)

CHECK_TITLES: Dict[str, str] = {
    "raster_unreadable": "Raster can be opened",
    "raster_crs_missing": "CRS is defined",
    "raster_georef_missing": "Raster is georeferenced",
    "raster_rotated": "Transform is north-up",
    "raster_pixel_not_square": "Pixels are square",
    "raster_extent_outside_crs": "Extent within the CRS area of use",
    "raster_nodata_missing": "Nodata value is declared",
    "raster_nodata_out_of_range": "Nodata value fits the data type",
    "raster_nodata_conflict": "Nodata agrees with mask and fill",
    "raster_all_nodata": "Band has valid data",
    "raster_empty_band": "Band is not empty",
    "raster_constant_band": "Band is not constant",
    "raster_nan_without_nodata": "NaN pixels are declared as nodata",
    "raster_cog": "Cloud Optimized GeoTIFF layout",
    "raster_cog_uncompressed": "GeoTIFF is compressed",
    "raster_consistency_crs": "Same CRS across the set",
    "raster_consistency_resolution": "Same resolution across the set",
    "raster_consistency_dtype": "Same data type across the set",
    "raster_consistency_band_count": "Same band count across the set",
    "raster_consistency_nodata": "Same nodata across the set",
    "raster_consistency_alignment": "Pixel grids are aligned",
}

RASTER_CHECK_IDS = tuple(CHECK_TITLES)

# Threshold names (``[thresholds]`` in geolint.toml) and defaults.
DEFAULT_THRESHOLDS = {
    "raster_stats_max_pixels": 1_000_000,
    "raster_pixel_square_tolerance": 1e-4,   # relative |xres - yres| / max
    "raster_extent_margin_deg": 1.0,         # slack beyond the CRS area of use
    "raster_nodata_conflict_ratio": 0.01,    # mask/nodata disagreement fraction
    "raster_edge_fill_ratio": 0.5,           # border share of a single fill value
    "raster_resolution_tolerance": 1e-6,     # relative resolution difference
    "raster_alignment_tolerance": 0.01,      # grid offset, in pixels
}

# Values commonly used to fill outside-the-footprint pixels.
_COMMON_FILLS = (0.0, -9999.0, -32768.0, -32767.0, 65535.0, 255.0,
                 -3.4028234663852886e38, -1e10, -99999.0)


def _threshold(config: Config, name: str) -> float:
    return float(config.threshold(name, DEFAULT_THRESHOLDS[name]))


class _Results:
    """Collects check results for one file, filling severity and fingerprint."""

    def __init__(self, file_label: str, config: Config, require_cog: bool):
        self.file = file_label
        self.config = config
        self.require_cog = require_cog
        self.items: List[Dict] = []

    def add(self, check_id, status, message, *, band=None, details=None, count=1):
        severity = self.config.severity(check_id)
        if check_id == "raster_cog" and self.require_cog:
            severity = "error"
        fp = f"{check_id}:{self.file}" + (f":band{band}" if band is not None else "")
        self.items.append({
            "check_id": check_id,
            "title": CHECK_TITLES.get(check_id, check_id),
            "severity": severity,
            "status": status,
            "message": message,
            "details": details or {},
            "file": self.file,
            "band": band,
            "count": int(count) if status == "fail" else 0,
            "fingerprint": fp,
        })


# --------------------------------------------------------------------------- #
# Georeferencing
# --------------------------------------------------------------------------- #

def _check_georef(src, res: _Results, config: Config) -> None:
    crs = effective_crs(src)
    has_georef = georeferenced(src)
    t = src.transform

    if crs is None:
        res.add("raster_crs_missing", "fail", "no CRS is defined for the raster")
    else:
        res.add("raster_crs_missing", "pass", f"CRS is {crs_label(crs)}",
                details={"crs": crs_label(crs)})

    if not has_georef:
        res.add("raster_georef_missing", "fail",
                "no geotransform, GCPs or RPCs (identity transform: pixel coordinates only)")
        for cid in ("raster_rotated", "raster_pixel_not_square", "raster_extent_outside_crs"):
            res.add(cid, "skip", "raster is not georeferenced")
        return
    gcp_only = t.is_identity
    res.add("raster_georef_missing", "pass",
            "georeferenced by GCPs/RPCs" if gcp_only else "geotransform present",
            details={"gcp_only": gcp_only})
    if gcp_only:
        for cid in ("raster_rotated", "raster_pixel_not_square", "raster_extent_outside_crs"):
            res.add(cid, "skip", "georeferenced by GCPs/RPCs only")
        return

    # North-up: no rotation/shear terms and a negative y pixel size.
    rotated = t.b != 0 or t.d != 0
    south_up = t.e > 0
    if rotated:
        res.add("raster_rotated", "fail",
                f"transform is rotated or sheared (b={t.b:g}, d={t.d:g})",
                details={"transform": list(t)[:6]})
    elif south_up:
        res.add("raster_rotated", "fail",
                f"transform is south-up (positive y pixel size {t.e:g})",
                details={"transform": list(t)[:6]})
    else:
        res.add("raster_rotated", "pass", "transform is north-up")

    xres = math.hypot(t.a, t.d)
    yres = math.hypot(t.b, t.e)
    tol = _threshold(config, "raster_pixel_square_tolerance")
    rel = abs(xres - yres) / max(xres, yres) if max(xres, yres) > 0 else 0.0
    if rel > tol:
        res.add("raster_pixel_not_square", "fail",
                f"pixels are not square ({xres:g} x {yres:g})",
                details={"xres": xres, "yres": yres, "relative_difference": rel})
    else:
        res.add("raster_pixel_not_square", "pass", f"pixels are square ({xres:g})")

    if crs is None:
        res.add("raster_extent_outside_crs", "skip", "no CRS")
        return
    _check_extent(src, crs, res, config)


def _check_extent(src, crs, res: _Results, config: Config) -> None:
    try:
        area = pyproj_crs(crs).area_of_use
    except Exception:  # noqa: BLE001
        area = None
    if area is None:
        res.add("raster_extent_outside_crs", "skip", "CRS has no declared area of use")
        return
    bounds = corner_bounds(src.transform, src.width, src.height)
    geo = wgs84_bounds(crs, bounds)
    details = {
        "bounds": list(bounds),
        "bounds_wgs84": geo,
        "area_of_use": [area.west, area.south, area.east, area.north],
        "area_name": area.name,
    }
    if geo is None:
        res.add("raster_extent_outside_crs", "fail",
                "raster bounds cannot be transformed to WGS84 (likely outside the CRS domain)",
                details=details)
        return
    margin = _threshold(config, "raster_extent_margin_deg")
    w, s, e, n = geo
    problems = []
    if s < area.south - margin or n > area.north + margin:
        problems.append(f"latitude {s:.4f}..{n:.4f} outside {area.south:g}..{area.north:g}")
    # Skip the longitude test when either box crosses the antimeridian.
    if area.west <= area.east and w <= e:
        if w < area.west - margin or e > area.east + margin:
            problems.append(f"longitude {w:.4f}..{e:.4f} outside {area.west:g}..{area.east:g}")
    if problems:
        res.add("raster_extent_outside_crs", "fail",
                f"extent exceeds the area of use of {crs_label(crs)} ({'; '.join(problems)})",
                details=details)
    else:
        res.add("raster_extent_outside_crs", "pass", "extent within the CRS area of use",
                details=details)


# --------------------------------------------------------------------------- #
# Nodata
# --------------------------------------------------------------------------- #

def _band_has_mask(src, bidx: int) -> bool:
    """True when validity comes from an alpha band or a per-dataset mask."""
    from rasterio.enums import MaskFlags

    flags = src.mask_flag_enums[bidx - 1]
    return MaskFlags.per_dataset in flags or MaskFlags.alpha in flags


def _alpha_band_indexes(src) -> List[int]:
    from rasterio.enums import ColorInterp

    return [i + 1 for i, ci in enumerate(src.colorinterp) if ci == ColorInterp.alpha]


def _resolve_nodata(src, path) -> List[Dict]:
    """Per band: declared nodata (rasterio), raw stored text, parsed value, fits dtype."""
    declared = list(src.nodatavals)
    raw = raw_nodata(path, src.count) if any(v is None for v in declared) else [None] * src.count
    out = []
    for i in range(src.count):
        dtype = src.dtypes[i]
        value = declared[i]
        text = raw[i]
        if value is None and text is not None:
            parsed = parse_nodata(text)
        else:
            parsed = value
            text = None if value is None else repr(float(value))
        fits = True if parsed is None else nodata_representable(parsed, dtype)
        if parsed is None and text is not None:
            fits = False
        out.append({"declared": value, "raw": text, "value": parsed, "fits": fits,
                    "dtype": dtype})
    return out


def _check_nodata(src, nodata: List[Dict], res: _Results, edge_hints: Dict[int, Dict]) -> None:
    alpha = _alpha_band_indexes(src)
    missing = []
    masked_bands = []
    for i, nd in enumerate(nodata, start=1):
        if i in alpha:
            continue
        if nd["value"] is None and nd["raw"] is None:
            if _band_has_mask(src, i):
                masked_bands.append(i)
            else:
                missing.append(i)
    if missing:
        hint = {b: edge_hints[b] for b in missing if b in edge_hints}
        msg = f"no nodata value on band(s) {', '.join(map(str, missing))}"
        if hint:
            first = next(iter(hint.values()))
            msg += (f"; border pixels are {first['ratio']:.0%} value {first['value']:g}, "
                    f"consider --set-nodata {first['value']:g}")
        res.add("raster_nodata_missing", "fail", msg,
                details={"bands": missing, "edge_fill": hint}, count=len(missing))
    else:
        note = "nodata declared"
        if masked_bands:
            note += f"; band(s) {', '.join(map(str, masked_bands))} use a mask/alpha band"
        res.add("raster_nodata_missing", "pass", note)

    bad = [(i, nd) for i, nd in enumerate(nodata, start=1) if not nd["fits"]]
    if bad:
        parts = [f"band {i}: {nd['raw'] if nd['raw'] is not None else nd['value']} "
                 f"does not fit {nd['dtype']}" for i, nd in bad]
        res.add("raster_nodata_out_of_range", "fail",
                "nodata value cannot be represented by the data type (" + "; ".join(parts) + ")",
                details={"bands": [i for i, _ in bad]}, count=len(bad))
    else:
        res.add("raster_nodata_out_of_range", "pass", "nodata values fit their data types")


# --------------------------------------------------------------------------- #
# Pixel reads: statistics and per-band checks
# --------------------------------------------------------------------------- #

def _read_shape(width: int, height: int, max_pixels: float):
    total = width * height
    if total <= max_pixels:
        return (height, width), False
    factor = math.sqrt(total / max_pixels)
    return (max(1, int(height / factor)), max(1, int(width / factor))), True


def _border(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] <= 2 or arr.shape[1] <= 2:
        return arr.ravel()
    return np.concatenate([arr[0, :], arr[-1, :], arr[1:-1, 0], arr[1:-1, -1]])


def _dominant_border_value(arr: np.ndarray):
    border = _border(arr)
    if border.size == 0:
        return None, 0.0
    if border.dtype.kind == "f":
        border = border[~np.isnan(border)]
        if border.size == 0:
            return None, 0.0
    values, counts = np.unique(border, return_counts=True)
    k = int(np.argmax(counts))
    return float(values[k]), float(counts[k]) / float(_border(arr).size)


def _is_common_fill(value: float, dtype: str) -> bool:
    dt = np.dtype(dtype)
    candidates = set(_COMMON_FILLS)
    if dt.kind in ("i", "u"):
        info = np.iinfo(dt)
        candidates.update({float(info.min), float(info.max)})
    elif dt.kind == "f":
        candidates.update({float(np.finfo(dt).min), float(np.finfo(dt).max)})
    return any(value == c for c in candidates)


def _band_checks(src, bidx: int, nd: Dict, out_shape, sampled: bool, res: _Results,
                 config: Config, edge_hints: Dict[int, Dict]) -> Dict:
    dtype = src.dtypes[bidx - 1]
    is_float = np.dtype(dtype).kind == "f"
    data = src.read(bidx, out_shape=out_shape)
    mask = src.read_masks(bidx, out_shape=out_shape)
    valid = mask > 0
    nodata = nd["value"] if nd["fits"] else None
    nodata_is_nan = nodata is not None and isinstance(nodata, float) and math.isnan(nodata)

    nan = np.isnan(data) if is_float else np.zeros(data.shape, dtype=bool)
    nan_count = int(nan.sum())
    good = valid & ~nan
    good_count = int(good.sum())
    total = int(data.size)
    if nodata is None:
        nodata_hits = np.zeros(data.shape, dtype=bool)
    elif nodata_is_nan:
        nodata_hits = nan
    else:
        nodata_hits = data == nodata

    stats = {
        "band": bidx,
        "dtype": dtype,
        "read_shape": [int(out_shape[1]), int(out_shape[0])],
        "sampled": sampled,
        "pixel_count": total,
        "valid_count": good_count,
        "nodata_count": int(nodata_hits.sum()),
        "masked_count": int((~valid).sum()),
        "nan_count": nan_count,
        "min": None, "max": None, "mean": None, "std": None,
    }
    if good_count:
        vals = data[good].astype("float64", copy=False)
        stats.update(min=float(vals.min()), max=float(vals.max()),
                     mean=float(vals.mean()), std=float(vals.std()))

    note = " (sampled)" if sampled else ""
    # All-nodata vs empty band.
    if good_count == 0 and total:
        if nodata is not None and bool(np.all(nodata_hits | ~valid)):
            res.add("raster_all_nodata", "fail",
                    f"band {bidx} contains only nodata ({nodata:g}){note}", band=bidx,
                    details={"sampled": sampled})
            res.add("raster_empty_band", "pass", f"band {bidx}: see raster_all_nodata",
                    band=bidx)
        else:
            reason = "all pixels are NaN" if nan_count == total else "all pixels are masked"
            res.add("raster_all_nodata", "pass", f"band {bidx}: no nodata value involved",
                    band=bidx)
            res.add("raster_empty_band", "fail", f"band {bidx} is empty: {reason}{note}",
                    band=bidx, details={"sampled": sampled})
        res.add("raster_constant_band", "skip", f"band {bidx} has no valid data", band=bidx)
    else:
        res.add("raster_all_nodata", "pass", f"band {bidx} has valid data", band=bidx)
        res.add("raster_empty_band", "pass", f"band {bidx} is not empty", band=bidx)
        if stats["min"] == stats["max"]:
            res.add("raster_constant_band", "fail",
                    f"band {bidx} is constant (every valid pixel is {stats['min']:g}){note}",
                    band=bidx, details={"value": stats["min"], "sampled": sampled})
        else:
            res.add("raster_constant_band", "pass", f"band {bidx} varies", band=bidx)

    # NaN in a float band whose nodata is not NaN.
    if is_float:
        if nan_count and not nodata_is_nan:
            res.add("raster_nan_without_nodata", "fail",
                    f"band {bidx} has {nan_count} NaN pixel(s){note} but nodata is "
                    f"{'unset' if nodata is None else format(nodata, 'g')}",
                    band=bidx, details={"nan_count": nan_count, "sampled": sampled},
                    count=nan_count)
        else:
            res.add("raster_nan_without_nodata", "pass", f"band {bidx}: NaN handled",
                    band=bidx)

    # Nodata conflict heuristics.
    _check_conflict(src, bidx, dtype, data, valid, nodata, nodata_hits, res, config,
                    edge_hints, sampled)
    return stats


def _check_conflict(src, bidx, dtype, data, valid, nodata, nodata_hits, res, config,
                    edge_hints, sampled) -> None:
    """
    Two documented heuristics, reported as info by default:

    1. Mask disagreement: the band has nodata AND an alpha band or internal
       mask; more than ``raster_nodata_conflict_ratio`` of the pixels are
       nodata-valued but marked valid by the mask, or the reverse.
    2. Fill mismatch: at least ``raster_edge_fill_ratio`` of the border
       pixels share one common fill value (0, -9999, dtype min/max, ...) that
       differs from the declared nodata.
    """
    issues = []
    details = {"sampled": sampled}
    ratio_limit = _threshold(config, "raster_nodata_conflict_ratio")
    if nodata is not None and _band_has_mask(src, bidx) and data.size:
        disagree = int((nodata_hits != ~valid).sum())
        frac = disagree / data.size
        details["mask_disagreement"] = frac
        if frac > ratio_limit:
            issues.append(f"nodata and the mask/alpha band disagree on {frac:.1%} of pixels")

    value, frac = _dominant_border_value(data)
    edge_limit = _threshold(config, "raster_edge_fill_ratio")
    if value is not None and frac >= edge_limit and _is_common_fill(value, dtype):
        details["edge_fill"] = {"value": value, "ratio": frac}
        if nodata is None:
            edge_hints[bidx] = {"value": value, "ratio": frac}
        elif not same_nodata(value, nodata):
            issues.append(
                f"{frac:.0%} of border pixels are {value:g}, which differs from nodata {nodata:g}"
            )
    if issues:
        res.add("raster_nodata_conflict", "fail", f"band {bidx}: " + "; ".join(issues),
                band=bidx, details=details)
    else:
        res.add("raster_nodata_conflict", "pass", f"band {bidx}: no conflict detected",
                band=bidx, details=details)


# --------------------------------------------------------------------------- #
# COG
# --------------------------------------------------------------------------- #

def _check_cog(src, path, res: _Results) -> Optional[Dict]:
    from geolint.raster.cog import validate_cog

    if src.driver != "GTiff":
        if res.require_cog:
            res.add("raster_cog", "fail", f"not a GeoTIFF (driver {src.driver})")
        else:
            res.add("raster_cog", "skip", f"not a GeoTIFF (driver {src.driver})")
        res.add("raster_cog_uncompressed", "skip", "not a GeoTIFF")
        return None
    try:
        cog = validate_cog(path)
    except Exception as exc:  # noqa: BLE001
        res.add("raster_cog", "error", f"COG validation failed: {exc}")
        return None
    problems = cog["errors"] + cog["warnings"]
    if problems:
        res.add("raster_cog", "fail", "not a valid COG: " + "; ".join(problems),
                details=cog, count=len(problems))
    else:
        layout = cog["details"].get("layout")
        res.add("raster_cog", "pass",
                "valid Cloud Optimized GeoTIFF" + (" (LAYOUT=COG)" if layout == "COG" else ""),
                details=cog)
    if cog["details"].get("compression") is None:
        res.add("raster_cog_uncompressed", "fail", "GeoTIFF is not compressed")
    else:
        res.add("raster_cog_uncompressed", "pass",
                f"compression {cog['details']['compression']}")
    return cog


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def _summarize(items: List[Dict]) -> Dict[str, int]:
    summary = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
    for r in items:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    return summary


def validate_raster(path, config: Optional[Config] = None, *, require_cog: bool = False,
                    cog: bool = True) -> Dict:
    """
    Run every per-file raster check on ``path``.

    Args:
        path: Raster path (anything GDAL can open).
        config: Severity/threshold configuration (defaults when None).
        require_cog: Treat a failing ``raster_cog`` as an error.
        cog: Run the COG layout checks (GeoTIFF only).

    Returns:
        {'file', 'status': 'ok'|'error', 'checks': [...], 'statistics': [...],
         'summary': {...}, 'metadata': {...}}
    """
    if config is None:
        config = default_config()
    label = str(path)
    res = _Results(label, config, require_cog)
    report: Dict = {"file": label, "file_name": Path(label).name, "status": "ok",
                    "checks": res.items, "statistics": [], "metadata": {}}
    try:
        ctx = open_raster(path)
        src = ctx.__enter__()
    except Exception as exc:  # noqa: BLE001
        res.add("raster_unreadable", "fail", f"cannot open raster: {exc}")
        report["status"] = "error"
        report["error"] = str(exc)
        report["summary"] = _summarize(res.items)
        return report
    try:
        if src.count == 0:
            subs = list(getattr(src, "subdatasets", []) or [])
            msg = "raster has no bands"
            if subs:
                msg += f" (container with {len(subs)} subdataset(s); validate those instead)"
            res.add("raster_unreadable", "fail", msg, details={"subdatasets": subs[:20]})
            report["status"] = "error"
            report["summary"] = _summarize(res.items)
            return report
        res.add("raster_unreadable", "pass", f"opened with driver {src.driver}")
        report["metadata"] = {
            "driver": src.driver, "width": src.width, "height": src.height,
            "count": src.count, "dtypes": list(src.dtypes),
            "crs": crs_label(effective_crs(src)),
        }

        _check_georef(src, res, config)

        nodata = _resolve_nodata(src, path)
        report["metadata"]["nodata"] = [nd["value"] if nd["fits"] else nd["raw"]
                                        for nd in nodata]
        max_pixels = _threshold(config, "raster_stats_max_pixels")
        out_shape, sampled = _read_shape(src.width, src.height, max_pixels)
        edge_hints: Dict[int, Dict] = {}
        alpha = set(_alpha_band_indexes(src))
        for bidx in range(1, src.count + 1):
            if bidx in alpha:
                continue
            try:
                report["statistics"].append(
                    _band_checks(src, bidx, nodata[bidx - 1], out_shape, sampled, res,
                                 config, edge_hints)
                )
            except Exception as exc:  # noqa: BLE001
                res.add("raster_empty_band", "error", f"band {bidx} could not be read: {exc}",
                        band=bidx)
        _check_nodata(src, nodata, res, edge_hints)

        if cog:
            _check_cog(src, path, res)
    finally:
        ctx.__exit__(None, None, None)

    report["summary"] = _summarize(res.items)
    return report


# --------------------------------------------------------------------------- #
# Consistency across a set of rasters
# --------------------------------------------------------------------------- #

def _grid_info(path) -> Dict:
    with open_raster(path) as src:
        t = src.transform
        nodata = _resolve_nodata(src, path)
        return {
            "crs": effective_crs(src),
            "transform": t,
            "xres": abs(t.a), "yres": abs(t.e),
            "rotated": t.b != 0 or t.d != 0,
            "dtypes": tuple(src.dtypes),
            "count": src.count,
            "nodata": tuple(nd["value"] for nd in nodata),
        }


def _rel_diff(a: float, b: float) -> float:
    m = max(abs(a), abs(b))
    return abs(a - b) / m if m else 0.0


def check_consistency(paths: Sequence, config: Optional[Config] = None) -> Dict:
    """
    Check that a set of rasters shares CRS, resolution, dtype, band count,
    nodata, and pixel grid alignment (origins differ by whole pixels).

    The first readable file is the reference. Every mismatch is reported as a
    failed result on the mismatching file.
    """
    if config is None:
        config = default_config()
    res_tol = _threshold(config, "raster_resolution_tolerance")
    align_tol = _threshold(config, "raster_alignment_tolerance")

    infos = []
    for p in paths:
        try:
            infos.append((str(p), _grid_info(p)))
        except Exception:  # noqa: BLE001 - unreadable files are reported per file
            continue

    results: List[Dict] = []
    aspects = ("crs", "resolution", "dtype", "band_count", "nodata", "alignment")
    failed = {a: False for a in aspects}

    if len(infos) < 2:
        return {"reference": infos[0][0] if infos else None, "file_count": len(infos),
                "checks": [], "consistent": True,
                "note": "fewer than two readable rasters; nothing to compare"}

    ref_path, ref = infos[0]

    def fail(aspect, path, message, details=None):
        cid = f"raster_consistency_{aspect}"
        failed[aspect] = True
        sink = _Results(path, config, False)
        sink.add(cid, "fail", message, details=details)
        results.extend(sink.items)

    for path, info in infos[1:]:
        name = Path(path).name
        if not _same_crs(info["crs"], ref["crs"]):
            fail("crs", path, f"{name}: CRS {crs_label(info['crs'])} differs from reference "
                              f"{crs_label(ref['crs'])}")
        res_ok = (_rel_diff(info["xres"], ref["xres"]) <= res_tol
                  and _rel_diff(info["yres"], ref["yres"]) <= res_tol)
        if not res_ok:
            fail("resolution", path,
                 f"{name}: resolution {info['xres']:g} x {info['yres']:g} differs from "
                 f"reference {ref['xres']:g} x {ref['yres']:g}")
        if info["dtypes"] != ref["dtypes"]:
            fail("dtype", path, f"{name}: data type {list(info['dtypes'])} differs from "
                                f"reference {list(ref['dtypes'])}")
        if info["count"] != ref["count"]:
            fail("band_count", path, f"{name}: {info['count']} band(s), reference has "
                                     f"{ref['count']}")
        if len(info["nodata"]) != len(ref["nodata"]) or not all(
                same_nodata(a, b) for a, b in zip(info["nodata"], ref["nodata"])):
            fail("nodata", path, f"{name}: nodata {list(info['nodata'])} differs from "
                                 f"reference {list(ref['nodata'])}")
        rotated = info["rotated"] or ref["rotated"]
        if res_ok and _same_crs(info["crs"], ref["crs"]) and not rotated:
            dx = (info["transform"].c - ref["transform"].c) / ref["xres"] if ref["xres"] else 0
            dy = (info["transform"].f - ref["transform"].f) / ref["yres"] if ref["yres"] else 0
            off_x = abs(dx - round(dx))
            off_y = abs(dy - round(dy))
            if off_x > align_tol or off_y > align_tol:
                fail("alignment", path,
                     f"{name}: pixel grid is offset from the reference by "
                     f"({off_x:.3f}, {off_y:.3f}) pixels",
                     details={"offset_pixels": [off_x, off_y]})

    for aspect in aspects:
        if not failed[aspect]:
            sink = _Results(ref_path, config, False)
            sink.add(f"raster_consistency_{aspect}", "pass",
                     f"all {len(infos)} rasters agree on {aspect.replace('_', ' ')}")
            results.extend(sink.items)

    return {
        "reference": ref_path,
        "file_count": len(infos),
        "checks": results,
        "consistent": not any(failed.values()),
    }


def _same_crs(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return a == b
    except Exception:  # noqa: BLE001
        return a.to_wkt() == b.to_wkt()

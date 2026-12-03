"""
ISO 19157 data quality measures computed against reference data.

- Completeness (ISO 19157 clause 7.3.1): omission (reference features with no
  counterpart in the dataset) and commission (dataset features with no
  counterpart in the reference, including surplus duplicates). Features are
  paired one-to-one, either by a key column or spatially within a tolerance.
  Rates follow ISO 19157 measures 7 ("rate of missing items") and 3 ("rate of
  excess items"): both are relative to the number of reference features.
- Positional accuracy (ISO 19157 clause 7.3.4, absolute external accuracy)
  against surveyed control points, reported as RMSE_x, RMSE_y, RMSE_r and the
  NSSDA horizontal accuracy at the 95% confidence level (FGDC-STD-007.3-1998).

Distances are in metres: geographic or non-metre CRSs are reprojected to a
local UTM zone first and the report says so.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

from geolint.core.diff import crs_label, json_safe

NSSDA_FACTOR_CIRCULAR = 1.7308   # Accuracy_r = 1.7308 * RMSE_r when RMSE_x == RMSE_y
NSSDA_FACTOR_ELLIPTICAL = 2.4477  # Accuracy_r ~ 2.4477 * 0.5 * (RMSE_x + RMSE_y)
# RMSE_x and RMSE_y are treated as equal when they differ by at most 1%.
# The two NSSDA formulas agree closely in that range (they coincide exactly
# at equality), so the choice of threshold has negligible effect.
NSSDA_EQUAL_REL_TOL = 0.01
NSSDA_MIN_RATIO = 0.6            # approximation valid for 0.6 < min/max < 1.0
NSSDA_MIN_POINTS = 20            # NSSDA recommends at least 20 check points


# ---------------------------------------------------------------------------
# CRS handling
# ---------------------------------------------------------------------------

def _is_metric(crs) -> bool:
    if crs is None or not crs.is_projected:
        return False
    try:
        unit = (crs.axis_info[0].unit_name or "").lower()
    except Exception:
        return False
    return unit in ("metre", "meter", "metres", "meters", "m")


def to_metric_crs(
    primary: gpd.GeoDataFrame,
    others: List[gpd.GeoDataFrame],
) -> Tuple[gpd.GeoDataFrame, List[gpd.GeoDataFrame], Dict]:
    """
    Bring ``primary`` and ``others`` into one CRS measured in metres.

    - If ``primary`` already has a projected metre-based CRS it is kept and the
      others are reprojected to it when needed.
    - If it is geographic or uses other units, everything is reprojected to the
      local UTM zone estimated from ``primary``'s extent.
    - Missing CRSs cannot be checked: coordinates are assumed to be metres and
      a note is added.
    """
    info: Dict = {"input": crs_label(primary.crs), "working": None,
                  "reprojected": False, "notes": []}
    crs_list = [primary.crs] + [o.crs for o in others]
    if all(c is None for c in crs_list):
        info["notes"].append("No CRS on any input; coordinates assumed to be in metres.")
        return primary, others, info
    if any(c is None for c in crs_list):
        info["notes"].append(
            "Some inputs have no CRS; they were assumed to share the CRS of the others."
        )
        ref = next(c for c in crs_list if c is not None)
        primary = primary if primary.crs is not None else primary.set_crs(ref)
        others = [o if o.crs is not None else o.set_crs(ref) for o in others]

    target = primary.crs
    if not _is_metric(target):
        candidates = [d for d in [primary] + list(others)
                      if not d.empty and not d.geometry.is_empty.all()]
        if not candidates:
            info["notes"].append("Inputs contain no geometries; no reprojection done.")
            info["working"] = crs_label(target)
            return primary, others, info
        src = candidates[0]
        try:
            target = src.estimate_utm_crs()
        except Exception as exc:
            raise ValueError(
                f"Cannot determine a metric CRS for {crs_label(primary.crs)}: {exc}"
            ) from exc
        info["notes"].append(
            f"{crs_label(primary.crs)} is not a projected metre-based CRS; data was "
            f"reprojected to {crs_label(target)} ({target.name}) so distances are in metres."
        )
    out_primary = primary if primary.crs.equals(target) else primary.to_crs(target)
    out_others = []
    for o in others:
        if o.crs.equals(target):
            out_others.append(o)
        else:
            out_others.append(o.to_crs(target))
    info["reprojected"] = any(
        not d.crs.equals(target) for d in [primary] + list(others)
    )
    info["working"] = crs_label(target)
    return out_primary, out_others, info


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------

def _rate(n: int, d: int) -> Optional[float]:
    return (n / d) if d else None


def _greedy_spatial_pairs(ref_geoms, ds_geoms, tolerance: float):
    """One-to-one pairs with Hausdorff distance <= tolerance, closest first."""
    ok_r = ~(shapely.is_missing(ref_geoms) | shapely.is_empty(ref_geoms))
    ok_d = ~(shapely.is_missing(ds_geoms) | shapely.is_empty(ds_geoms))
    r_idx = np.nonzero(ok_r)[0]
    d_idx = np.nonzero(ok_d)[0]
    if len(r_idx) == 0 or len(d_idx) == 0:
        return []
    tree = shapely.STRtree(ds_geoms[d_idx])
    qi, ti = tree.query(ref_geoms[r_idx], predicate="dwithin", distance=tolerance)
    if len(qi) == 0:
        return []
    hd = shapely.hausdorff_distance(ref_geoms[r_idx][qi], ds_geoms[d_idx][ti])
    keep = hd <= tolerance
    qi, ti, hd = qi[keep], ti[keep], hd[keep]
    order = np.lexsort((ti, qi, hd))
    used_r, used_d, pairs = set(), set(), []
    for k in order:
        r, d = int(r_idx[qi[k]]), int(d_idx[ti[k]])
        if r in used_r or d in used_d:
            continue
        used_r.add(r)
        used_d.add(d)
        pairs.append((r, d, float(hd[k])))
    return pairs


def completeness(
    dataset: gpd.GeoDataFrame,
    reference: gpd.GeoDataFrame,
    *,
    key: Optional[str] = None,
    match_tolerance: Optional[float] = None,
    sample_size: int = 20,
) -> Dict:
    """
    ISO 19157 completeness (omission and commission) of ``dataset``.

    Args:
        dataset: Dataset under evaluation.
        reference: Reference ("universe of discourse") dataset.
        key: Optional column present in both; features are paired one-to-one per
            key value. Duplicate keys beyond the first pairing count as excess
            (commission) or missing (omission) items. Null keys never match.
        match_tolerance: For spatial matching, maximum Hausdorff distance in
            metres between paired features (default 0: geometries must coincide).
        sample_size: Number of example indices listed for each category.
    """
    dataset = dataset.reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    n_ref, n_ds = len(reference), len(dataset)
    result: Dict = {"reference_count": n_ref, "dataset_count": n_ds,
                    "method": "key" if key else "spatial", "key": key}
    notes: List[str] = []

    if key:
        missing = [n for n, df in (("dataset", dataset), ("reference", reference))
                   if key not in df.columns]
        if missing:
            raise ValueError(f"Key column '{key}' not found in {' and '.join(missing)}")
        rk = reference[key]
        dk = dataset[key]
        r_null = rk.isna().to_numpy()
        d_null = dk.isna().to_numpy()
        # Occurrence number within each key: the k-th occurrence in the
        # reference pairs with the k-th occurrence in the dataset.
        rk_v = rk[~r_null].reset_index(drop=True)
        dk_v = dk[~d_null].reset_index(drop=True)
        r_pairs = pd.DataFrame({"k": rk_v.astype(object),
                                "occ": rk_v.groupby(rk_v).cumcount().to_numpy(),
                                "r": np.nonzero(~r_null)[0]})
        d_pairs = pd.DataFrame({"k": dk_v.astype(object),
                                "occ": dk_v.groupby(dk_v).cumcount().to_numpy(),
                                "d": np.nonzero(~d_null)[0]})
        merged = r_pairs.merge(d_pairs, on=["k", "occ"], how="inner")
        matched_r = set(merged["r"].tolist())
        matched_d = set(merged["d"].tolist())
        result["null_keys"] = {"reference": int(r_null.sum()), "dataset": int(d_null.sum())}
        result["duplicate_key_rows"] = {
            "reference": int(rk[~r_null].duplicated(keep=False).sum()),
            "dataset": int(dk[~d_null].duplicated(keep=False).sum()),
        }
        if r_null.any() or d_null.any():
            notes.append("Features with a null key cannot be matched and count as "
                         "omitted (reference) or excess (dataset) items.")
        result["match_tolerance"] = None
    else:
        tol = 0.0 if match_tolerance is None else float(match_tolerance)
        if tol < 0 or math.isnan(tol):
            raise ValueError("match_tolerance must be a non-negative number")
        dataset_m, (reference_m,), crs_info = to_metric_crs(dataset, [reference])
        result["crs"] = crs_info
        notes.extend(crs_info["notes"])
        rg = np.asarray(reference_m.geometry.values, dtype=object)
        dg = np.asarray(dataset_m.geometry.values, dtype=object)
        pairs = _greedy_spatial_pairs(rg, dg, tol)
        matched_r = {r for r, _, _ in pairs}
        matched_d = {d for _, d, _ in pairs}
        result["match_tolerance"] = tol
        if pairs:
            dists = np.array([h for _, _, h in pairs])
            result["match_distance"] = {"mean": float(dists.mean()), "max": float(dists.max())}

    omitted = [i for i in range(n_ref) if i not in matched_r]
    excess = [i for i in range(n_ds) if i not in matched_d]
    matched = len(matched_r)
    result.update({
        "matched": matched,
        "omission": {
            "count": len(omitted),
            "rate": _rate(len(omitted), n_ref),
            "sample_reference_indices": omitted[:sample_size],
        },
        "commission": {
            "count": len(excess),
            "rate": _rate(len(excess), n_ref),
            "sample_dataset_indices": excess[:sample_size],
        },
        "completeness_rate": _rate(matched, n_ref),
        "notes": notes,
    })
    if key:
        result["omission"]["sample_keys"] = [json_safe(reference[key].iat[i])
                                             for i in omitted[:sample_size]]
        result["commission"]["sample_keys"] = [json_safe(dataset[key].iat[i])
                                               for i in excess[:sample_size]]
    return result


# ---------------------------------------------------------------------------
# Positional accuracy
# ---------------------------------------------------------------------------

def nssda_horizontal_accuracy(rmse_x: float, rmse_y: float) -> Dict:
    """
    NSSDA horizontal accuracy at 95% confidence (FGDC-STD-007.3-1998, App. 3-A).

    Case 1 (RMSE_x == RMSE_y): Accuracy_r = 1.7308 * RMSE_r.
    Case 2 (RMSE_x != RMSE_y, 0.6 < RMSE_min/RMSE_max < 1.0):
        Accuracy_r ~= 2.4477 * 0.5 * (RMSE_x + RMSE_y).
    Outside that ratio range the approximation is unreliable; the value is
    still computed with the Case 2 formula and flagged.
    """
    rmse_r = math.hypot(rmse_x, rmse_y)
    hi, lo = max(rmse_x, rmse_y), min(rmse_x, rmse_y)
    ratio = (lo / hi) if hi > 0 else 1.0
    if hi == 0 or math.isclose(rmse_x, rmse_y, rel_tol=NSSDA_EQUAL_REL_TOL):
        return {"accuracy_95": NSSDA_FACTOR_CIRCULAR * rmse_r,
                "method": "circular (1.7308 * RMSE_r)",
                "rmse_ratio": ratio, "approximation_valid": True}
    return {"accuracy_95": NSSDA_FACTOR_ELLIPTICAL * 0.5 * (rmse_x + rmse_y),
            "method": "elliptical approximation (2.4477 * 0.5 * (RMSE_x + RMSE_y))",
            "rmse_ratio": ratio, "approximation_valid": ratio > NSSDA_MIN_RATIO}


def _vertex_table(gdf: gpd.GeoDataFrame):
    """All vertices as (coords array, owning feature position array)."""
    geoms = np.asarray(gdf.geometry.values, dtype=object)
    if len(geoms) == 0:
        return np.empty((0, 2)), np.empty(0, dtype=np.int64)
    coords, owner = shapely.get_coordinates(geoms, return_index=True)
    return coords, owner


def positional_accuracy(
    dataset: gpd.GeoDataFrame,
    control_points: gpd.GeoDataFrame,
    *,
    key: Optional[str] = None,
    match_tolerance: Optional[float] = None,
    sample_size: int = 20,
) -> Dict:
    """
    Absolute horizontal positional accuracy of ``dataset`` against control points.

    Each control point is paired with the nearest dataset point or vertex
    (within ``match_tolerance`` metres when given), or, with ``key``, with the
    nearest vertex of the dataset feature that has the same key value. Errors
    are dataset position minus control position.
    """
    dataset = dataset.reset_index(drop=True)
    control_points = control_points.reset_index(drop=True)
    if match_tolerance is not None:
        match_tolerance = float(match_tolerance)
        if match_tolerance < 0 or math.isnan(match_tolerance):
            raise ValueError("match_tolerance must be a non-negative number")

    ctrl_types = set(control_points.geom_type.dropna().unique())
    if ctrl_types - {"Point"}:
        raise ValueError(
            f"Control points must be Point geometries (found {', '.join(sorted(ctrl_types))})"
        )

    control_m, (dataset_m,), crs_info = to_metric_crs(control_points, [dataset])
    notes = list(crs_info["notes"])

    ctrl_geoms = np.asarray(control_m.geometry.values, dtype=object)
    ctrl_ok = ~(shapely.is_missing(ctrl_geoms) | shapely.is_empty(ctrl_geoms))
    cx = np.full(len(ctrl_geoms), np.nan)
    cy = np.full(len(ctrl_geoms), np.nan)
    if ctrl_ok.any():
        cx[ctrl_ok] = shapely.get_x(ctrl_geoms[ctrl_ok])
        cy[ctrl_ok] = shapely.get_y(ctrl_geoms[ctrl_ok])

    coords, owner = _vertex_table(dataset_m)
    match_feature = np.full(len(ctrl_geoms), -1, dtype=np.int64)
    mx = np.full(len(ctrl_geoms), np.nan)
    my = np.full(len(ctrl_geoms), np.nan)
    unmatched_reason: Dict[int, str] = {}

    if key:
        missing = [n for n, df in (("dataset", dataset), ("control points", control_points))
                   if key not in df.columns]
        if missing:
            raise ValueError(f"Key column '{key}' not found in {' and '.join(missing)}")
        dk = dataset[key]
        dup = dk.duplicated(keep=False) & dk.notna()
        lookup = {v: i for i, v in enumerate(dk) if pd.notna(v) and not dup.iat[i]}
        dup_keys = set(dk[dup].tolist())
        # Group vertices per feature once.
        order = np.argsort(owner, kind="stable")
        starts = np.searchsorted(owner[order], np.arange(len(dataset) + 1))
        for i, kv in enumerate(control_points[key]):
            if not ctrl_ok[i]:
                unmatched_reason[i] = "empty control geometry"
                continue
            if pd.isna(kv):
                unmatched_reason[i] = "null key"
                continue
            if kv in dup_keys:
                unmatched_reason[i] = "duplicate key in dataset"
                continue
            f = lookup.get(kv)
            if f is None:
                unmatched_reason[i] = "key not found in dataset"
                continue
            vs = coords[order[starts[f]:starts[f + 1]]]
            if len(vs) == 0:
                unmatched_reason[i] = "dataset feature has no coordinates"
                continue
            d2 = (vs[:, 0] - cx[i]) ** 2 + (vs[:, 1] - cy[i]) ** 2
            j = int(np.argmin(d2))
            if match_tolerance is not None and math.sqrt(d2[j]) > match_tolerance:
                unmatched_reason[i] = "beyond match tolerance"
                continue
            match_feature[i] = f
            mx[i], my[i] = vs[j, 0], vs[j, 1]
    else:
        idx = np.nonzero(ctrl_ok)[0]
        for i in np.nonzero(~ctrl_ok)[0]:
            unmatched_reason[int(i)] = "empty control geometry"
        if len(coords) and len(idx):
            tree = shapely.STRtree(shapely.points(coords))
            kwargs = {"return_distance": False, "all_matches": False}
            if match_tolerance is not None:
                kwargs["max_distance"] = match_tolerance
            q, t = tree.query_nearest(ctrl_geoms[idx], **kwargs)
            for qi, ti in zip(q, t):
                c = int(idx[qi])
                match_feature[c] = int(owner[ti])
                mx[c], my[c] = coords[ti, 0], coords[ti, 1]
        for i in idx:
            if match_feature[i] < 0:
                unmatched_reason[int(i)] = ("beyond match tolerance" if len(coords)
                                            else "dataset has no coordinates")

    matched = match_feature >= 0
    n = int(matched.sum())
    result: Dict = {
        "control_point_count": int(len(control_points)),
        "matched_count": n,
        "unmatched_count": int(len(control_points) - n),
        "method": "key" if key else "nearest_vertex",
        "key": key,
        "match_tolerance": match_tolerance,
        "units": "metre",
        "crs": crs_info,
    }
    if unmatched_reason:
        reasons: Dict[str, int] = {}
        for r in unmatched_reason.values():
            reasons[r] = reasons.get(r, 0) + 1
        result["unmatched_reasons"] = reasons
        result["sample_unmatched_indices"] = sorted(unmatched_reason)[:sample_size]

    if n == 0:
        notes.append("No control point could be matched; accuracy cannot be computed.")
        result.update({"rmse_x": None, "rmse_y": None, "rmse_r": None,
                       "nssda": None, "max_error": None, "notes": notes})
        return result

    dx = mx[matched] - cx[matched]
    dy = my[matched] - cy[matched]
    dr = np.hypot(dx, dy)
    rmse_x = float(np.sqrt(np.mean(dx ** 2)))
    rmse_y = float(np.sqrt(np.mean(dy ** 2)))
    rmse_r = float(math.hypot(rmse_x, rmse_y))
    nssda = nssda_horizontal_accuracy(rmse_x, rmse_y)
    if not nssda["approximation_valid"]:
        notes.append(
            f"RMSE_min/RMSE_max = {nssda['rmse_ratio']:.3f} is outside the NSSDA "
            "approximation range (0.6 to 1.0); treat accuracy_95 as indicative only."
        )
    if n < NSSDA_MIN_POINTS:
        notes.append(f"Only {n} matched control points; NSSDA recommends at least "
                     f"{NSSDA_MIN_POINTS}.")

    ctrl_pos = np.nonzero(matched)[0]
    worst = np.argsort(-dr)[:sample_size]
    result.update({
        "rmse_x": rmse_x,
        "rmse_y": rmse_y,
        "rmse_r": rmse_r,
        "mean_dx": float(dx.mean()),
        "mean_dy": float(dy.mean()),
        "mean_error": float(dr.mean()),
        "max_error": float(dr.max()),
        "nssda": nssda,
        "worst": [
            {"control_index": int(ctrl_pos[k]), "dataset_index": int(match_feature[ctrl_pos[k]]),
             "dx": float(dx[k]), "dy": float(dy[k]), "error": float(dr[k]),
             **({"key": json_safe(control_points[key].iat[int(ctrl_pos[k])])} if key else {})}
            for k in worst
        ],
        "notes": notes,
    })
    return result


# ---------------------------------------------------------------------------
# Combined report and formatting
# ---------------------------------------------------------------------------

def quality_report(
    dataset: gpd.GeoDataFrame,
    *,
    reference: Optional[gpd.GeoDataFrame] = None,
    control_points: Optional[gpd.GeoDataFrame] = None,
    key: Optional[str] = None,
    control_key: Optional[str] = None,
    match_tolerance: Optional[float] = None,
) -> Dict:
    """Run the requested ISO 19157 measures and return one JSON-ready dict."""
    if reference is None and control_points is None:
        raise ValueError("Provide a reference dataset and/or control points")
    report: Dict = {"standard": "ISO 19157", "dataset_count": int(len(dataset))}
    if reference is not None:
        report["completeness"] = completeness(
            dataset, reference, key=key, match_tolerance=match_tolerance)
    if control_points is not None:
        report["positional_accuracy"] = positional_accuracy(
            dataset, control_points, key=control_key, match_tolerance=match_tolerance)
    return report


def _fmt(v, digits: int = 3, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    if pct:
        return f"{v * 100:.2f}%"
    return f"{round(v, digits) + 0.0:.{digits}f}"


def format_quality_text(report: Dict) -> str:
    """Human-readable table of a quality report."""
    lines = ["Data quality (ISO 19157):"]
    comp = report.get("completeness")
    if comp:
        how = f"matched by key '{comp['key']}'" if comp["method"] == "key" else (
            f"spatial match, tolerance {comp['match_tolerance']} m")
        lines.append(f"  Completeness ({how})")
        lines.append(f"    {'Measure':<26}{'Count':>10}{'Rate':>12}")
        lines.append(f"    {'Reference features':<26}{comp['reference_count']:>10}{'':>12}")
        lines.append(f"    {'Dataset features':<26}{comp['dataset_count']:>10}{'':>12}")
        lines.append(f"    {'Matched':<26}{comp['matched']:>10}"
                     f"{_fmt(comp['completeness_rate'], pct=True):>12}")
        lines.append(f"    {'Omission (missing)':<26}{comp['omission']['count']:>10}"
                     f"{_fmt(comp['omission']['rate'], pct=True):>12}")
        lines.append(f"    {'Commission (excess)':<26}{comp['commission']['count']:>10}"
                     f"{_fmt(comp['commission']['rate'], pct=True):>12}")
        for n in comp.get("notes", []):
            lines.append(f"    Note: {n}")
    pa = report.get("positional_accuracy")
    if pa:
        lines.append(f"  Positional accuracy ({pa['matched_count']} of "
                     f"{pa['control_point_count']} control points matched, metres)")
        if pa.get("rmse_r") is not None:
            rows = [
                ("RMSE_x", pa["rmse_x"]),
                ("RMSE_y", pa["rmse_y"]),
                ("RMSE_r", pa["rmse_r"]),
                ("NSSDA accuracy (95%)", pa["nssda"]["accuracy_95"]),
                ("Mean error", pa["mean_error"]),
                ("Max error", pa["max_error"]),
                ("Mean dx (bias)", pa["mean_dx"]),
                ("Mean dy (bias)", pa["mean_dy"]),
            ]
            for label, v in rows:
                lines.append(f"    {label:<26}{_fmt(v):>12}")
            lines.append(f"    NSSDA method: {pa['nssda']['method']}")
        if pa.get("unmatched_reasons"):
            for r, c in pa["unmatched_reasons"].items():
                lines.append(f"    Unmatched: {c} ({r})")
        for n in pa.get("notes", []):
            lines.append(f"    Note: {n}")
    return "\n".join(lines)

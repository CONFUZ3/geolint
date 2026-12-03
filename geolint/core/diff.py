"""
Feature-level comparison of two versions of a vector dataset.

``diff_datasets(old, new, ...)`` matches features between an OLD and a NEW
GeoDataFrame and classifies each one as added, removed, modified (geometry,
attributes or both) or unchanged. It also reports schema changes, CRS changes
and the feature count delta.

Matching strategy:

- With ``key``: features are paired by the value of a key column. Rows whose
  key is null, or whose key value occurs more than once on either side, cannot
  be paired unambiguously. They are set aside, reported under ``key_issues``,
  and then matched among themselves by geometry (the same strategy as below).
- Without ``key``: features are paired by exact geometry first (normalized WKB,
  so vertex order / ring start do not matter), then the leftovers are paired by
  geometry within ``geom_tolerance`` using an STRtree candidate search and the
  Hausdorff distance, closest pairs first, one-to-one.

``geom_tolerance`` is also the noise threshold for geometry changes: a matched
pair whose Hausdorff distance is at most the tolerance counts as geometrically
unchanged.

All indices in the report are positional (0..n-1) in the input frames.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

DEFAULT_SAMPLE_SIZE = 20


# ---------------------------------------------------------------------------
# Small shared helpers (also used by quality.py and edgematch.py)
# ---------------------------------------------------------------------------

def json_safe(value):
    """Convert numpy / pandas scalars and geometries to JSON-friendly values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        try:
            return pd.Timestamp(value).isoformat()
        except Exception:
            return str(value)
    if isinstance(value, shapely.Geometry):
        return value.wkt
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def crs_label(crs) -> Optional[str]:
    """Short human label for a CRS ('EPSG:4326' when possible)."""
    if crs is None:
        return None
    try:
        epsg = crs.to_epsg()
        if epsg:
            return f"EPSG:{epsg}"
    except Exception:
        pass
    try:
        return crs.to_string()
    except Exception:
        return str(crs)


def attribute_columns(gdf: gpd.GeoDataFrame) -> List[str]:
    """Non-geometry column names of a GeoDataFrame, in order."""
    geom_name = getattr(gdf, "_geometry_column_name", None)
    cols = []
    for c in gdf.columns:
        if c == geom_name:
            continue
        if isinstance(gdf[c].dtype, gpd.array.GeometryDtype):
            continue
        cols.append(c)
    return cols


def dtype_kind(dtype) -> str:
    """Coarse type family of a pandas dtype: integer, float, boolean, datetime, text."""
    t = pd.api.types
    try:
        if t.is_bool_dtype(dtype):
            return "boolean"
        if t.is_integer_dtype(dtype):
            return "integer"
        if t.is_float_dtype(dtype):
            return "float"
        if t.is_datetime64_any_dtype(dtype):
            return "datetime"
        if t.is_string_dtype(dtype) or t.is_object_dtype(dtype):
            return "text"
    except Exception:
        pass
    return str(dtype)


def normalized_wkb(geoms) -> np.ndarray:
    """Normalized WKB per geometry (None for null), order independent."""
    arr = np.asarray(geoms, dtype=object)
    if len(arr) == 0:
        return np.empty(0, dtype=object)
    return shapely.to_wkb(shapely.normalize(arr))


def values_equal(a: Sequence, b: Sequence) -> np.ndarray:
    """Element-wise equality treating two nulls as equal and never raising."""
    sa = pd.Series(list(a), dtype=object)
    sb = pd.Series(list(b), dtype=object)
    na_a = sa.isna().to_numpy()
    na_b = sb.isna().to_numpy()
    try:
        eq = (sa == sb).fillna(False).to_numpy(dtype=bool)
    except Exception:
        eq = np.array([_scalar_eq(x, y) for x, y in zip(sa, sb)], dtype=bool)
    eq = np.where(na_a | na_b, na_a & na_b, eq)
    return eq


def _scalar_eq(x, y) -> bool:
    try:
        r = x == y
        if isinstance(r, (bool, np.bool_)):
            return bool(r)
        return bool(np.all(r))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class DiffResult:
    """Outcome of ``diff_datasets``: JSON-ready ``report`` plus per-feature pairs."""

    report: Dict
    old: gpd.GeoDataFrame
    new: gpd.GeoDataFrame
    added: List[int] = field(default_factory=list)            # new positions
    removed: List[int] = field(default_factory=list)          # old positions
    modified: List[Dict] = field(default_factory=list)        # pair records
    unchanged: List[Tuple[int, int]] = field(default_factory=list)
    key: Optional[str] = None

    @property
    def has_changes(self) -> bool:
        return bool(self.report.get("has_changes"))

    def changes_layer(self) -> gpd.GeoDataFrame:
        """GeoDataFrame of changed features with a ``change_type`` column."""
        return build_changes_layer(self)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _row_hashes(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """Hash each row's attribute values (used to break ties among duplicates)."""
    if not cols or len(df) == 0:
        return np.zeros(len(df), dtype=np.uint64)
    try:
        return pd.util.hash_pandas_object(df[cols].astype(str), index=False).to_numpy()
    except Exception:
        return np.zeros(len(df), dtype=np.uint64)


def _match_exact_geometry(
    old_pos: np.ndarray,
    new_pos: np.ndarray,
    old_wkb: np.ndarray,
    new_wkb: np.ndarray,
    old_hash: np.ndarray,
    new_hash: np.ndarray,
) -> List[Tuple[int, int]]:
    """
    Pair features whose normalized WKB is identical.

    Duplicate geometries are paired one-to-one, preferring pairs that also have
    identical attributes, then in positional order. Null geometries form their
    own group and are paired the same way.
    """
    groups_new: Dict[object, List[int]] = defaultdict(list)
    for p in new_pos:
        groups_new[new_wkb[p]].append(int(p))
    groups_old: Dict[object, List[int]] = defaultdict(list)
    for p in old_pos:
        groups_old[old_wkb[p]].append(int(p))

    pairs: List[Tuple[int, int]] = []
    for g, olds in groups_old.items():
        news = groups_new.get(g)
        if not news:
            continue
        if len(olds) == 1 and len(news) == 1:
            pairs.append((olds[0], news[0]))
            continue
        # Prefer attribute-identical pairs among duplicates.
        by_hash: Dict[int, deque] = defaultdict(deque)
        for n in news:
            by_hash[int(new_hash[n])].append(n)
        used_new = set()
        rest_old = []
        for o in olds:
            q = by_hash.get(int(old_hash[o]))
            if q:
                n = q.popleft()
                used_new.add(n)
                pairs.append((o, n))
            else:
                rest_old.append(o)
        rest_new = [n for n in news if n not in used_new]
        pairs.extend(zip(rest_old, rest_new))
    return pairs


def _match_within_tolerance(
    old_pos: np.ndarray,
    new_pos: np.ndarray,
    old_geoms: np.ndarray,
    new_geoms: np.ndarray,
    tolerance: float,
) -> List[Tuple[int, int, float]]:
    """
    Pair features whose Hausdorff distance is <= tolerance, closest first.

    Candidates come from an STRtree ``dwithin`` query so the cost scales with
    the number of nearby pairs, not n*m.
    """
    if tolerance is None or tolerance <= 0 or len(old_pos) == 0 or len(new_pos) == 0:
        return []
    og = old_geoms[old_pos]
    ng = new_geoms[new_pos]
    ok_o = ~(shapely.is_missing(og) | shapely.is_empty(og))
    ok_n = ~(shapely.is_missing(ng) | shapely.is_empty(ng))
    old_pos, og = old_pos[ok_o], og[ok_o]
    new_pos, ng = new_pos[ok_n], ng[ok_n]
    if len(old_pos) == 0 or len(new_pos) == 0:
        return []

    tree = shapely.STRtree(ng)
    qi, ti = tree.query(og, predicate="dwithin", distance=tolerance)
    if len(qi) == 0:
        return []
    hd = shapely.hausdorff_distance(og[qi], ng[ti])
    keep = hd <= tolerance
    qi, ti, hd = qi[keep], ti[keep], hd[keep]
    order = np.lexsort((ti, qi, hd))
    used_o, used_n = set(), set()
    pairs = []
    for k in order:
        o, n = int(qi[k]), int(ti[k])
        if o in used_o or n in used_n:
            continue
        used_o.add(o)
        used_n.add(n)
        pairs.append((int(old_pos[o]), int(new_pos[n]), float(hd[k])))
    return pairs


def _geometry_match(
    old_pos: np.ndarray,
    new_pos: np.ndarray,
    old_wkb, new_wkb, old_geoms, new_geoms, old_hash, new_hash, tolerance,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, float]]]:
    exact = _match_exact_geometry(old_pos, new_pos, old_wkb, new_wkb, old_hash, new_hash)
    used_o = {o for o, _ in exact}
    used_n = {n for _, n in exact}
    rest_o = np.array([p for p in old_pos if int(p) not in used_o], dtype=np.int64)
    rest_n = np.array([p for p in new_pos if int(p) not in used_n], dtype=np.int64)
    tol = _match_within_tolerance(rest_o, rest_n, old_geoms, new_geoms, tolerance)
    return exact, tol


def _normalize_keys(old_keys: pd.Series, new_keys: pd.Series, warnings: List[str]):
    """Make key values comparable across sides (numeric vs text keys)."""
    num_o = pd.api.types.is_numeric_dtype(old_keys.dtype)
    num_n = pd.api.types.is_numeric_dtype(new_keys.dtype)
    if num_o != num_n:
        warnings.append(
            f"Key column has different types (old {old_keys.dtype}, new {new_keys.dtype}); "
            "keys were compared as text."
        )

        def to_text(s):
            def conv(v):
                if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
                    return None
                if isinstance(v, (float, np.floating)) and float(v).is_integer():
                    return str(int(v))
                return str(v)
            return s.map(conv).astype(object)

        return to_text(old_keys), to_text(new_keys)
    return old_keys.astype(object), new_keys.astype(object)


def _key_partition(keys: pd.Series):
    """Split positions into (unique-key mask, null mask, duplicate mask)."""
    null = keys.isna().to_numpy()
    dup = keys.duplicated(keep=False).to_numpy() & ~null
    unique = ~null & ~dup
    return unique, null, dup


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def diff_datasets(
    old: gpd.GeoDataFrame,
    new: gpd.GeoDataFrame,
    *,
    key: Optional[str] = None,
    geom_tolerance: float = 0.0,
    ignore_columns: Optional[Iterable[str]] = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> DiffResult:
    """
    Compare two GeoDataFrames feature by feature.

    Args:
        old: The earlier version of the dataset.
        new: The later version of the dataset.
        key: Optional column used to pair features (must exist on both sides).
        geom_tolerance: Distance (in the OLD dataset's CRS units) below which a
            geometry difference is ignored; also used for tolerant matching
            when no key is given. 0 means exact comparison only.
        ignore_columns: Columns excluded from attribute and schema comparison.
        sample_size: Maximum number of example features listed per category.

    Returns:
        A DiffResult whose ``report`` is a JSON-serialisable dict.

    Raises:
        ValueError: If ``key`` is missing from either dataset or
            ``geom_tolerance`` is negative.
    """
    if geom_tolerance is None:
        geom_tolerance = 0.0
    geom_tolerance = float(geom_tolerance)
    if geom_tolerance < 0 or math.isnan(geom_tolerance):
        raise ValueError("geom_tolerance must be a non-negative number")
    ignore = {c for c in (ignore_columns or []) if c}

    old = old.reset_index(drop=True)
    new = new.reset_index(drop=True)
    warnings: List[str] = []

    # --- CRS ---------------------------------------------------------------
    crs_info = {
        "old": crs_label(old.crs),
        "new": crs_label(new.crs),
        "changed": False,
        "reprojected": False,
    }
    if old.crs is not None and new.crs is not None:
        if not old.crs.equals(new.crs):
            crs_info["changed"] = True
            new = new.to_crs(old.crs)
            crs_info["reprojected"] = True
            crs_info["note"] = (
                f"NEW was reprojected from {crs_info['new']} to {crs_info['old']} "
                "before comparing."
            )
            warnings.append(crs_info["note"])
    elif (old.crs is None) != (new.crs is None):
        crs_info["changed"] = True
        crs_info["note"] = (
            "Only one dataset has a CRS; coordinates were compared as-is."
        )
        warnings.append(crs_info["note"])
    elif old.crs is None:
        crs_info["note"] = "Neither dataset has a CRS; coordinates were compared as-is."

    # --- Schema ------------------------------------------------------------
    old_cols = [c for c in attribute_columns(old) if c not in ignore]
    new_cols = [c for c in attribute_columns(new) if c not in ignore]
    old_set, new_set = set(old_cols), set(new_cols)
    common = [c for c in old_cols if c in new_set]
    type_changed, storage_changed = [], []
    for c in common:
        od, nd = old[c].dtype, new[c].dtype
        if str(od) == str(nd):
            continue
        rec = {"name": c, "old": str(od), "new": str(nd)}
        if dtype_kind(od) == dtype_kind(nd):
            storage_changed.append(rec)
        else:
            type_changed.append(rec)
    schema = {
        "added": [{"name": c, "dtype": str(new[c].dtype)} for c in new_cols if c not in old_set],
        "removed": [{"name": c, "dtype": str(old[c].dtype)} for c in old_cols if c not in new_set],
        "type_changed": type_changed,
        # Same type family with a different width or storage (int32 -> int64,
        # object -> str). Common after a format conversion; informational only.
        "storage_changed": storage_changed,
        "ignored": sorted(ignore),
    }
    schema["changed"] = bool(schema["added"] or schema["removed"] or schema["type_changed"])

    # --- Matching ----------------------------------------------------------
    old_geoms = np.asarray(old.geometry.values, dtype=object)
    new_geoms = np.asarray(new.geometry.values, dtype=object)
    old_wkb = normalized_wkb(old_geoms)
    new_wkb = normalized_wkb(new_geoms)
    compare_cols = [c for c in common if c != key]
    old_hash = _row_hashes(old, compare_cols)
    new_hash = _row_hashes(new, compare_cols)

    matching: Dict = {"method": "key" if key else "geometry", "key": key,
                      "geom_tolerance": geom_tolerance}
    key_issues = None
    pairs: List[Tuple[int, int]] = []
    pair_source: Dict[Tuple[int, int], str] = {}

    all_old = np.arange(len(old), dtype=np.int64)
    all_new = np.arange(len(new), dtype=np.int64)

    if key:
        missing = [side for side, df in (("old", old), ("new", new)) if key not in df.columns]
        if missing:
            raise ValueError(f"Key column '{key}' not found in {' and '.join(missing)} dataset")
        ok, nk = _normalize_keys(old[key], new[key], warnings)
        o_unique, o_null, o_dup = _key_partition(ok)
        n_unique, n_null, n_dup = _key_partition(nk)

        new_lookup = {nk.iat[p]: int(p) for p in all_new[n_unique]}
        for p in all_old[o_unique]:
            n = new_lookup.get(ok.iat[p])
            if n is not None:
                pairs.append((int(p), n))
                pair_source[(int(p), n)] = "key"
        # Keys that are unique on one side but duplicated on the other.
        n_dup_keys = set(nk[n_dup].tolist())
        o_dup_keys = set(ok[o_dup].tolist())
        o_ambiguous = o_unique & ok.isin(n_dup_keys).to_numpy()
        n_ambiguous = n_unique & nk.isin(o_dup_keys).to_numpy()

        set_aside_o = all_old[o_null | o_dup | o_ambiguous]
        set_aside_n = all_new[n_null | n_dup | n_ambiguous]
        exact, tol = _geometry_match(set_aside_o, set_aside_n, old_wkb, new_wkb,
                                     old_geoms, new_geoms, old_hash, new_hash,
                                     geom_tolerance)
        for o, n in exact:
            pairs.append((o, n))
            pair_source[(o, n)] = "geometry_exact"
        for o, n, _ in tol:
            pairs.append((o, n))
            pair_source[(o, n)] = "geometry_tolerance"

        def dup_summary(keys, mask):
            vals = keys[mask]
            counts = vals.value_counts()
            return {
                "rows": int(mask.sum()),
                "distinct_keys": int(len(counts)),
                "sample_keys": [json_safe(v) for v in counts.index[:sample_size]],
            }

        key_issues = {
            "null_keys": {"old": int(o_null.sum()), "new": int(n_null.sum())},
            "duplicate_keys": {"old": dup_summary(ok, o_dup), "new": dup_summary(nk, n_dup)},
            "ambiguous_rows": {"old": int(o_ambiguous.sum()), "new": int(n_ambiguous.sum())},
            "set_aside": {"old": int(len(set_aside_o)), "new": int(len(set_aside_n))},
            "matched_by_geometry_fallback": int(len(exact) + len(tol)),
            "note": (
                "Rows with null or duplicated keys cannot be paired by key; they "
                "were matched among themselves by geometry instead."
            ),
        }
        if len(set_aside_o) or len(set_aside_n):
            warnings.append(
                f"{len(set_aside_o)} old and {len(set_aside_n)} new rows have null or "
                f"duplicate '{key}' values; matched by geometry instead."
            )
        matching["matched_by_key"] = sum(1 for v in pair_source.values() if v == "key")
    else:
        exact, tol = _geometry_match(all_old, all_new, old_wkb, new_wkb,
                                     old_geoms, new_geoms, old_hash, new_hash,
                                     geom_tolerance)
        for o, n in exact:
            pairs.append((o, n))
            pair_source[(o, n)] = "geometry_exact"
        for o, n, _ in tol:
            pairs.append((o, n))
            pair_source[(o, n)] = "geometry_tolerance"

    matching["matched_geometry_exact"] = sum(1 for v in pair_source.values() if v == "geometry_exact")
    matching["matched_geometry_tolerance"] = sum(
        1 for v in pair_source.values() if v == "geometry_tolerance")
    matching["matched_total"] = len(pairs)

    matched_old = {o for o, _ in pairs}
    matched_new = {n for _, n in pairs}
    removed = [int(p) for p in all_old if int(p) not in matched_old]
    added = [int(p) for p in all_new if int(p) not in matched_new]

    # --- Per-pair comparison (vectorized) ---------------------------------
    pairs.sort()
    po = np.array([o for o, _ in pairs], dtype=np.int64)
    pn = np.array([n for _, n in pairs], dtype=np.int64)

    geom_same = np.ones(len(pairs), dtype=bool)
    shift = np.full(len(pairs), np.nan)
    if len(pairs):
        geom_same = np.array(
            [old_wkb[o] == new_wkb[n] for o, n in pairs], dtype=bool
        )
        diff_idx = np.nonzero(~geom_same)[0]
        if len(diff_idx):
            a = old_geoms[po[diff_idx]]
            b = new_geoms[pn[diff_idx]]
            valid = ~(shapely.is_missing(a) | shapely.is_missing(b)
                      | shapely.is_empty(a) | shapely.is_empty(b))
            hd = np.full(len(diff_idx), np.nan)
            if valid.any():
                hd[valid] = shapely.hausdorff_distance(a[valid], b[valid])
            shift[diff_idx] = hd
            if geom_tolerance > 0:
                within = valid & (hd <= geom_tolerance)
                geom_same[diff_idx[within]] = True

    col_changed: Dict[str, np.ndarray] = {}
    for c in compare_cols:
        if len(pairs) == 0:
            break
        eq = values_equal(old[c].to_numpy(dtype=object)[po], new[c].to_numpy(dtype=object)[pn])
        col_changed[c] = ~eq
    if col_changed:
        attr_changed = np.logical_or.reduce(list(col_changed.values()))
    else:
        attr_changed = np.zeros(len(pairs), dtype=bool)

    modified: List[Dict] = []
    unchanged: List[Tuple[int, int]] = []
    within_tol_count = 0
    for i, (o, n) in enumerate(pairs):
        g_changed = not geom_same[i]
        a_changed = bool(attr_changed[i])
        if not g_changed and not math.isnan(shift[i]):
            within_tol_count += 1
        if not g_changed and not a_changed:
            unchanged.append((o, n))
            continue
        kind = "both" if (g_changed and a_changed) else ("geometry" if g_changed else "attributes")
        modified.append({
            "old_index": o,
            "new_index": n,
            "change": kind,
            "changed_columns": [c for c in compare_cols if col_changed[c][i]],
            "hausdorff": None if math.isnan(shift[i]) else float(shift[i]),
            "_pair": i,
        })

    # --- Report ------------------------------------------------------------
    def key_of(df, pos):
        if key and key in df.columns:
            return json_safe(df[key].iat[pos])
        return None

    column_change_counts = {
        c: int(v.sum()) for c, v in col_changed.items() if v.any()
    }
    mod_samples = []
    for rec in modified[:sample_size]:
        o, n = rec["old_index"], rec["new_index"]
        mod_samples.append({
            "old_index": o,
            "new_index": n,
            "key": key_of(old, o),
            "change": rec["change"],
            "matched_by": pair_source.get((o, n)),
            "geometry_shift": rec["hausdorff"] if rec["change"] != "attributes" else None,
            "changed_columns": {
                c: {"old": json_safe(old[c].iat[o]), "new": json_safe(new[c].iat[n])}
                for c in rec["changed_columns"]
            },
        })

    summary = {
        "added": len(added),
        "removed": len(removed),
        "modified": len(modified),
        "unchanged": len(unchanged),
        "geometry_changed": sum(1 for m in modified if m["change"] == "geometry"),
        "attributes_changed": sum(1 for m in modified if m["change"] == "attributes"),
        "both_changed": sum(1 for m in modified if m["change"] == "both"),
        "geometry_within_tolerance": within_tol_count,
    }
    has_changes = bool(
        summary["added"] or summary["removed"] or summary["modified"]
        or schema["changed"] or crs_info["changed"]
    )

    report = {
        "old": {"feature_count": int(len(old)), "crs": crs_info["old"],
                "columns": len(old_cols)},
        "new": {"feature_count": int(len(new)), "crs": crs_info["new"],
                "columns": len(new_cols)},
        "feature_count_delta": int(len(new) - len(old)),
        "crs": crs_info,
        "schema": schema,
        "matching": matching,
        "summary": summary,
        "column_change_counts": column_change_counts,
        "has_changes": has_changes,
        "samples": {
            "added": [{"new_index": p, "key": key_of(new, p)} for p in added[:sample_size]],
            "removed": [{"old_index": p, "key": key_of(old, p)} for p in removed[:sample_size]],
            "modified": mod_samples,
        },
        "warnings": warnings,
    }
    if key_issues is not None:
        report["key_issues"] = key_issues

    for rec in modified:
        rec.pop("_pair", None)
    return DiffResult(report=report, old=old, new=new, added=added, removed=removed,
                      modified=modified, unchanged=unchanged, key=key)


# ---------------------------------------------------------------------------
# Changes layer
# ---------------------------------------------------------------------------

_META_COLUMNS = ("change_type", "change_detail", "changed_columns", "old_index", "new_index")


def build_changes_layer(result: DiffResult) -> gpd.GeoDataFrame:
    """
    Build a GeoDataFrame with one row per changed feature.

    Columns: ``change_type`` (added / removed / modified), ``change_detail``
    (geometry / attributes / both for modified rows), ``changed_columns``
    (comma-separated), ``old_index`` / ``new_index`` and the feature's
    attributes. Added and modified rows carry the NEW geometry and attributes;
    removed rows carry the OLD geometry and attributes.
    """
    old, new = result.old, result.new
    crs = old.crs if old.crs is not None else new.crs
    old_attr = attribute_columns(old)
    new_attr = attribute_columns(new)
    attr_cols = list(new_attr) + [c for c in old_attr if c not in set(new_attr)]

    def rename(c):
        return f"{c}_1" if c in _META_COLUMNS else c

    records = []
    geoms = []

    def attrs_from(df, pos):
        cols = set(attribute_columns(df))
        return {rename(c): (df[c].iat[pos] if c in cols else None) for c in attr_cols}

    for p in result.removed:
        rec = {"change_type": "removed", "change_detail": None, "changed_columns": None,
               "old_index": p, "new_index": None}
        rec.update(attrs_from(old, p))
        records.append(rec)
        geoms.append(old.geometry.iat[p])
    for p in result.added:
        rec = {"change_type": "added", "change_detail": None, "changed_columns": None,
               "old_index": None, "new_index": p}
        rec.update(attrs_from(new, p))
        records.append(rec)
        geoms.append(new.geometry.iat[p])
    for m in result.modified:
        rec = {"change_type": "modified", "change_detail": m["change"],
               "changed_columns": ", ".join(map(str, m["changed_columns"])) or None,
               "old_index": m["old_index"], "new_index": m["new_index"]}
        rec.update(attrs_from(new, m["new_index"]))
        records.append(rec)
        geoms.append(new.geometry.iat[m["new_index"]])

    columns = list(_META_COLUMNS) + [rename(c) for c in attr_cols]
    df = pd.DataFrame.from_records(records, columns=columns)
    for c in ("old_index", "new_index"):
        df[c] = df[c].astype("Int64")
    return gpd.GeoDataFrame(df, geometry=gpd.GeoSeries(geoms, crs=crs), crs=crs)


def write_vector_layer(gdf: gpd.GeoDataFrame, output_path: Union[str, Path]) -> Path:
    """
    Write a (possibly empty) GeoDataFrame as GeoPackage or GeoJSON.

    The driver follows the extension (.gpkg -> GPKG, anything else -> GeoJSON).
    Object columns holding mixed types are written as text so every driver
    accepts them.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = gdf.copy()
    for c in attribute_columns(out):
        s = out[c]
        if s.dtype == object:
            kinds = {type(v) for v in s.dropna()}
            if len(kinds) > 1 or (kinds and not kinds <= {str, int, float, bool}):
                out[c] = s.map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v))
                               else str(v))
    driver = "GPKG" if output_path.suffix.lower() == ".gpkg" else "GeoJSON"
    if output_path.exists():
        output_path.unlink()
    out.to_file(output_path, driver=driver)
    return output_path


def format_diff_text(report: Dict) -> str:
    """Human-readable summary of a diff report."""
    s = report["summary"]
    lines = ["Dataset diff:"]
    lines.append(
        f"  Features: {report['old']['feature_count']} -> {report['new']['feature_count']} "
        f"(delta {report['feature_count_delta']:+d})"
    )
    crs = report["crs"]
    if crs["changed"]:
        lines.append(f"  CRS: {crs['old']} -> {crs['new']}")
    else:
        lines.append(f"  CRS: {crs['old']} (unchanged)")
    if crs.get("note"):
        lines.append(f"    {crs['note']}")
    m = report["matching"]
    how = f"key '{m['key']}'" if m["method"] == "key" else "geometry"
    lines.append(
        f"  Matched by {how}: {m['matched_total']} pairs "
        f"(tolerance {m['geom_tolerance']})"
    )
    lines.append(
        f"  Added: {s['added']}  Removed: {s['removed']}  Modified: {s['modified']} "
        f"(geometry {s['geometry_changed']}, attributes {s['attributes_changed']}, "
        f"both {s['both_changed']})  Unchanged: {s['unchanged']}"
    )
    sch = report["schema"]
    if sch["changed"]:
        lines.append("  Schema changes:")
        for c in sch["added"]:
            lines.append(f"    + {c['name']} ({c['dtype']})")
        for c in sch["removed"]:
            lines.append(f"    - {c['name']} ({c['dtype']})")
        for c in sch["type_changed"]:
            lines.append(f"    ~ {c['name']}: {c['old']} -> {c['new']}")
    else:
        lines.append("  Schema: unchanged")
    for c in sch.get("storage_changed", []):
        lines.append(f"    (storage only) {c['name']}: {c['old']} -> {c['new']}")
    if report.get("column_change_counts"):
        lines.append("  Changed values per column:")
        for c, n in report["column_change_counts"].items():
            lines.append(f"    {c}: {n}")
    ki = report.get("key_issues")
    if ki:
        lines.append(
            f"  Key issues: null keys old={ki['null_keys']['old']} new={ki['null_keys']['new']}, "
            f"duplicate-key rows old={ki['duplicate_keys']['old']['rows']} "
            f"new={ki['duplicate_keys']['new']['rows']}"
        )
    samples = report["samples"]["modified"]
    if samples:
        lines.append("  Sample modifications:")
        for rec in samples[:10]:
            ident = f"key={rec['key']}" if rec.get("key") is not None else (
                f"old#{rec['old_index']}/new#{rec['new_index']}")
            parts = [f"{c}: {v['old']!r} -> {v['new']!r}" for c, v in rec["changed_columns"].items()]
            if rec["change"] in ("geometry", "both"):
                shift = rec.get("geometry_shift")
                parts.insert(0, "geometry" + (f" (shift {shift:.6g})" if shift is not None else ""))
            lines.append(f"    {ident}: " + "; ".join(parts))
    for w in report.get("warnings", []):
        lines.append(f"  Warning: {w}")
    lines.append("  Result: " + ("CHANGED" if report["has_changes"] else "IDENTICAL"))
    return "\n".join(lines)

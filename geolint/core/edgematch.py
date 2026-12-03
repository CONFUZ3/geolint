"""
Edge-matching across adjacent tiles / map sheets.

Given several tiles (one GeoDataFrame each), ``edgematch_tiles`` finds every
pair of tiles whose extents touch along a shared edge, collects the "edge
points" of each tile on that edge and checks that each one has a counterpart
in the neighbouring tile within ``tolerance``:

- line features contribute their endpoints (every part of a multi-line),
- polygon features contribute the boundary vertices (exterior and interior
  rings) that lie on the shared edge.

A tile's extent is the bounding box of its features. Two tiles are adjacent
when one box's right (or top) side lies within ``tolerance`` of the other's
left (or bottom) side and the two boxes overlap along that side by more than
``tolerance``. Boxes that only meet at a corner are not paired. Each tile's
edge points are checked only where the neighbour's extent covers them, so a
point beyond the end of a shorter neighbour is not flagged.

With ``key_columns``, matched edge points must also agree on those attribute
values: a point passes when at least one counterpart within tolerance has
equal values (several counterparts are normal where polygons meet).

All tiles are reprojected to the first tile's CRS when CRSs differ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

from geolint.core.diff import crs_label, json_safe, values_equal

DEFAULT_MAX_MISMATCHES = 1000


@dataclass
class _EdgePoints:
    xy: np.ndarray          # (n, 2) coordinates
    feature: np.ndarray     # owning feature position in the tile
    kind: np.ndarray        # 'line_endpoint' | 'polygon_vertex'


def _candidate_points(gdf: gpd.GeoDataFrame) -> _EdgePoints:
    """Line endpoints and polygon boundary vertices of every feature."""
    geoms = np.asarray(gdf.geometry.values, dtype=object)
    if len(geoms) == 0:
        return _EdgePoints(np.empty((0, 2)), np.empty(0, dtype=np.int64), np.empty(0, dtype=object))
    parts, owner = shapely.get_parts(geoms, return_index=True)
    # Flatten nested collections (GeometryCollection members may be multi).
    for _ in range(3):
        multi = shapely.get_num_geometries(parts) > 1
        multi |= np.isin(shapely.get_type_id(parts), [4, 5, 6, 7])
        if not multi.any():
            break
        sub, sub_owner = shapely.get_parts(parts[multi], return_index=True)
        parts = np.concatenate([parts[~multi], sub])
        owner = np.concatenate([owner[~multi], owner[multi][sub_owner]])
    ok = ~shapely.is_empty(parts)
    parts, owner = parts[ok], owner[ok]
    type_id = shapely.get_type_id(parts)

    xy_list, feat_list, kind_list = [], [], []
    lines = np.isin(type_id, [1, 2])  # LineString, LinearRing
    if lines.any():
        lp = parts[lines]
        lo = owner[lines]
        start = shapely.get_coordinates(shapely.get_point(lp, 0))
        end = shapely.get_coordinates(shapely.get_point(lp, -1))
        xy_list += [start, end]
        feat_list += [lo, lo]
        kind_list += [np.full(len(lo), "line_endpoint", dtype=object)] * 2
    polys = type_id == 3
    if polys.any():
        coords, idx = shapely.get_coordinates(parts[polys], return_index=True)
        xy_list.append(coords)
        feat_list.append(owner[polys][idx])
        kind_list.append(np.full(len(coords), "polygon_vertex", dtype=object))
    if not xy_list:
        return _EdgePoints(np.empty((0, 2)), np.empty(0, dtype=np.int64), np.empty(0, dtype=object))
    return _EdgePoints(np.vstack(xy_list), np.concatenate(feat_list).astype(np.int64),
                       np.concatenate(kind_list))


def _points_on_edge(points: _EdgePoints, edge: Dict, tolerance: float,
                    span: Tuple[float, float]) -> np.ndarray:
    """Positions of points on an axis-aligned edge within ``span`` (deduplicated)."""
    if len(points.xy) == 0:
        return np.empty(0, dtype=np.int64)
    x, y = points.xy[:, 0], points.xy[:, 1]
    lo, hi = span
    if edge["orientation"] == "vertical":
        on = (np.abs(x - edge["coord"]) <= tolerance) & (y >= lo - tolerance) & (
            y <= hi + tolerance)
    else:
        on = (np.abs(y - edge["coord"]) <= tolerance) & (x >= lo - tolerance) & (
            x <= hi + tolerance)
    idx = np.nonzero(on)[0]
    if len(idx) == 0:
        return idx
    # Drop exact duplicates of the same feature (e.g. ring closing vertex).
    frame = pd.DataFrame({"f": points.feature[idx], "x": points.xy[idx, 0], "y": points.xy[idx, 1]})
    keep = ~frame.duplicated().to_numpy()
    return idx[keep]


def _shared_edges(b1, b2, tolerance: float) -> List[Dict]:
    """
    Shared edges between two bounding boxes (minx, miny, maxx, maxy).

    ``lo``/``hi`` is the overlap of the two boxes along the edge. ``span_a`` and
    ``span_b`` are each box's own extent along the edge: a tile's edge points
    are checked where the neighbour's extent covers them.
    """
    edges = []
    # Vertical edges: b1 right ~ b2 left, or b2 right ~ b1 left.
    lo, hi = max(b1[1], b2[1]), min(b1[3], b2[3])
    span_a, span_b = (b1[1], b1[3]), (b2[1], b2[3])
    if hi - lo > tolerance:
        if abs(b1[2] - b2[0]) <= tolerance:
            edges.append({"orientation": "vertical", "side_a": "east", "side_b": "west",
                          "coord": (b1[2] + b2[0]) / 2.0, "lo": lo, "hi": hi,
                          "span_a": span_a, "span_b": span_b})
        if abs(b2[2] - b1[0]) <= tolerance:
            edges.append({"orientation": "vertical", "side_a": "west", "side_b": "east",
                          "coord": (b2[2] + b1[0]) / 2.0, "lo": lo, "hi": hi,
                          "span_a": span_a, "span_b": span_b})
    lo, hi = max(b1[0], b2[0]), min(b1[2], b2[2])
    span_a, span_b = (b1[0], b1[2]), (b2[0], b2[2])
    if hi - lo > tolerance:
        if abs(b1[3] - b2[1]) <= tolerance:
            edges.append({"orientation": "horizontal", "side_a": "north", "side_b": "south",
                          "coord": (b1[3] + b2[1]) / 2.0, "lo": lo, "hi": hi,
                          "span_a": span_a, "span_b": span_b})
        if abs(b2[3] - b1[1]) <= tolerance:
            edges.append({"orientation": "horizontal", "side_a": "south", "side_b": "north",
                          "coord": (b2[3] + b1[1]) / 2.0, "lo": lo, "hi": hi,
                          "span_a": span_a, "span_b": span_b})
    return edges


def _edge_wkt(edge: Dict) -> str:
    c, lo, hi = edge["coord"], edge["lo"], edge["hi"]
    if edge["orientation"] == "vertical":
        return f"LINESTRING ({c} {lo}, {c} {hi})"
    return f"LINESTRING ({lo} {c}, {hi} {c})"


def _check_direction(
    name_src: str, src: gpd.GeoDataFrame, pts_src: _EdgePoints, on_src: np.ndarray,
    name_dst: str, dst: gpd.GeoDataFrame, pts_dst: _EdgePoints, on_dst: np.ndarray,
    tolerance: float, key_columns: Sequence[str], edge_label: str,
) -> Tuple[List[Dict], int, int]:
    """Check src edge points against dst edge points. Returns (mismatches, missing, attr)."""
    mismatches: List[Dict] = []
    if len(on_src) == 0:
        return mismatches, 0, 0
    src_xy = pts_src.xy[on_src]
    src_geoms = shapely.points(src_xy)
    n = len(on_src)
    nearest_d = np.full(n, np.inf)
    nearest_t = np.full(n, -1, dtype=np.int64)
    if len(on_dst):
        dst_geoms = shapely.points(pts_dst.xy[on_dst])
        tree = shapely.STRtree(dst_geoms)
        q, t = tree.query_nearest(src_geoms, return_distance=False, all_matches=False)
        nearest_t[q] = t
        diff = src_xy[q] - pts_dst.xy[on_dst][t]
        nearest_d[q] = np.hypot(diff[:, 0], diff[:, 1])
    matched = nearest_d <= tolerance

    attr_bad = np.zeros(n, dtype=bool)
    if key_columns and matched.any() and len(on_dst):
        # All counterparts within tolerance; pass if any agrees on every key column.
        qi, ti = tree.query(src_geoms[matched], predicate="dwithin", distance=tolerance)
        m_idx = np.nonzero(matched)[0]
        src_feat = pts_src.feature[on_src][m_idx[qi]]
        dst_feat = pts_dst.feature[on_dst][ti]
        agree = np.ones(len(qi), dtype=bool)
        for col in key_columns:
            a = src[col].to_numpy(dtype=object)[src_feat]
            b = dst[col].to_numpy(dtype=object)[dst_feat]
            agree &= values_equal(a, b)
        ok_any = np.zeros(len(m_idx), dtype=bool)
        np.logical_or.at(ok_any, qi, agree)
        attr_bad[m_idx[~ok_any]] = True

    missing_count = 0
    attr_count = 0
    for i in range(n):
        if matched[i] and not attr_bad[i]:
            continue
        p = on_src[i]
        feat = int(pts_src.feature[p])
        rec = {
            "type": "missing_counterpart" if not matched[i] else "attribute_mismatch",
            "tile": name_src,
            "neighbour": name_dst,
            "edge": edge_label,
            "feature_index": feat,
            "point_kind": str(pts_src.kind[p]),
            "x": float(src_xy[i, 0]),
            "y": float(src_xy[i, 1]),
            "nearest_distance": None if math.isinf(nearest_d[i]) else float(nearest_d[i]),
        }
        if not matched[i]:
            missing_count += 1
        else:
            attr_count += 1
            t = int(nearest_t[i])
            dfeat = int(pts_dst.feature[on_dst][t])
            rec["neighbour_feature_index"] = dfeat
            rec["values"] = {c: json_safe(src[c].iat[feat]) for c in key_columns}
            rec["neighbour_values"] = {c: json_safe(dst[c].iat[dfeat]) for c in key_columns}
        mismatches.append(rec)
    return mismatches, missing_count, attr_count


def edgematch_tiles(
    tiles: Dict[str, gpd.GeoDataFrame],
    *,
    tolerance: float = 0.0,
    key_columns: Optional[Sequence[str]] = None,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
) -> Tuple[Dict, gpd.GeoDataFrame]:
    """
    Check edge-matching between every pair of adjacent tiles.

    Args:
        tiles: Ordered mapping of tile name -> GeoDataFrame (at least two).
        tolerance: Maximum distance (CRS units of the first tile) between an
            edge point and its counterpart; also the slack used to decide which
            points lie on the shared edge and which tiles touch.
        key_columns: Attribute columns that must agree across the edge.
        max_mismatches: Cap on mismatch records listed in the report (all are
            still counted and written to the error layer).

    Returns:
        (report, mismatch_points) where mismatch_points is a point
        GeoDataFrame suitable for an error layer.
    """
    if len(tiles) < 2:
        raise ValueError("Edge-matching needs at least two tiles")
    tolerance = float(tolerance or 0.0)
    if tolerance < 0 or math.isnan(tolerance):
        raise ValueError("tolerance must be a non-negative number")
    key_columns = [c for c in (key_columns or []) if c]

    names = list(tiles)
    warnings: List[str] = []
    base_crs = next((g.crs for g in tiles.values() if g.crs is not None), None)
    prepared: Dict[str, gpd.GeoDataFrame] = {}
    for name in names:
        g = tiles[name].reset_index(drop=True)
        if base_crs is not None:
            if g.crs is None:
                warnings.append(f"Tile '{name}' has no CRS; assumed {crs_label(base_crs)}.")
                g = g.set_crs(base_crs)
            elif not g.crs.equals(base_crs):
                warnings.append(
                    f"Tile '{name}' reprojected from {crs_label(g.crs)} to {crs_label(base_crs)}."
                )
                g = g.to_crs(base_crs)
        for col in key_columns:
            if col not in g.columns:
                raise ValueError(f"Key column '{col}' not found in tile '{name}'")
        prepared[name] = g
    if base_crs is not None and base_crs.is_geographic:
        warnings.append("CRS is geographic: tolerance is in degrees.")

    # Extents and adjacency (STRtree over tile boxes, then exact side test).
    bounds = {}
    for name, g in prepared.items():
        geoms = g.geometry
        valid = geoms[~(geoms.isna() | geoms.is_empty)]
        bounds[name] = tuple(float(v) for v in valid.total_bounds) if len(valid) else None
    named = [n for n in names if bounds[n] is not None]
    for n in names:
        if bounds[n] is None:
            warnings.append(f"Tile '{n}' has no geometries and was skipped.")
    pairs: List[Tuple[str, str, Dict]] = []
    if len(named) >= 2:
        boxes = shapely.box(*np.array([bounds[n] for n in named]).T)
        tree = shapely.STRtree(boxes)
        qi, ti = tree.query(boxes, predicate="dwithin", distance=tolerance)
        for a, b in zip(qi, ti):
            if a >= b:
                continue
            for edge in _shared_edges(bounds[named[a]], bounds[named[b]], tolerance):
                pairs.append((named[a], named[b], edge))

    points = {n: _candidate_points(prepared[n]) for n in named}
    pair_reports = []
    all_mismatches: List[Dict] = []
    for a, b, edge in pairs:
        # Each tile's points are checked where the neighbour's extent covers them.
        on_a = _points_on_edge(points[a], edge, tolerance, edge["span_b"])
        on_b = _points_on_edge(points[b], edge, tolerance, edge["span_a"])
        label = f"{a}:{edge['side_a']} | {b}:{edge['side_b']}"
        m_ab, miss_ab, attr_ab = _check_direction(
            a, prepared[a], points[a], on_a, b, prepared[b], points[b], on_b,
            tolerance, key_columns, label)
        m_ba, miss_ba, attr_ba = _check_direction(
            b, prepared[b], points[b], on_b, a, prepared[a], points[a], on_a,
            tolerance, key_columns, label)
        all_mismatches.extend(m_ab + m_ba)
        pair_reports.append({
            "tile_a": a,
            "tile_b": b,
            "side_a": edge["side_a"],
            "side_b": edge["side_b"],
            "edge": _edge_wkt(edge),
            "edge_points_a": int(len(on_a)),
            "edge_points_b": int(len(on_b)),
            "missing_counterparts": miss_ab + miss_ba,
            "attribute_mismatches": attr_ab + attr_ba,
        })

    missing_total = sum(p["missing_counterparts"] for p in pair_reports)
    attr_total = sum(p["attribute_mismatches"] for p in pair_reports)
    report = {
        "tiles": [
            {"name": n, "feature_count": int(len(prepared[n])),
             "extent": list(bounds[n]) if bounds[n] else None}
            for n in names
        ],
        "crs": crs_label(base_crs),
        "tolerance": tolerance,
        "key_columns": key_columns,
        "adjacent_pairs": pair_reports,
        "summary": {
            "tile_count": len(names),
            "adjacent_pair_count": len(pair_reports),
            "edge_points_checked": sum(p["edge_points_a"] + p["edge_points_b"]
                                       for p in pair_reports),
            "missing_counterparts": missing_total,
            "attribute_mismatches": attr_total,
            "mismatch_count": missing_total + attr_total,
        },
        "mismatches": all_mismatches[:max_mismatches],
        "mismatches_truncated": len(all_mismatches) > max_mismatches,
        "warnings": warnings,
    }
    if not pair_reports:
        warnings.append("No adjacent tiles found (tile extents do not share an edge "
                        "within the tolerance).")

    layer_rows = [{
        "mismatch_type": m["type"], "tile": m["tile"], "neighbour": m["neighbour"],
        "edge": m["edge"], "feature_index": m["feature_index"],
        "point_kind": m["point_kind"], "nearest_distance": m["nearest_distance"],
    } for m in all_mismatches]
    layer = gpd.GeoDataFrame(
        pd.DataFrame.from_records(layer_rows, columns=[
            "mismatch_type", "tile", "neighbour", "edge", "feature_index",
            "point_kind", "nearest_distance"]),
        geometry=gpd.GeoSeries(shapely.points([(m["x"], m["y"]) for m in all_mismatches])
                               if all_mismatches else [], crs=base_crs),
        crs=base_crs,
    )
    return report, layer


def format_edgematch_text(report: Dict) -> str:
    """Human-readable summary of an edge-matching report."""
    s = report["summary"]
    lines = [
        f"Edge-matching: {s['tile_count']} tiles, {s['adjacent_pair_count']} adjacent pairs, "
        f"tolerance {report['tolerance']}"
    ]
    for p in report["adjacent_pairs"]:
        status = "OK" if (p["missing_counterparts"] + p["attribute_mismatches"]) == 0 else "MISMATCH"
        lines.append(
            f"  [{status:8s}] {p['tile_a']} ({p['side_a']}) | {p['tile_b']} ({p['side_b']}): "
            f"{p['edge_points_a']}+{p['edge_points_b']} edge points, "
            f"{p['missing_counterparts']} missing, {p['attribute_mismatches']} attribute"
        )
    for m in report["mismatches"][:50]:
        extra = ""
        if m["type"] == "attribute_mismatch":
            extra = f" {m['values']} vs {m['neighbour_values']}"
        elif m["nearest_distance"] is not None:
            extra = f" (nearest counterpart {m['nearest_distance']:.6g} away)"
        lines.append(
            f"    {m['type']}: {m['tile']} feature {m['feature_index']} at "
            f"({m['x']:.6f}, {m['y']:.6f}){extra}"
        )
    if len(report["mismatches"]) > 50 or report.get("mismatches_truncated"):
        lines.append(f"    ... {s['mismatch_count']} mismatches in total")
    for w in report.get("warnings", []):
        lines.append(f"  Warning: {w}")
    lines.append(f"  Result: {'MISMATCHES FOUND' if s['mismatch_count'] else 'ALL EDGES MATCH'}")
    return "\n".join(lines)

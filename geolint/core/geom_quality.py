"""
Per-feature geometry quality checks, coordinate precision and Z/M handling.

These checks look inside each geometry (vertices, segments, parts, rings and
coordinate values) rather than at relationships between features. They are
grouped under ``checks['geometry_quality']`` by :func:`run_checks` and every
check returns a plain dict with at least:

- ``count``: number of affected features (rows)
- ``sample_indices``: positional row indices of affected features (capped)
- ``message``: a one-line human readable summary

The heavy lifting is vectorized with ``shapely.get_coordinates`` / numpy so the
checks stay fast on large layers. Repair helpers at the bottom of the module
back the ``geolint fix`` flags ``--precision``, ``--force-2d``,
``--remove-spikes``, ``--remove-small-holes`` and ``--remove-tiny-parts``.
"""

import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Polygon,
)

# Maximum number of row positions kept in any sample list.
_MAX_SAMPLE = 50
# Maximum number of per-vertex detail records kept in any sample list.
_MAX_DETAIL = 20

# Built-in defaults for every threshold. ``None`` means "auto" (derived from
# the CRS) for lengths/areas and "disabled" for the Z range.
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    'spike_angle_deg': 1.0,
    'spike_length_ratio': 1.0,
    'sharp_angle_deg': 10.0,
    'min_segment_length': None,
    'min_part_area': 0.0,
    'min_part_length': 0.0,
    'min_part_ratio': 0.001,
    'min_hole_area': None,
    'max_decimals_geographic': 7,
    'max_decimals_projected': 4,
    'z_min': None,
    'z_max': None,
}

# Auto defaults, keyed by CRS kind ('geographic' or 'projected').
_AUTO_MIN_SEGMENT = {'geographic': 1e-7, 'projected': 1e-3}
_AUTO_MIN_HOLE_AREA = {'geographic': 1e-10, 'projected': 1.0}

# Attribute key used to carry the source layer's declared geometry type.
SOURCE_GEOMETRY_TYPE_ATTR = 'geolint_source_geometry_type'

# shapely type ids
_LINESTRING, _LINEARRING, _POLYGON = 1, 2, 3
_MULTI_IDS = (4, 5, 6, 7)


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def quality_options_from_config(config) -> Dict[str, Any]:
    """
    Read every geometry-quality threshold from a Config's ``[thresholds]``.

    Unset keys fall back to :data:`DEFAULT_THRESHOLDS`.
    """
    return {name: config.threshold(name, default) for name, default in DEFAULT_THRESHOLDS.items()}


def crs_kind(gdf: gpd.GeoDataFrame) -> str:
    """
    Classify the layer's CRS as 'geographic' or 'projected'.

    Without a CRS the kind is guessed from the coordinate extent and prefixed
    with 'assumed_' (data inside +/-180, +/-90 is assumed to be lon/lat).
    """
    if gdf.crs is not None:
        return 'geographic' if gdf.crs.is_geographic else 'projected'
    try:
        minx, miny, maxx, maxy = gdf.total_bounds
    except Exception:  # noqa: BLE001
        return 'assumed_projected'
    if (np.all(np.isfinite([minx, miny, maxx, maxy]))
            and -180 <= minx <= maxx <= 180 and -90 <= miny <= maxy <= 90):
        return 'assumed_geographic'
    return 'assumed_projected'


def _base_kind(kind: str) -> str:
    return 'geographic' if kind.endswith('geographic') else 'projected'


# ---------------------------------------------------------------------------
# Vectorized geometry decomposition
# ---------------------------------------------------------------------------

def _geom_array(gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Positional object array of shapely geometries (None for missing)."""
    return np.asarray(gdf.geometry.values, dtype=object)


def _usable(geoms: np.ndarray) -> np.ndarray:
    if len(geoms) == 0:
        return np.zeros(0, dtype=bool)
    return ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))


def _flatten(geoms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Explode multipart geometries and collections into single parts.

    Returns:
        (parts, feature_index) with empty parts removed.
    """
    idx = np.arange(len(geoms))
    mask = _usable(geoms)
    geoms, idx = geoms[mask], idx[mask]
    for _ in range(16):  # nested collections are rare and shallow
        if len(geoms) == 0:
            break
        multi = np.isin(shapely.get_type_id(geoms), _MULTI_IDS)
        if not multi.any():
            break
        parts, pidx = shapely.get_parts(geoms[multi], return_index=True)
        geoms = np.concatenate([geoms[~multi], parts])
        idx = np.concatenate([idx[~multi], idx[multi][pidx]])
        keep = _usable(geoms)
        geoms, idx = geoms[keep], idx[keep]
    order = np.argsort(idx, kind='stable')
    return geoms[order], idx[order]


def _sequences(geoms: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Collect every coordinate sequence (polygon rings and lines).

    Returns a dict of aligned arrays:
        seq: LineString/LinearRing geometries
        feat: row position of the owning feature
        cyclic: True for rings and closed lines
        hole: True for interior rings
    """
    parts, feat = _flatten(geoms)
    empty = {
        'seq': np.zeros(0, dtype=object), 'feat': np.zeros(0, dtype=np.int64),
        'cyclic': np.zeros(0, dtype=bool), 'hole': np.zeros(0, dtype=bool),
    }
    if len(parts) == 0:
        return empty
    tid = shapely.get_type_id(parts)

    polys, pfeat = parts[tid == _POLYGON], feat[tid == _POLYGON]
    if len(polys):
        rings, ridx = shapely.get_rings(polys, return_index=True)
        first = np.ones(len(ridx), dtype=bool)
        first[1:] = ridx[1:] != ridx[:-1]
        ring_feat = pfeat[ridx]
    else:
        rings, first, ring_feat = np.zeros(0, dtype=object), np.zeros(0, bool), np.zeros(0, np.int64)

    line_mask = (tid == _LINESTRING) | (tid == _LINEARRING)
    lines, lfeat = parts[line_mask], feat[line_mask]
    lclosed = shapely.is_closed(lines) if len(lines) else np.zeros(0, dtype=bool)

    seq = np.concatenate([rings, lines])
    if len(seq) == 0:
        return empty
    return {
        'seq': seq,
        'feat': np.concatenate([ring_feat, lfeat]).astype(np.int64),
        'cyclic': np.concatenate([np.ones(len(rings), bool), lclosed.astype(bool)]),
        'hole': np.concatenate([~first, np.zeros(len(lines), bool)]),
    }


def _vertex_metrics(coords: np.ndarray, sidx: np.ndarray, cyclic: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute the angle at every vertex of a set of coordinate sequences.

    Consecutive duplicate vertices and the closing vertex of cyclic sequences
    are dropped first, so zero-length edges never produce undefined angles.

    Args:
        coords: (N, 2) coordinates
        sidx: sequence id per coordinate (non-decreasing)
        cyclic: per-sequence flag; the first/last vertex of open sequences have
            no angle

    Returns:
        dict with aligned per-vertex arrays: pos (row into ``coords``), seq,
        angle (degrees, NaN where undefined), arm_min, base.
    """
    n = len(coords)
    out_empty = {k: np.zeros(0) for k in ('angle', 'arm_min', 'base')}
    out_empty.update(pos=np.zeros(0, np.int64), seq=np.zeros(0, np.int64))
    if n == 0:
        return out_empty

    pos = np.arange(n)
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (sidx[1:] == sidx[:-1]) & np.all(coords[1:] == coords[:-1], axis=1)
    keep = ~same_prev
    # Drop the closing vertex of cyclic sequences (it repeats the first one).
    is_last = np.ones(n, dtype=bool)
    is_last[:-1] = sidx[:-1] != sidx[1:]
    seq_cyclic = cyclic[sidx]
    keep &= ~(is_last & seq_cyclic)
    pos, s, c = pos[keep], sidx[keep], coords[keep]
    if len(pos) == 0:
        return out_empty

    # A cyclic sequence may now end on a copy of its first vertex.
    starts_flag = np.ones(len(s), dtype=bool)
    starts_flag[1:] = s[1:] != s[:-1]
    start_of = np.maximum.accumulate(np.where(starts_flag, np.arange(len(s)), 0))
    ends_flag = np.ones(len(s), dtype=bool)
    ends_flag[:-1] = s[:-1] != s[1:]
    dup_tail = ends_flag & cyclic[s] & np.all(c == c[start_of], axis=1) & ~starts_flag
    if dup_tail.any():
        keep2 = ~dup_tail
        pos, s, c = pos[keep2], s[keep2], c[keep2]
        starts_flag = np.ones(len(s), dtype=bool)
        starts_flag[1:] = s[1:] != s[:-1]
        start_of = np.maximum.accumulate(np.where(starts_flag, np.arange(len(s)), 0))

    m = len(s)
    _, first_idx, counts = np.unique(s, return_index=True, return_counts=True)
    count_of = np.repeat(counts, counts)
    end_of = start_of + count_of - 1
    i = np.arange(m)
    cyc = cyclic[s]
    prev = np.where(i == start_of, np.where(cyc, end_of, -1), i - 1)
    nxt = np.where(i == end_of, np.where(cyc, start_of, -1), i + 1)
    defined = (prev >= 0) & (nxt >= 0) & (count_of >= 3)

    angle = np.full(m, np.nan)
    arm_min = np.full(m, np.nan)
    base = np.full(m, np.nan)
    if defined.any():
        d = np.where(defined)[0]
        a = c[prev[d]] - c[d]
        b = c[nxt[d]] - c[d]
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        dot = a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]
        angle[d] = np.degrees(np.arctan2(cross, dot))
        arm_min[d] = np.minimum(np.hypot(a[:, 0], a[:, 1]), np.hypot(b[:, 0], b[:, 1]))
        base[d] = np.hypot(*(c[prev[d]] - c[nxt[d]]).T)
    return {'pos': pos, 'seq': s, 'angle': angle, 'arm_min': arm_min, 'base': base}


def _spike_mask(metrics: Dict[str, np.ndarray], spike_angle_deg: float,
                spike_length_ratio: float) -> np.ndarray:
    angle, arm, base = metrics['angle'], metrics['arm_min'], metrics['base']
    with np.errstate(invalid='ignore'):
        return (angle < spike_angle_deg) & (arm > 0) & (arm >= spike_length_ratio * base)


def _sample(positions) -> List[int]:
    return [int(p) for p in np.unique(np.asarray(positions, dtype=np.int64))[:_MAX_SAMPLE]]


def _result(count, sample, message, **extra) -> Dict[str, Any]:
    out = {'count': int(count), 'sample_indices': sample, 'message': message}
    out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Vertex-angle checks
# ---------------------------------------------------------------------------

def _angle_analysis(gdf: gpd.GeoDataFrame):
    seqs = _sequences(_geom_array(gdf))
    if len(seqs['seq']) == 0:
        return seqs, None, None
    coords, sidx = shapely.get_coordinates(seqs['seq'], return_index=True)
    metrics = _vertex_metrics(coords, sidx, seqs['cyclic'])
    return seqs, coords, metrics


def _vertex_samples(coords, metrics, mask, feat_of_vertex) -> List[Dict]:
    hits = np.where(mask)[0][:_MAX_DETAIL]
    return [
        {
            'feature_index': int(feat_of_vertex[h]),
            'x': float(coords[metrics['pos'][h], 0]),
            'y': float(coords[metrics['pos'][h], 1]),
            'angle_deg': round(float(metrics['angle'][h]), 6),
        }
        for h in hits
    ]


def check_spikes(gdf: gpd.GeoDataFrame, *, spike_angle_deg: float = 1.0,
                 spike_length_ratio: float = 1.0) -> Dict[str, Any]:
    """
    Detect spike vertices on polygon rings and lines.

    A vertex is a spike when the angle between its two edges is below
    ``spike_angle_deg`` AND its shorter edge (the spike arm) is at least
    ``spike_length_ratio`` times the distance between its two neighbouring
    vertices (the spike base). The second condition separates a needle that
    goes out and comes back from a simple overshoot / backtrack, which is
    reported by :func:`check_sharp_angles` instead.
    """
    seqs, coords, metrics = _angle_analysis(gdf)
    if metrics is None or len(metrics['pos']) == 0:
        return _result(0, [], '0 features with spike vertices', vertex_count=0, samples=[],
                       spike_angle_deg=spike_angle_deg)
    mask = _spike_mask(metrics, spike_angle_deg, spike_length_ratio)
    feat = seqs['feat'][metrics['seq']]
    affected = np.unique(feat[mask])
    return _result(
        len(affected), _sample(affected),
        f"{len(affected)} features with spike vertices (angle < {spike_angle_deg} deg)",
        vertex_count=int(mask.sum()),
        samples=_vertex_samples(coords, metrics, mask, feat),
        spike_angle_deg=spike_angle_deg,
        spike_length_ratio=spike_length_ratio,
    )


def check_sharp_angles(gdf: gpd.GeoDataFrame, *, sharp_angle_deg: float = 10.0,
                       spike_angle_deg: float = 1.0,
                       spike_length_ratio: float = 1.0) -> Dict[str, Any]:
    """
    Detect vertices whose edge angle is below ``sharp_angle_deg``.

    Vertices already reported as spikes are excluded.
    """
    seqs, coords, metrics = _angle_analysis(gdf)
    if metrics is None or len(metrics['pos']) == 0:
        return _result(0, [], '0 features with sharp angles', vertex_count=0, samples=[],
                       sharp_angle_deg=sharp_angle_deg)
    spikes = _spike_mask(metrics, spike_angle_deg, spike_length_ratio)
    with np.errstate(invalid='ignore'):
        mask = (metrics['angle'] < sharp_angle_deg) & ~spikes
    feat = seqs['feat'][metrics['seq']]
    affected = np.unique(feat[mask])
    return _result(
        len(affected), _sample(affected),
        f"{len(affected)} features with sharp angles (< {sharp_angle_deg} deg)",
        vertex_count=int(mask.sum()),
        samples=_vertex_samples(coords, metrics, mask, feat),
        sharp_angle_deg=sharp_angle_deg,
    )


# ---------------------------------------------------------------------------
# Segment / part / hole checks
# ---------------------------------------------------------------------------

def check_short_segments(gdf: gpd.GeoDataFrame, *,
                         min_segment_length: Optional[float] = None) -> Dict[str, Any]:
    """
    Detect non-zero segments shorter than ``min_segment_length``.

    When ``min_segment_length`` is None it is derived from the CRS: 1e-7 for
    geographic (degrees, about 1 cm) and 0.001 CRS units for projected data.
    Zero-length segments are left to the duplicate-vertex check.
    """
    kind = crs_kind(gdf)
    tol = (_AUTO_MIN_SEGMENT[_base_kind(kind)] if min_segment_length is None
           else float(min_segment_length))
    seqs = _sequences(_geom_array(gdf))
    base = {'min_segment_length': tol, 'crs_kind': kind}
    if len(seqs['seq']) == 0:
        return _result(0, [], '0 features with short segments', segment_count=0,
                       min_observed_length=None, **base)
    coords, sidx = shapely.get_coordinates(seqs['seq'], return_index=True)
    if len(coords) < 2:
        return _result(0, [], '0 features with short segments', segment_count=0,
                       min_observed_length=None, **base)
    same = sidx[1:] == sidx[:-1]
    seg = np.hypot(*(coords[1:] - coords[:-1]).T)
    short = same & (seg > 0) & (seg < tol)
    feat = seqs['feat'][sidx[1:]]
    affected = np.unique(feat[short])
    return _result(
        len(affected), _sample(affected),
        f"{len(affected)} features with segments shorter than {tol:g}",
        segment_count=int(short.sum()),
        min_observed_length=(float(seg[short].min()) if short.any() else None),
        **base,
    )


def check_tiny_parts(gdf: gpd.GeoDataFrame, *, min_part_area: float = 0.0,
                     min_part_length: float = 0.0,
                     min_part_ratio: float = 0.001) -> Dict[str, Any]:
    """
    Detect tiny parts of multipart geometries.

    A part is tiny when its area (polygons) or length (lines) is below the
    absolute ``min_part_area`` / ``min_part_length``, or below
    ``min_part_ratio`` times the largest part of the same feature. Only
    features with two or more parts of that dimension are considered.
    """
    params = {'min_part_area': min_part_area, 'min_part_length': min_part_length,
              'min_part_ratio': min_part_ratio}
    parts, feat = _flatten(_geom_array(gdf))
    if len(parts) == 0:
        return _result(0, [], '0 features with tiny parts', part_count=0, **params)
    tid = shapely.get_type_id(parts)
    flagged_feat = []
    part_count = 0
    for type_ids, measure, abs_min in (
        ((_POLYGON,), shapely.area, min_part_area or 0.0),
        ((_LINESTRING, _LINEARRING), shapely.length, min_part_length or 0.0),
    ):
        sel = np.isin(tid, type_ids)
        if not sel.any():
            continue
        f = feat[sel]
        size = measure(parts[sel])
        uniq, inv, cnt = np.unique(f, return_inverse=True, return_counts=True)
        largest = np.zeros(len(uniq))
        np.maximum.at(largest, inv, size)
        multi = cnt[inv] >= 2
        tiny = multi & ((size < abs_min) | (size < (min_part_ratio or 0.0) * largest[inv]))
        part_count += int(tiny.sum())
        flagged_feat.append(f[tiny])
    affected = np.unique(np.concatenate(flagged_feat)) if flagged_feat else np.zeros(0, np.int64)
    return _result(len(affected), _sample(affected),
                   f"{len(affected)} multipart features with tiny parts",
                   part_count=part_count, **params)


def check_small_holes(gdf: gpd.GeoDataFrame, *,
                      min_hole_area: Optional[float] = None) -> Dict[str, Any]:
    """
    Detect interior rings (holes) with area below ``min_hole_area``.

    When ``min_hole_area`` is None it is derived from the CRS: 1e-10 square
    degrees for geographic data and 1.0 square CRS unit for projected data.
    """
    kind = crs_kind(gdf)
    tol = (_AUTO_MIN_HOLE_AREA[_base_kind(kind)] if min_hole_area is None
           else float(min_hole_area))
    seqs = _sequences(_geom_array(gdf))
    hole = seqs['hole']
    if not hole.any():
        return _result(0, [], '0 features with small holes', hole_count=0,
                       min_hole_area=tol, crs_kind=kind)
    areas = shapely.area(shapely.polygons(seqs['seq'][hole]))
    small = areas < tol
    affected = np.unique(seqs['feat'][hole][small])
    return _result(len(affected), _sample(affected),
                   f"{len(affected)} features with holes smaller than {tol:g}",
                   hole_count=int(small.sum()), min_hole_area=tol, crs_kind=kind)


def check_self_touching_rings(gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
    """
    Detect rings that touch themselves and holes that touch their shell.

    Three signals are combined (a feature is counted once):
    - a ring repeats a non-consecutive vertex (ESRI-style inverted ring, or a
      ring pinched at a point);
    - shapely reports the polygon invalid with a 'Ring Self-intersection';
    - an interior ring touches the exterior ring of its polygon (OGC valid,
      but often unwanted).
    """
    geoms = _geom_array(gdf)
    empty = _result(0, [], '0 features with self-touching rings', ring_self_touch=0,
                    hole_touches_shell=0, ring_self_intersection_invalid=0)
    parts, pfeat = _flatten(geoms)
    if len(parts) == 0:
        return empty
    poly_sel = shapely.get_type_id(parts) == _POLYGON
    polys, pfeat = parts[poly_sel], pfeat[poly_sel]
    if len(polys) == 0:
        return empty

    rings, ridx = shapely.get_rings(polys, return_index=True)
    ring_feat = pfeat[ridx]

    # 1. Repeated non-consecutive vertices within a ring.
    coords, sidx = shapely.get_coordinates(rings, return_index=True)
    n = len(coords)
    keep = np.ones(n, dtype=bool)
    keep[1:] = ~((sidx[1:] == sidx[:-1]) & np.all(coords[1:] == coords[:-1], axis=1))
    is_last = np.ones(n, dtype=bool)
    is_last[:-1] = sidx[:-1] != sidx[1:]
    keep &= ~is_last  # drop the closing vertex
    c, s = coords[keep], sidx[keep]
    touch_rings = np.zeros(0, np.int64)
    if len(c):
        order = np.lexsort((c[:, 1], c[:, 0], s))
        cs, ss = c[order], s[order]
        dup = (ss[1:] == ss[:-1]) & np.all(cs[1:] == cs[:-1], axis=1)
        touch_rings = np.unique(ss[1:][dup])
    self_touch_feat = np.unique(ring_feat[touch_rings]) if len(touch_rings) else np.zeros(0, np.int64)

    # 2. Invalid with a ring self-intersection reason.
    reasons = shapely.is_valid_reason(polys)
    rsi = np.array(['Ring Self-intersection' in str(r) for r in reasons], dtype=bool)
    rsi_feat = np.unique(pfeat[rsi])

    # 3. Holes touching their own shell.
    first = np.ones(len(ridx), dtype=bool)
    first[1:] = ridx[1:] != ridx[:-1]
    hole_feat = np.zeros(0, np.int64)
    if (~first).any():
        shells = shapely.get_exterior_ring(polys)
        hole_rings = rings[~first]
        hole_shells = shells[ridx[~first]]
        touching = shapely.intersects(hole_rings, hole_shells)
        hole_feat = np.unique(ring_feat[~first][touching])

    affected = np.unique(np.concatenate([self_touch_feat, rsi_feat, hole_feat]))
    return _result(
        len(affected), _sample(affected),
        f"{len(affected)} features with self-touching rings or holes touching the shell",
        ring_self_touch=int(len(self_touch_feat)),
        hole_touches_shell=int(len(hole_feat)),
        ring_self_intersection_invalid=int(len(rsi_feat)),
    )


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------

def decimal_places(values: np.ndarray, max_decimals: int = 15) -> np.ndarray:
    """
    Number of meaningful decimal places of each float (capped at ``max_decimals``).

    A value has ``d`` decimals when rounding it to ``d`` places reproduces it
    within a few ULPs. Non-finite values get 0.
    """
    values = np.asarray(values, dtype=float)
    out = np.zeros(values.shape, dtype=np.int64)
    finite = np.isfinite(values)
    remaining = np.where(finite)[0]
    v = values[remaining]
    tol = np.maximum(np.abs(v), 1.0) * 4 * np.finfo(float).eps
    for d in range(max_decimals + 1):
        if len(remaining) == 0:
            break
        ok = np.abs(np.round(v, d) - v) <= tol
        out[remaining[ok]] = d
        remaining, v, tol = remaining[~ok], v[~ok], tol[~ok]
    out[remaining] = max_decimals
    return out


def check_excess_precision(gdf: gpd.GeoDataFrame, *, max_decimals_geographic: int = 7,
                           max_decimals_projected: int = 4) -> Dict[str, Any]:
    """
    Flag features whose XY coordinates carry more decimals than the CRS warrants.

    Thresholds: ``max_decimals_geographic`` (default 7, about 1 cm in degrees)
    and ``max_decimals_projected`` (default 4, 0.1 mm in metres). Reports the
    maximum precision observed.
    """
    kind = crs_kind(gdf)
    limit = int(max_decimals_geographic if _base_kind(kind) == 'geographic'
                else max_decimals_projected)
    geoms = _geom_array(gdf)
    if len(geoms) == 0:
        return _result(0, [], '0 features with excess coordinate precision',
                       coordinate_count=0, max_observed_decimals=None,
                       max_decimals=limit, crs_kind=kind)
    coords, idx = shapely.get_coordinates(geoms, return_index=True)
    if len(coords) == 0:
        return _result(0, [], '0 features with excess coordinate precision',
                       coordinate_count=0, max_observed_decimals=None,
                       max_decimals=limit, crs_kind=kind)
    dec = np.maximum(decimal_places(coords[:, 0]), decimal_places(coords[:, 1]))
    excess = dec > limit
    affected = np.unique(idx[excess])
    max_obs = int(dec.max())
    return _result(
        len(affected), _sample(affected),
        f"{len(affected)} features with more than {limit} coordinate decimals "
        f"(max observed {max_obs})",
        coordinate_count=int(excess.sum()), max_observed_decimals=max_obs,
        max_decimals=limit, crs_kind=kind,
    )


# ---------------------------------------------------------------------------
# Z / M
# ---------------------------------------------------------------------------

def detect_source_geometry_type(path) -> Optional[str]:
    """
    Return the declared geometry type of a local vector file via pyogrio.

    pyogrio reads measured (M) geometries as plain 2D/3D and only says so in a
    warning, so the original type is recovered from that warning. Returns
    None when the type cannot be determined.
    """
    try:
        p = Path(str(path))
        if not p.exists() or p.suffix.lower() in ('.parquet', '.pq', '.csv'):
            return None
        import pyogrio
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            info = pyogrio.read_info(str(p))
        for w in caught:
            m = re.search(r"Original type '([^']+)'", str(w.message))
            if m:
                return m.group(1)
        gt = info.get('geometry_type')
        return str(gt) if gt else None
    except Exception:  # noqa: BLE001 - purely informational
        return None


def annotate_source_geometry_type(gdf: gpd.GeoDataFrame, path) -> None:
    """Store the source file's declared geometry type in ``gdf.attrs`` (best effort)."""
    try:
        gt = detect_source_geometry_type(path)
        if gt:
            gdf.attrs[SOURCE_GEOMETRY_TYPE_ATTR] = gt
    except Exception:  # noqa: BLE001
        pass


def _is_measured_type(name: Optional[str]) -> bool:
    if not name:
        return False
    return 'Measured' in name or bool(re.search(r'\b(M|ZM)$', name.strip()))


def check_z_values(gdf: gpd.GeoDataFrame, *, z_min: Optional[float] = None,
                   z_max: Optional[float] = None) -> Dict[str, Any]:
    """
    Check Z (and, where detectable, M) values.

    Flags (``count`` / ``sample_indices`` cover the first three):
    - mixed 2D/3D features (the minority group is flagged);
    - Z coordinates that are NaN;
    - Z outside ``z_min`` / ``z_max`` when those thresholds are set.
    Also reports ``all_zero_z`` (every 3D coordinate has Z == 0) and
    ``m_present`` (M values on the geometries, or a measured geometry type
    declared by the source file and dropped on read).
    """
    geoms = _geom_array(gdf)
    usable = _usable(geoms)
    pos = np.where(usable)[0]
    g = geoms[usable]
    has_z = shapely.has_z(g) if len(g) else np.zeros(0, bool)
    n3d, n2d = int(has_z.sum()), int((~has_z).sum())

    mixed = n3d > 0 and n2d > 0
    mixed_feat = np.zeros(0, np.int64)
    if mixed:
        mixed_feat = pos[~has_z] if n2d <= n3d else pos[has_z]

    nan_feat = np.zeros(0, np.int64)
    range_feat = np.zeros(0, np.int64)
    all_zero = False
    z_stats = {'z_min_observed': None, 'z_max_observed': None}
    if n3d:
        coords, idx = shapely.get_coordinates(g[has_z], include_z=True, return_index=True)
        z = coords[:, 2]
        owner = pos[has_z][idx]
        nan = np.isnan(z)
        nan_feat = np.unique(owner[nan])
        zf = z[~nan]
        if len(zf):
            z_stats = {'z_min_observed': float(zf.min()), 'z_max_observed': float(zf.max())}
            all_zero = bool(np.all(zf == 0))
            out = np.zeros(len(z), dtype=bool)
            with np.errstate(invalid='ignore'):
                if z_min is not None:
                    out |= z < float(z_min)
                if z_max is not None:
                    out |= z > float(z_max)
            range_feat = np.unique(owner[out])

    m_source = None
    if hasattr(shapely, 'has_m') and len(g) and bool(np.any(shapely.has_m(g))):
        m_source = 'geometry'
    else:
        declared = gdf.attrs.get(SOURCE_GEOMETRY_TYPE_ATTR) if hasattr(gdf, 'attrs') else None
        if _is_measured_type(declared):
            m_source = 'source_metadata'

    affected = np.unique(np.concatenate([mixed_feat, nan_feat, range_feat]))
    parts = []
    if mixed:
        parts.append(f"mixed 2D/3D ({n2d} 2D, {n3d} 3D)")
    if len(nan_feat):
        parts.append(f"{len(nan_feat)} with NaN Z")
    if len(range_feat):
        parts.append(f"{len(range_feat)} with Z outside [{z_min}, {z_max}]")
    message = f"{len(affected)} features with Z problems" + (f": {', '.join(parts)}" if parts else '')
    return _result(
        len(affected), _sample(affected), message,
        features_2d=n2d, features_3d=n3d, mixed_dimensions=mixed,
        mixed_count=int(len(mixed_feat)), nan_z_count=int(len(nan_feat)),
        out_of_range_count=int(len(range_feat)), z_min=z_min, z_max=z_max,
        all_zero_z=all_zero, m_present=m_source is not None, m_source=m_source,
        source_geometry_type=(gdf.attrs.get(SOURCE_GEOMETRY_TYPE_ATTR)
                              if hasattr(gdf, 'attrs') else None),
        **z_stats,
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_geometry_quality_checks(gdf: gpd.GeoDataFrame, options: Optional[Dict] = None,
                                safe=None) -> Dict[str, Dict]:
    """
    Run every geometry-quality check.

    Args:
        gdf: Layer to check.
        options: Threshold overrides (keys of :data:`DEFAULT_THRESHOLDS`).
        safe: Optional wrapper ``safe(func, *args, **kwargs)`` that turns an
            exception into ``{'error': str}``; one is supplied when None.
    """
    opts = dict(DEFAULT_THRESHOLDS)
    opts.update({k: v for k, v in (options or {}).items() if k in DEFAULT_THRESHOLDS})

    if safe is None:
        def safe(func, *args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                return {'error': str(e)}

    gdf = gdf.reset_index(drop=True) if len(gdf) else gdf
    spike = {'spike_angle_deg': opts['spike_angle_deg'],
             'spike_length_ratio': opts['spike_length_ratio']}
    return {
        'spikes': safe(check_spikes, gdf, **spike),
        'sharp_angles': safe(check_sharp_angles, gdf, sharp_angle_deg=opts['sharp_angle_deg'],
                             **spike),
        'short_segments': safe(check_short_segments, gdf,
                               min_segment_length=opts['min_segment_length']),
        'tiny_parts': safe(check_tiny_parts, gdf, min_part_area=opts['min_part_area'],
                           min_part_length=opts['min_part_length'],
                           min_part_ratio=opts['min_part_ratio']),
        'small_holes': safe(check_small_holes, gdf, min_hole_area=opts['min_hole_area']),
        'self_touching_rings': safe(check_self_touching_rings, gdf),
        'excess_precision': safe(check_excess_precision, gdf,
                                 max_decimals_geographic=opts['max_decimals_geographic'],
                                 max_decimals_projected=opts['max_decimals_projected']),
        'z_values': safe(check_z_values, gdf, z_min=opts['z_min'], z_max=opts['z_max']),
    }


# Check ids in the 'geometry_quality' group, in report order.
CHECK_IDS = ('spikes', 'sharp_angles', 'short_segments', 'tiny_parts', 'small_holes',
             'self_touching_rings', 'excess_precision', 'z_values')


# ---------------------------------------------------------------------------
# Repairs
# ---------------------------------------------------------------------------

def _rebuild(geom, ring_fn=None, line_fn=None, part_filter=None):
    """
    Rebuild a geometry ring by ring / line by line.

    ``ring_fn(coords, is_hole)`` and ``line_fn(coords)`` return new coordinates
    or None to drop the ring/line. ``part_filter(parts)`` may drop parts of a
    multipart geometry. Returns the rebuilt geometry.
    """
    if geom is None or geom.is_empty:
        return geom
    gt = geom.geom_type
    if gt == 'Polygon':
        shell = np.asarray(geom.exterior.coords)
        if ring_fn is not None:
            shell = ring_fn(shell, False)
            if shell is None:
                return Polygon()
        holes = []
        for r in geom.interiors:
            h = np.asarray(r.coords)
            if ring_fn is not None:
                h = ring_fn(h, True)
            if h is not None:
                holes.append(h)
        return Polygon(shell, holes)
    if gt in ('LineString', 'LinearRing'):
        if line_fn is None:
            return geom
        c = line_fn(np.asarray(geom.coords))
        return LineString() if c is None else LineString(c)
    if gt in ('MultiPolygon', 'MultiLineString', 'GeometryCollection'):
        parts = [_rebuild(p, ring_fn, line_fn, part_filter) for p in geom.geoms]
        parts = [p for p in parts if p is not None and not p.is_empty]
        if part_filter is not None and gt != 'GeometryCollection':
            parts = part_filter(parts)
        if gt == 'MultiPolygon':
            return MultiPolygon(parts)
        if gt == 'MultiLineString':
            return MultiLineString(parts)
        return GeometryCollection(parts)
    return geom


def _strip_spikes(coords: np.ndarray, cyclic: bool, angle: float, ratio: float):
    """Iteratively remove spike vertices from one coordinate sequence."""
    current = coords
    for _ in range(100):
        sidx = np.zeros(len(current), dtype=np.int64)
        met = _vertex_metrics(current[:, :2], sidx, np.array([cyclic]))
        spikes = _spike_mask(met, angle, ratio)
        if not spikes.any():
            return current
        kept = current[met['pos'][~spikes]]
        if cyclic:
            if len(kept) < 3:
                return None
            kept = np.vstack([kept, kept[:1]])
        elif len(kept) < 2:
            return None
        current = kept
    return current


def _make_valid_where_needed(geoms: np.ndarray) -> np.ndarray:
    usable = _usable(geoms)
    if not usable.any():
        return geoms
    invalid = np.zeros(len(geoms), dtype=bool)
    invalid[usable] = ~shapely.is_valid(geoms[usable])
    if invalid.any():
        geoms = geoms.copy()
        geoms[invalid] = shapely.make_valid(geoms[invalid])
    return geoms


def _with_geoms(gdf: gpd.GeoDataFrame, geoms: np.ndarray) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out[out.geometry.name] = gpd.GeoSeries(geoms, index=out.index, crs=gdf.crs)
    return out


def remove_spikes(gdf: gpd.GeoDataFrame, *, spike_angle_deg: float = 1.0,
                  spike_length_ratio: float = 1.0) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
    """Remove spike vertices (as defined by :func:`check_spikes`) from rings and lines."""
    if gdf.empty:
        return gdf, {'geometries_changed': 0, 'vertices_removed': 0}
    seqs, _, metrics = _angle_analysis(gdf)
    if metrics is None or len(metrics['pos']) == 0:
        return gdf, {'geometries_changed': 0, 'vertices_removed': 0}
    mask = _spike_mask(metrics, spike_angle_deg, spike_length_ratio)
    if not mask.any():
        return gdf, {'geometries_changed': 0, 'vertices_removed': 0}
    affected = np.unique(seqs['feat'][metrics['seq']][mask])

    geoms = _geom_array(gdf).copy()
    removed = 0

    def ring_fn(c, _hole):
        nonlocal removed
        new = _strip_spikes(c, True, spike_angle_deg, spike_length_ratio)
        removed += len(c) - (0 if new is None else len(new))
        return new

    def line_fn(c):
        nonlocal removed
        closed = len(c) > 2 and np.array_equal(c[0], c[-1])
        new = _strip_spikes(c, closed, spike_angle_deg, spike_length_ratio)
        removed += len(c) - (0 if new is None else len(new))
        return new

    for i in affected:
        geoms[i] = _rebuild(geoms[i], ring_fn=ring_fn, line_fn=line_fn)
    geoms = _make_valid_where_needed(geoms)
    return _with_geoms(gdf, geoms), {'geometries_changed': int(len(affected)),
                                     'vertices_removed': int(max(removed, 0))}


def remove_small_holes(gdf: gpd.GeoDataFrame, area: float) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
    """Drop interior rings whose area is below ``area``."""
    if gdf.empty:
        return gdf, {'geometries_changed': 0, 'holes_removed': 0}
    seqs = _sequences(_geom_array(gdf))
    hole = seqs['hole']
    if not hole.any():
        return gdf, {'geometries_changed': 0, 'holes_removed': 0}
    small = shapely.area(shapely.polygons(seqs['seq'][hole])) < area
    affected = np.unique(seqs['feat'][hole][small])
    geoms = _geom_array(gdf).copy()

    def ring_fn(c, is_hole):
        if is_hole and shapely.area(shapely.polygons(c)) < area:
            return None
        return c

    for i in affected:
        geoms[i] = _rebuild(geoms[i], ring_fn=ring_fn)
    return _with_geoms(gdf, geoms), {'geometries_changed': int(len(affected)),
                                     'holes_removed': int(small.sum())}


def remove_tiny_parts(gdf: gpd.GeoDataFrame, area: float) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
    """
    Drop polygon parts with area below ``area`` from multipart features.

    The largest part of each feature is always kept, so no feature becomes
    empty. Line parts are left untouched.
    """
    if gdf.empty:
        return gdf, {'geometries_changed': 0, 'parts_removed': 0}
    geoms = _geom_array(gdf).copy()
    usable = _usable(geoms)
    multi = np.zeros(len(geoms), dtype=bool)
    multi[usable] = np.isin(shapely.get_type_id(geoms[usable]), (6, 7))
    changed = 0
    removed = 0

    def part_filter(parts):
        nonlocal removed
        polys = [p for p in parts if p.geom_type == 'Polygon']
        if len(polys) < 2:
            return parts
        largest = max(polys, key=lambda p: p.area)
        kept = [p for p in parts
                if p.geom_type != 'Polygon' or p is largest or p.area >= area]
        removed += len(parts) - len(kept)
        return kept

    for i in np.where(multi)[0]:
        before = removed
        new = _rebuild(geoms[i], part_filter=part_filter)
        if removed > before:
            geoms[i] = new
            changed += 1
    return _with_geoms(gdf, geoms), {'geometries_changed': changed, 'parts_removed': removed}


def force_2d(gdf: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
    """Drop Z and M values from every geometry."""
    if gdf.empty:
        return gdf, {'geometries_changed': 0}
    geoms = _geom_array(gdf)
    present = ~shapely.is_missing(geoms)
    dims = np.zeros(len(geoms), dtype=bool)
    if present.any():
        dims[present] = shapely.has_z(geoms[present])
        if hasattr(shapely, 'has_m'):
            dims[present] |= shapely.has_m(geoms[present])
    new = geoms.copy()
    if dims.any():
        new[dims] = shapely.force_2d(geoms[dims])
    return _with_geoms(gdf, new), {'geometries_changed': int(dims.sum())}


def snap_precision(gdf: gpd.GeoDataFrame, grid_size: float) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
    """
    Snap coordinates to a grid with ``shapely.set_precision`` and re-validate.

    Geometries that collapse (e.g. polygons thinner than the grid) become
    empty and are counted in ``geometries_collapsed``.
    """
    if gdf.empty:
        return gdf, {'geometries_changed': 0, 'geometries_collapsed': 0}
    if grid_size is None or grid_size <= 0:
        raise ValueError("precision grid size must be > 0")
    geoms = _geom_array(gdf)
    usable = _usable(geoms)
    new = geoms.copy()
    if usable.any():
        new[usable] = shapely.set_precision(geoms[usable], grid_size)
    new = _make_valid_where_needed(new)
    changed = np.zeros(len(geoms), dtype=bool)
    if usable.any():
        # Normalize first: set_precision may rotate ring start points.
        changed[usable] = ~shapely.equals_exact(shapely.normalize(new[usable]),
                                                shapely.normalize(geoms[usable]), tolerance=0)
    collapsed = usable & shapely.is_empty(new)
    return _with_geoms(gdf, new), {'geometries_changed': int(changed.sum()),
                                   'geometries_collapsed': int(collapsed.sum())}


def apply_quality_fixes(gdf: gpd.GeoDataFrame, *, precision: Optional[float] = None,
                        force_2d_values: bool = False, remove_spike_vertices: bool = False,
                        small_hole_area: Optional[float] = None,
                        tiny_part_area: Optional[float] = None,
                        drop_empty: bool = True,
                        options: Optional[Dict] = None) -> Tuple[gpd.GeoDataFrame, List[Dict]]:
    """
    Apply the requested geometry-quality repairs in a fixed order.

    Order: remove spikes, remove small holes, remove tiny parts, force 2D,
    snap precision. With ``drop_empty`` rows left empty by a repair are dropped.

    Returns:
        (gdf, operations) where operations is a list of report dicts in the
        same shape as :func:`geolint.core.geometry.process_geometries`.
    """
    ops: List[Dict] = []
    opts = dict(DEFAULT_THRESHOLDS)
    opts.update(options or {})
    if remove_spike_vertices:
        gdf, rep = remove_spikes(gdf, spike_angle_deg=opts['spike_angle_deg'],
                                 spike_length_ratio=opts['spike_length_ratio'])
        ops.append({'operation': 'remove_spikes', **rep})
    if small_hole_area is not None:
        gdf, rep = remove_small_holes(gdf, small_hole_area)
        ops.append({'operation': 'remove_small_holes', **rep})
    if tiny_part_area is not None:
        gdf, rep = remove_tiny_parts(gdf, tiny_part_area)
        ops.append({'operation': 'remove_tiny_parts', **rep})
    if force_2d_values:
        gdf, rep = force_2d(gdf)
        ops.append({'operation': 'force_2d', **rep})
    if precision is not None:
        gdf, rep = snap_precision(gdf, precision)
        ops.append({'operation': 'precision', 'grid_size': precision, **rep})
    if drop_empty and ops and not gdf.empty:
        geoms = _geom_array(gdf)
        empty = ~shapely.is_missing(geoms) & shapely.is_empty(geoms)
        if empty.any():
            gdf = gdf[~empty].copy()
            ops.append({'operation': 'remove_collapsed', 'geometries_removed': int(empty.sum())})
    return gdf, ops

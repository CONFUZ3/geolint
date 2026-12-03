"""
Topology rules: declarative cross-layer and single-layer spatial assertions.

Each cross-layer rule has the signature::

    rule(a_gdf, b_gdf, *, name_a, name_b, tolerance=0.0, force=False) -> dict

and each single-layer rule::

    rule(gdf, *, name, tolerance=0.0, force=False) -> dict

Every rule returns a JSON-serializable dict with a common shape:

- rule: str (rule name)
- layer_a / layer_b: str (layer_b is None for single-layer rules)
- tolerance: float
- applicable: bool (False when the layers hold no geometries the rule applies to)
- skipped: bool (True when a layer exceeds the feature cap and force is False)
- violation_count: int (number of layer A features that break the rule)
- sample_indices: list of positional indices into layer A (capped)
- violations: list of {a_index, b_index, geometry (WKT)} describing the
  offending geometry of each violation, for the error layer (capped)
- violations_truncated: bool (True when more violations exist than were kept)

Rules use STRtree spatial indexes and vectorized shapely 2 operations, so they
scale to large layers. Results for rules declared on the CLI or in
``[[topology_rules]]`` tables of geolint.toml are produced by
``run_topology_rules`` and stored under per-rule keys of the multi-layer report.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import geopandas as gpd
import numpy as np
import shapely
from shapely import STRtree

# Maximum number of entries kept in sample_indices.
_MAX_SAMPLE = 20

# Maximum number of violation geometries kept per rule result.
_MAX_VIOLATIONS = 500

# Feature count (per layer) above which a rule is skipped unless forced.
_RULE_FEATURE_CAP = 100000

# shapely geometry type ids
_POINT_TYPES = (0, 4)          # Point, MultiPoint
_LINE_TYPES = (1, 2, 5)        # LineString, LinearRing, MultiLineString
_POLYGON_TYPES = (3, 6)        # Polygon, MultiPolygon
_MULTI_TYPES = (4, 5, 6, 7)    # Multi* and GeometryCollection

CROSS_LAYER_RULES = (
    'must_not_intersect',
    'must_be_inside',
    'boundary_must_be_covered_by',
    'point_covered_by_line',
    'endpoint_covered_by',
)
SINGLE_LAYER_RULES = (
    'must_not_self_overlap',
    'must_be_single_part',
)
TOPOLOGY_RULE_NAMES = CROSS_LAYER_RULES + SINGLE_LAYER_RULES

_VALID_SEVERITIES = ('error', 'warning', 'info', 'off')

# Human-readable phrasing of each rule for findings and CLI output.
_RULE_PHRASES = {
    'must_not_intersect': 'features of {a} intersecting {b}',
    'must_be_inside': 'features of {a} not inside {b}',
    'boundary_must_be_covered_by': 'polygon boundaries of {a} not covered by {b}',
    'point_covered_by_line': 'points of {a} not on lines of {b}',
    'endpoint_covered_by': 'line endpoints of {a} not covered by points of {b}',
    'must_not_self_overlap': 'lines of {a} overlapping themselves',
    'must_be_single_part': 'multipart features in {a}',
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _geoms(gdf) -> np.ndarray:
    """Return the geometry column of ``gdf`` as a positional object array."""
    if gdf is None or len(gdf) == 0:
        return np.empty(0, dtype=object)
    try:
        geom = gdf.geometry
    except AttributeError:
        return np.empty(0, dtype=object)
    return np.asarray(geom.to_numpy(), dtype=object)


def _positions(geoms: np.ndarray, type_ids=None) -> np.ndarray:
    """Positional indices of non-null, non-empty geometries (of the given types)."""
    if len(geoms) == 0:
        return np.empty(0, dtype=np.int64)
    usable = ~shapely.is_missing(geoms) & ~shapely.is_empty(geoms)
    if type_ids is not None:
        usable &= np.isin(shapely.get_type_id(geoms), type_ids)
    return np.where(usable)[0]


def _result(rule: str, name_a: str, name_b: Optional[str], tolerance: float) -> Dict:
    return {
        'rule': rule,
        'layer_a': name_a,
        'layer_b': name_b,
        'tolerance': float(tolerance or 0.0),
        'applicable': False,
        'skipped': False,
        'violation_count': 0,
        'sample_indices': [],
        'violations': [],
        'violations_truncated': False,
    }


def _wkt(geom) -> Optional[str]:
    if geom is None:
        return None
    try:
        return shapely.to_wkt(geom, rounding_precision=-1)
    except Exception:  # noqa: BLE001 - best effort serialization
        return None


def _finish(res: Dict, violating_a: Iterable[int], violations: List[Dict]) -> Dict:
    """Fill the count/sample/violation fields of a rule result."""
    flagged = sorted({int(i) for i in violating_a})
    res['applicable'] = True
    res['violation_count'] = len(flagged)
    res['sample_indices'] = flagged[:_MAX_SAMPLE]
    res['violations_truncated'] = len(violations) > _MAX_VIOLATIONS
    res['violations'] = violations[:_MAX_VIOLATIONS]
    return res


def _capped(*counts) -> bool:
    return any(c > _RULE_FEATURE_CAP for c in counts)


def _near_mask(geoms: np.ndarray, targets: np.ndarray, tolerance: float) -> np.ndarray:
    """
    Boolean mask over ``geoms``: True where the geometry lies within
    ``tolerance`` of at least one geometry in ``targets``.

    tolerance == 0 uses an exact ``intersects`` test; tolerance > 0 queries the
    tolerance-expanded envelopes and confirms with a vectorized distance.
    """
    mask = np.zeros(len(geoms), dtype=bool)
    if len(geoms) == 0 or len(targets) == 0:
        return mask
    tree = STRtree(targets)
    if tolerance and tolerance > 0:
        b = shapely.bounds(geoms)
        boxes = shapely.box(b[:, 0] - tolerance, b[:, 1] - tolerance,
                            b[:, 2] + tolerance, b[:, 3] + tolerance)
        pairs = tree.query(boxes)
        if pairs.shape[1]:
            hit = shapely.distance(geoms[pairs[0]], targets[pairs[1]]) <= tolerance
            mask[pairs[0][hit]] = True
    else:
        pairs = tree.query(geoms, predicate='intersects')
        mask[pairs[0]] = True
    return mask


def _linework(geoms: np.ndarray) -> np.ndarray:
    """Lines plus polygon boundaries from ``geoms`` (points ignored)."""
    pos_l = _positions(geoms, _LINE_TYPES)
    pos_p = _positions(geoms, _POLYGON_TYPES)
    parts = []
    if len(pos_l):
        parts.append(geoms[pos_l])
    if len(pos_p):
        parts.append(shapely.boundary(geoms[pos_p]))
    if not parts:
        return np.empty(0, dtype=object)
    out = np.concatenate(parts)
    return out[~shapely.is_empty(out)]


def _point_parts(geoms: np.ndarray):
    """Explode Point/MultiPoint features: returns (point_parts, feature_positions)."""
    pos = _positions(geoms, _POINT_TYPES)
    if len(pos) == 0:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.int64)
    parts, idx = shapely.get_parts(geoms[pos], return_index=True)
    keep = ~shapely.is_empty(parts)
    return parts[keep], pos[idx[keep]]


# --------------------------------------------------------------------------- #
# Cross-layer rules
# --------------------------------------------------------------------------- #

def must_not_intersect(a_gdf, b_gdf, *, name_a: str = 'A', name_b: str = 'B',
                       tolerance: float = 0.0, force: bool = False) -> Dict:
    """
    Features of A must not intersect features of B (any geometry types).

    Touching counts as intersecting. With ``tolerance`` > 0, intersections whose
    extent (the larger side of their bounding box) is at most ``tolerance`` are
    ignored. When A and B are the same layer, each unordered pair of distinct
    features is tested once and self pairs are excluded.

    Extra result keys: pair_count, same_layer.
    """
    res = _result('must_not_intersect', name_a, name_b, tolerance)
    same = (a_gdf is b_gdf) or (name_a == name_b)
    res['same_layer'] = bool(same)
    res['pair_count'] = 0

    ga_all = _geoms(a_gdf)
    gb_all = ga_all if same else _geoms(b_gdf)
    pos_a = _positions(ga_all)
    pos_b = pos_a if same else _positions(gb_all)
    if len(pos_a) == 0 or len(pos_b) == 0:
        return res
    if _capped(len(pos_a), len(pos_b)) and not force:
        return {**res, 'applicable': True, 'skipped': True}

    geoms_a = ga_all[pos_a]
    geoms_b = gb_all[pos_b]
    pairs = STRtree(geoms_b).query(geoms_a, predicate='intersects')
    ia = pos_a[pairs[0]]
    ib = pos_b[pairs[1]]
    if same:
        keep = ia < ib
        ia, ib = ia[keep], ib[keep]
        pairs = pairs[:, keep]

    inter = shapely.intersection(geoms_a[pairs[0]], geoms_b[pairs[1]])
    if tolerance and tolerance > 0 and len(inter):
        bnd = shapely.bounds(inter)
        extent = np.fmax(bnd[:, 2] - bnd[:, 0], bnd[:, 3] - bnd[:, 1])
        keep = np.nan_to_num(extent, nan=0.0) > tolerance
        ia, ib, inter = ia[keep], ib[keep], inter[keep]

    violating = set(ia.tolist())
    if same:
        violating |= set(ib.tolist())
    violations = [
        {'a_index': int(i), 'b_index': int(j), 'geometry': _wkt(g)}
        for i, j, g in zip(ia[:_MAX_VIOLATIONS + 1], ib[:_MAX_VIOLATIONS + 1],
                           inter[:_MAX_VIOLATIONS + 1])
    ]
    res['pair_count'] = int(len(ia))
    return _finish(res, violating, violations)


def must_be_inside(a_gdf, b_gdf, *, name_a: str = 'A', name_b: str = 'B',
                   tolerance: float = 0.0, force: bool = False) -> Dict:
    """
    Every feature of A (points, lines or polygons) must lie properly inside a
    single polygon of B: in its interior, with no contact with its boundary.

    With ``tolerance`` > 0 each B polygon is grown by ``tolerance`` before the
    test, so features touching or slightly crossing the edge pass. The
    violation geometry is the part of the A feature outside B (or the feature
    itself when it only touches the boundary or straddles two B polygons).
    """
    res = _result('must_be_inside', name_a, name_b, tolerance)
    ga_all = _geoms(a_gdf)
    gb_all = _geoms(b_gdf)
    pos_a = _positions(ga_all)
    pos_b = _positions(gb_all, _POLYGON_TYPES)
    if len(pos_a) == 0 or len(pos_b) == 0:
        if len(pos_a) and len(_positions(gb_all)):
            res['reason'] = f'layer {name_b} has no polygons'
        return res
    if _capped(len(pos_a), len(pos_b)) and not force:
        return {**res, 'applicable': True, 'skipped': True}

    geoms_a = ga_all[pos_a]
    targets = gb_all[pos_b]
    if tolerance and tolerance > 0:
        targets = shapely.buffer(targets, tolerance)
    tree = STRtree(targets)
    pairs = tree.query(geoms_a, predicate='within')
    inside = np.zeros(len(geoms_a), dtype=bool)
    if pairs.shape[1]:
        ok = shapely.contains_properly(targets[pairs[1]], geoms_a[pairs[0]])
        inside[pairs[0][ok]] = True

    bad_local = np.where(~inside)[0]
    violations = []
    for local in bad_local[:_MAX_VIOLATIONS + 1]:
        ga = geoms_a[local]
        geom = ga
        cand = tree.query(ga, predicate='intersects')
        if len(cand):
            try:
                outside = shapely.difference(ga, shapely.union_all(targets[cand]))
                if not outside.is_empty:
                    geom = outside
            except Exception:  # noqa: BLE001 - fall back to the feature itself
                geom = ga
        violations.append({'a_index': int(pos_a[local]), 'b_index': None,
                           'geometry': _wkt(geom)})
    return _finish(res, pos_a[bad_local].tolist(), violations)


def boundary_must_be_covered_by(a_gdf, b_gdf, *, name_a: str = 'A', name_b: str = 'B',
                                tolerance: float = 0.0, force: bool = False) -> Dict:
    """
    Polygon boundaries of A must be covered by the lines of B or the boundaries
    of B's polygons.

    With ``tolerance`` > 0 the B linework is buffered by ``tolerance`` before
    the coverage test. The violation geometry is the uncovered part of the
    boundary. Extra result key: uncovered_length_total.
    """
    res = _result('boundary_must_be_covered_by', name_a, name_b, tolerance)
    res['uncovered_length_total'] = 0.0
    ga_all = _geoms(a_gdf)
    pos_a = _positions(ga_all, _POLYGON_TYPES)
    lines_b = _linework(_geoms(b_gdf))
    if len(pos_a) == 0 or len(lines_b) == 0:
        return res
    if _capped(len(pos_a), len(lines_b)) and not force:
        return {**res, 'applicable': True, 'skipped': True}

    boundaries = shapely.boundary(ga_all[pos_a])
    tree = STRtree(lines_b)
    if tolerance and tolerance > 0:
        b = shapely.bounds(boundaries)
        query_geoms = shapely.box(b[:, 0] - tolerance, b[:, 1] - tolerance,
                                  b[:, 2] + tolerance, b[:, 3] + tolerance)
        pairs = tree.query(query_geoms)
    else:
        pairs = tree.query(boundaries, predicate='intersects')

    candidates: Dict[int, list] = {}
    for a_local, b_local in zip(pairs[0].tolist(), pairs[1].tolist()):
        candidates.setdefault(a_local, []).append(b_local)

    violating = []
    violations = []
    uncovered_total = 0.0
    for local, bnd in enumerate(boundaries):
        if bnd is None or bnd.is_empty:
            continue
        cand = candidates.get(local)
        if not cand:
            uncovered = bnd
        else:
            cover = shapely.union_all(lines_b[cand])
            if tolerance and tolerance > 0:
                cover = shapely.buffer(cover, tolerance)
            if shapely.covered_by(bnd, cover):
                continue
            try:
                uncovered = shapely.difference(bnd, cover)
                if uncovered.is_empty:
                    uncovered = bnd
            except Exception:  # noqa: BLE001 - fall back to the whole boundary
                uncovered = bnd
        violating.append(int(pos_a[local]))
        uncovered_total += float(uncovered.length)
        if len(violations) <= _MAX_VIOLATIONS:
            violations.append({'a_index': int(pos_a[local]), 'b_index': None,
                               'geometry': _wkt(uncovered)})
    res['uncovered_length_total'] = uncovered_total
    return _finish(res, violating, violations)


def point_covered_by_line(a_gdf, b_gdf, *, name_a: str = 'A', name_b: str = 'B',
                          tolerance: float = 0.0, force: bool = False) -> Dict:
    """
    Points of A (Point/MultiPoint) must lie on lines of B, within ``tolerance``.

    With tolerance 0 the test is exact, so points computed by interpolation may
    fail by floating point noise; a small tolerance is recommended. A MultiPoint
    violates when any of its points is off the lines. The violation geometry is
    the set of offending points. Extra result key: uncovered_point_count.
    """
    res = _result('point_covered_by_line', name_a, name_b, tolerance)
    res['uncovered_point_count'] = 0
    pts, feat = _point_parts(_geoms(a_gdf))
    gb_all = _geoms(b_gdf)
    lines_b = gb_all[_positions(gb_all, _LINE_TYPES)]
    if len(pts) == 0 or len(lines_b) == 0:
        return res
    if _capped(len(np.unique(feat)), len(lines_b)) and not force:
        return {**res, 'applicable': True, 'skipped': True}

    covered = _near_mask(pts, lines_b, tolerance)
    return _finish_point_parts(res, pts, feat, covered, 'uncovered_point_count')


def endpoint_covered_by(a_gdf, b_gdf, *, name_a: str = 'A', name_b: str = 'B',
                        tolerance: float = 0.0, force: bool = False) -> Dict:
    """
    Every endpoint of every line part in A must be covered by a point of B,
    within ``tolerance``. Closed rings contribute their single start/end vertex.
    The violation geometry is the set of uncovered endpoints.
    Extra result key: uncovered_endpoint_count.
    """
    res = _result('endpoint_covered_by', name_a, name_b, tolerance)
    res['uncovered_endpoint_count'] = 0
    ga_all = _geoms(a_gdf)
    pos_a = _positions(ga_all, _LINE_TYPES)
    pts_b, _ = _point_parts(_geoms(b_gdf))
    if len(pos_a) == 0 or len(pts_b) == 0:
        return res
    if _capped(len(pos_a), len(pts_b)) and not force:
        return {**res, 'applicable': True, 'skipped': True}

    parts, idx = shapely.get_parts(ga_all[pos_a], return_index=True)
    keep = ~shapely.is_empty(parts)
    parts, idx = parts[keep], idx[keep]
    if len(parts) == 0:
        res['applicable'] = True
        return res
    starts = shapely.get_point(parts, 0)
    ends = shapely.get_point(parts, -1)
    open_mask = ~shapely.equals_exact(starts, ends, 0.0)
    endpoints = np.concatenate([starts, ends[open_mask]])
    feat = pos_a[np.concatenate([idx, idx[open_mask]])]

    covered = _near_mask(endpoints, pts_b, tolerance)
    return _finish_point_parts(res, endpoints, feat, covered, 'uncovered_endpoint_count')


def _finish_point_parts(res, pts, feat, covered, count_key) -> Dict:
    """Group uncovered point parts per A feature into MultiPoint violations."""
    bad = np.where(~covered)[0]
    res[count_key] = int(len(bad))
    grouped: Dict[int, list] = {}
    for i in bad.tolist():
        grouped.setdefault(int(feat[i]), []).append(pts[i])
    violations = []
    for fpos in sorted(grouped)[:_MAX_VIOLATIONS + 1]:
        members = grouped[fpos]
        geom = members[0] if len(members) == 1 else shapely.multipoints(members)
        violations.append({'a_index': fpos, 'b_index': None, 'geometry': _wkt(geom)})
    return _finish(res, grouped.keys(), violations)


# --------------------------------------------------------------------------- #
# Single-layer rules
# --------------------------------------------------------------------------- #

def _segments(geoms: np.ndarray, positions: np.ndarray):
    """Split line features into 2-point segments: (segments, feature_positions)."""
    parts, idx = shapely.get_parts(geoms[positions], return_index=True)
    coords, cidx = shapely.get_coordinates(parts, return_index=True)
    if len(coords) < 2:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.int64)
    same = cidx[:-1] == cidx[1:]
    p0 = coords[:-1][same]
    p1 = coords[1:][same]
    seg_part = cidx[:-1][same]
    nonzero = np.any(p0 != p1, axis=1)
    p0, p1, seg_part = p0[nonzero], p1[nonzero], seg_part[nonzero]
    if len(p0) == 0:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.int64)
    segs = shapely.linestrings(np.stack([p0, p1], axis=1))
    return segs, positions[idx[seg_part]]


def must_not_self_overlap(gdf, *, name: str = 'A', tolerance: float = 0.0,
                          force: bool = False) -> Dict:
    """
    A line feature must not run back over itself: no two segments of the same
    feature (including segments of different parts of a MultiLineString) may
    share a collinear stretch. Crossings at a single point are allowed.

    Features whose total overlapping length is at most ``tolerance`` are
    ignored. The violation geometry is the overlapping linework.
    Extra result key: overlap_length_total.
    """
    res = _result('must_not_self_overlap', name, None, tolerance)
    res['overlap_length_total'] = 0.0
    geoms = _geoms(gdf)
    positions = _positions(geoms, _LINE_TYPES)
    if len(positions) == 0:
        return res
    if _capped(len(positions)) and not force:
        return {**res, 'applicable': True, 'skipped': True}

    segs, seg_feat = _segments(geoms, positions)
    if len(segs) == 0:
        return _finish(res, [], [])
    pairs = STRtree(segs).query(segs, predicate='intersects')
    i, j = pairs[0], pairs[1]
    keep = (i < j) & (seg_feat[i] == seg_feat[j])
    i, j = i[keep], j[keep]
    if len(i):
        dim1 = shapely.relate_pattern(segs[i], segs[j], '1********')
        i, j = i[dim1], j[dim1]

    pieces: Dict[int, list] = {}
    if len(i):
        overlaps = shapely.intersection(segs[i], segs[j])
        for f, g in zip(seg_feat[i].tolist(), overlaps):
            pieces.setdefault(int(f), []).append(g)

    violating = []
    violations = []
    total = 0.0
    for fpos in sorted(pieces):
        overlap = shapely.line_merge(shapely.union_all(pieces[fpos]))
        length = float(overlap.length)
        if length <= (tolerance or 0.0):
            continue
        violating.append(fpos)
        total += length
        if len(violations) <= _MAX_VIOLATIONS:
            violations.append({'a_index': fpos, 'b_index': None, 'geometry': _wkt(overlap)})
    res['overlap_length_total'] = total
    return _finish(res, violating, violations)


def must_be_single_part(gdf, *, name: str = 'A', tolerance: float = 0.0,
                        force: bool = False) -> Dict:
    """
    Every feature must be a single part: Multi* geometries and geometry
    collections with more than one member violate. Multi* geometries holding a
    single part pass. ``tolerance`` is accepted for a uniform signature and is
    not used. The violation geometry is the feature itself.
    Extra result key: max_part_count.
    """
    res = _result('must_be_single_part', name, None, tolerance)
    res['max_part_count'] = 0
    geoms = _geoms(gdf)
    positions = _positions(geoms)
    if len(positions) == 0:
        return res
    sub = geoms[positions]
    nparts = shapely.get_num_geometries(sub)
    multi = np.isin(shapely.get_type_id(sub), _MULTI_TYPES) & (nparts > 1)
    bad = positions[multi]
    res['max_part_count'] = int(nparts.max()) if len(nparts) else 0
    violations = [
        {'a_index': int(p), 'b_index': None, 'geometry': _wkt(geoms[p])}
        for p in bad[:_MAX_VIOLATIONS + 1]
    ]
    return _finish(res, bad.tolist(), violations)


RULE_FUNCTIONS = {
    'must_not_intersect': must_not_intersect,
    'must_be_inside': must_be_inside,
    'boundary_must_be_covered_by': boundary_must_be_covered_by,
    'point_covered_by_line': point_covered_by_line,
    'endpoint_covered_by': endpoint_covered_by,
    'must_not_self_overlap': must_not_self_overlap,
    'must_be_single_part': must_be_single_part,
}


# --------------------------------------------------------------------------- #
# Rule specs (CLI flags and [[topology_rules]] config tables)
# --------------------------------------------------------------------------- #

def normalize_rule_spec(spec: Dict, *, where: str = 'topology rule', source: str = 'config') -> Dict:
    """
    Validate a rule declaration and return a normalized spec dict:
    ``{rule, a, b, tolerance, severity, source}``.

    Raises:
        ValueError: with a message naming ``where`` when the rule name is
            unknown, a layer is missing, or tolerance/severity are invalid.
    """
    if not isinstance(spec, dict):
        raise ValueError(f"{where}: expected a table with 'rule' and 'a' keys")
    rule = str(spec.get('rule', '')).strip()
    if rule not in RULE_FUNCTIONS:
        raise ValueError(
            f"{where}: unknown rule '{rule}' "
            f"(expected one of: {', '.join(TOPOLOGY_RULE_NAMES)})"
        )
    a = spec.get('a')
    if not a:
        raise ValueError(f"{where}: rule '{rule}' needs layer 'a'")
    b = spec.get('b')
    if rule in CROSS_LAYER_RULES and not b:
        raise ValueError(f"{where}: rule '{rule}' needs layer 'b'")
    if rule in SINGLE_LAYER_RULES:
        b = None
    try:
        tolerance = float(spec.get('tolerance', 0.0) or 0.0)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: tolerance must be a number") from None
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError(f"{where}: tolerance must be a finite number >= 0")
    severity = spec.get('severity')
    if severity is not None:
        severity = str(severity).lower()
        if severity not in _VALID_SEVERITIES:
            raise ValueError(
                f"{where}: invalid severity '{spec.get('severity')}' "
                f"(expected one of {list(_VALID_SEVERITIES)})"
            )
    return {
        'rule': rule,
        'a': str(a),
        'b': None if b is None else str(b),
        'tolerance': tolerance,
        'severity': severity,
        'source': source,
    }


def specs_from_pairs(rule: str, pairs, *, tolerance: float = 0.0) -> List[Dict]:
    """Build CLI-sourced rule specs from (a, b) pairs."""
    return [
        normalize_rule_spec({'rule': rule, 'a': a, 'b': b, 'tolerance': tolerance},
                            where=f'--{rule.replace("_", "-")} {a}:{b}', source='cli')
        for a, b in (pairs or [])
    ]


def rule_layers(spec: Dict) -> List[str]:
    """Layer names a spec refers to."""
    return [n for n in (spec.get('a'), spec.get('b')) if n]


def run_topology_rules(layers: Dict[str, gpd.GeoDataFrame], rules, *,
                       force: bool = False) -> Dict[str, List[Dict]]:
    """
    Run rule specs against a name -> GeoDataFrame mapping.

    Returns a dict with one list per rule name (always present, possibly empty).
    Each rule is isolated: an exception becomes an ``{'error': ...}`` entry.
    A CLI-declared rule naming an unknown layer is an error entry; a config
    rule naming a layer that is not loaded is reported as skipped, so one
    project config can serve runs over different subsets of layers.
    """
    out: Dict[str, List[Dict]] = {name: [] for name in TOPOLOGY_RULE_NAMES}
    for raw in rules or []:
        spec = raw if 'source' in raw else normalize_rule_spec(raw, source='api')
        rule = spec['rule']
        a, b = spec['a'], spec.get('b')
        base = {
            'rule': rule, 'layer_a': a, 'layer_b': b,
            'tolerance': float(spec.get('tolerance') or 0.0),
            'source': spec.get('source'),
        }
        if spec.get('severity'):
            base['severity'] = spec['severity']
        missing = [n for n in rule_layers(spec) if n not in layers]
        if missing:
            msg = f'layer not found: {missing[0]}'
            if spec.get('source') == 'config':
                out[rule].append({**base, 'applicable': False, 'skipped': True,
                                  'reason': msg, 'violation_count': 0,
                                  'sample_indices': [], 'violations': []})
            else:
                out[rule].append({**base, 'error': msg})
            continue
        func = RULE_FUNCTIONS[rule]
        try:
            if rule in CROSS_LAYER_RULES:
                res = func(layers[a], layers[b], name_a=a, name_b=b,
                           tolerance=base['tolerance'], force=force)
            else:
                res = func(layers[a], name=a, tolerance=base['tolerance'], force=force)
        except Exception as e:  # noqa: BLE001 - report per-rule, do not abort
            res = {'error': str(e)}
        out[rule].append({**base, **res})
    return out


# --------------------------------------------------------------------------- #
# Findings, CLI summary and error layer
# --------------------------------------------------------------------------- #

def _label(res: Dict) -> str:
    a, b = res.get('layer_a'), res.get('layer_b')
    return f"{a}:{b}" if b else str(a)


def iter_rule_findings(inter_checks: Dict):
    """
    Yield finding arguments for every topology rule result in the multi-layer
    checks dict, as ``(check_id, message, count, locations, fingerprint, severity)``
    tuples. ``severity`` is the per-rule override or None for the configured
    default of ``check_id``.
    """
    if not isinstance(inter_checks, dict):
        return
    for rule in TOPOLOGY_RULE_NAMES:
        for res in inter_checks.get(rule) or []:
            if not isinstance(res, dict):
                continue
            check_id = f'rule.{rule}'
            label = _label(res)
            fingerprint = f'{check_id}.{label}'
            severity = res.get('severity')
            if res.get('error'):
                yield (check_id, f"rule {rule} [{label}] could not run: {res['error']}",
                       1, None, fingerprint, severity)
                continue
            if res.get('skipped') or not res.get('applicable'):
                continue
            count = res.get('violation_count', 0) or 0
            phrase = _RULE_PHRASES[rule].format(a=res.get('layer_a'), b=res.get('layer_b'))
            yield (check_id, f"{count} {phrase}", count, res.get('sample_indices'),
                   fingerprint, severity)


def format_rule_line(res: Dict) -> str:
    """One-line human summary of a rule result for CLI output."""
    rule = res.get('rule', '?')
    label = _label(res)
    if res.get('error'):
        return f"  rule {rule} [{label}]: error - {res['error']}"
    if res.get('skipped'):
        reason = res.get('reason') or 'feature cap exceeded (use --force)'
        return f"  rule {rule} [{label}]: skipped - {reason}"
    if not res.get('applicable'):
        reason = res.get('reason') or 'no applicable geometries'
        return f"  rule {rule} [{label}]: not applicable - {reason}"
    tol = res.get('tolerance') or 0.0
    tol_txt = f" (tolerance {tol:g})" if tol else ""
    count = res.get('violation_count', 0)
    noun = 'violation' if count == 1 else 'violations'
    return f"  rule {rule} [{label}]: {count} {noun}{tol_txt}"


def rule_results(inter_checks: Dict) -> List[Dict]:
    """Flatten all rule results from a multi-layer checks dict, in rule order."""
    if not isinstance(inter_checks, dict):
        return []
    return [r for name in TOPOLOGY_RULE_NAMES for r in (inter_checks.get(name) or [])
            if isinstance(r, dict)]


def write_rule_error_layer(inter_checks: Dict, output_path, *, crs=None, config=None) -> Path:
    """
    Write every kept rule violation geometry to a GeoJSON error layer.

    Each feature carries: rule, layer_a, layer_b, a_index, b_index, severity
    (the per-rule override, else the configured severity of ``rule.<name>``).
    An empty FeatureCollection is written when there are no violations.
    """
    import json

    from geolint.core.config import default_config

    config = config or default_config()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    geoms = []
    for res in rule_results(inter_checks):
        for v in res.get('violations') or []:
            wkt = v.get('geometry')
            if not wkt:
                continue
            geoms.append(shapely.from_wkt(wkt))
            rows.append({
                'rule': res.get('rule'),
                'layer_a': res.get('layer_a'),
                'layer_b': res.get('layer_b'),
                'a_index': v.get('a_index'),
                'b_index': v.get('b_index'),
                'severity': res.get('severity') or config.severity(f"rule.{res.get('rule')}"),
            })
    if not rows:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({'type': 'FeatureCollection', 'features': []}, f)
        return output_path
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)
    gdf.to_file(output_path, driver='GeoJSON')
    return output_path

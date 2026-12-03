"""
Topology repair operations.

Every public function takes a GeoDataFrame and returns a tuple of
(repaired_geodataframe, report_dict), following the convention used in
geolint.core.geometry. Reports are plain JSON-serializable dictionaries that
count the features that changed.

Operations:
- snap_vertices: cluster nearby vertices across all features to a shared position
- snap_to_layer: snap vertices (and optionally edges) to a reference layer
- fix_dangles: extend undershooting and trim overshooting line ends
- clean_coverage: resolve overlaps and fill enclosed gaps in a polygon coverage
- coverage_simplify: topology-preserving simplification of a polygon coverage
- run_repairs: apply the above in the order used by `geolint fix`
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point
from shapely.errors import GEOSException
from shapely.geometry.polygon import orient
from shapely.ops import substring

_POLYGON_TYPES = ('Polygon', 'MultiPolygon')
_LINE_TYPES = ('LineString', 'MultiLineString')
_POINT_TYPES = ('Point', 'MultiPoint')

# Relative tolerance used for floating point comparisons and tiny snaps.
_REL_EPS = 1e-9


class RepairError(ValueError):
    """Raised when a repair operation cannot run on the given input."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _family(geom) -> Optional[str]:
    """Return 'polygon', 'line' or 'point' for a geometry, or None."""
    if geom is None or geom.is_empty:
        return None
    gt = geom.geom_type
    if gt in _POLYGON_TYPES:
        return 'polygon'
    if gt in _LINE_TYPES:
        return 'line'
    if gt in _POINT_TYPES:
        return 'point'
    return None


def _positions(geoms: np.ndarray, types) -> np.ndarray:
    """Positional indices of non-empty geometries whose type is in `types`."""
    mask = np.array(
        [g is not None and not g.is_empty and g.geom_type in types for g in geoms],
        dtype=bool,
    )
    return np.where(mask)[0]


def _extract_family(geom, family: str):
    """
    Keep only the components of `geom` with the given family (dimension).

    Returns a single geometry (Polygon/MultiPolygon, LineString/MultiLineString,
    Point/MultiPoint) or an empty geometry of that family.
    """
    wanted = {
        'polygon': ('Polygon',),
        'line': ('LineString',),
        'point': ('Point',),
    }[family]
    parts = [p for p in shapely.get_parts(geom) if p.geom_type in wanted and not p.is_empty]
    if family == 'polygon' and not parts:
        # make_valid may produce nested collections; flatten them too.
        parts = [
            q for p in shapely.get_parts(geom) if p.geom_type in ('MultiPolygon', 'GeometryCollection')
            for q in shapely.get_parts(p) if q.geom_type == 'Polygon'
        ]
    if not parts:
        return {'polygon': shapely.Polygon(), 'line': LineString(), 'point': Point()}[family]
    if len(parts) == 1:
        return parts[0]
    if family == 'polygon':
        return shapely.union_all(parts)
    if family == 'line':
        return MultiLineString(parts)
    return MultiPoint(parts)


def _repair(geom, family: Optional[str]):
    """Return (geom, repaired_flag): make_valid an invalid geometry, keeping its family."""
    if geom is None or geom.is_empty or family is None or geom.is_valid:
        return geom, False
    fixed = shapely.make_valid(geom)
    return _extract_family(fixed, family), True


def _match_orientation(new_geom, old_geom):
    """Orient polygon output like the original (CCW or CW exteriors)."""
    if new_geom is None or new_geom.is_empty:
        return new_geom
    if new_geom.geom_type not in _POLYGON_TYPES:
        return new_geom
    sign = 1.0
    old_parts = [p for p in shapely.get_parts(old_geom) if p.geom_type == 'Polygon']
    if old_parts and not old_parts[0].exterior.is_ccw:
        sign = -1.0
    return orient(new_geom, sign=sign)


def _changed(new_geoms: np.ndarray, old_geoms: np.ndarray) -> np.ndarray:
    """Boolean array: True where the geometry's coordinates changed."""
    out = np.zeros(len(new_geoms), dtype=bool)
    for i, (a, b) in enumerate(zip(new_geoms, old_geoms)):
        if a is None or b is None:
            out[i] = (a is None) != (b is None)
        elif a.is_empty or b.is_empty:
            out[i] = a.is_empty != b.is_empty
        else:
            out[i] = not shapely.equals_exact(a, b, tolerance=0.0)
    return out


def _with_geometry(gdf: gpd.GeoDataFrame, geoms) -> gpd.GeoDataFrame:
    """Copy of gdf whose active geometry column holds `geoms` (positional)."""
    out = gdf.copy()
    out[out.geometry.name] = gpd.GeoSeries(list(geoms), index=out.index, crs=gdf.crs)
    return out


def _extent_eps(geoms) -> float:
    """A tiny distance relative to the data extent, for robust comparisons."""
    valid = [g for g in geoms if g is not None and not g.is_empty]
    if not valid:
        return 1e-12
    minx, miny, maxx, maxy = shapely.total_bounds(np.array(valid, dtype=object))
    scale = max(abs(minx), abs(miny), abs(maxx), abs(maxy), maxx - minx, maxy - miny, 1.0)
    return scale * _REL_EPS


def _check_tolerance(tolerance, name: str = 'tolerance') -> float:
    try:
        tol = float(tolerance)
    except (TypeError, ValueError):
        raise RepairError(f"{name} must be a number, got {tolerance!r}")
    if not np.isfinite(tol) or tol <= 0:
        raise RepairError(f"{name} must be a positive number, got {tolerance!r}")
    return tol


def _coords_xy(geoms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (xy, owner) for every vertex of every geometry, in storage order."""
    xy, owner = shapely.get_coordinates(geoms, return_index=True)
    return xy, owner


def _set_xy(geoms: np.ndarray, new_xy: np.ndarray) -> np.ndarray:
    """Write new x/y coordinates back into a copy of `geoms`, keeping any Z values."""
    out = np.array(geoms, dtype=object).copy()
    has_z = np.array([g is not None and not g.is_empty and g.has_z for g in out], dtype=bool)
    if has_z.any():
        coords3 = shapely.get_coordinates(out, include_z=True)
        coords3[:, :2] = new_xy
        out = shapely.set_coordinates(out, coords3)
        flat = ~has_z
        if flat.any():
            out[flat] = shapely.force_2d(out[flat])
        return out
    return shapely.set_coordinates(out, new_xy)


def _count_moved(xy: np.ndarray, new_xy: np.ndarray, owner: np.ndarray, mask=None) -> int:
    """Number of distinct (feature, vertex position) pairs that moved."""
    moved = np.any(new_xy != xy, axis=1)
    if mask is not None:
        moved &= mask
    if not moved.any():
        return 0
    keys = np.column_stack([owner[moved].astype(float), xy[moved]])
    return int(len(np.unique(keys, axis=0)))


def _drop_repeated(geom):
    """Remove consecutive duplicate vertices; leave the geometry as is if GEOS refuses."""
    try:
        return shapely.remove_repeated_points(geom, 0.0)
    except GEOSException:
        return geom


def _insert_vertices(geom, candidate_xy: np.ndarray, tol: float):
    """
    Insert the candidate points into the geometry's segments where a segment
    passes within `tol` of them (GEOS snap with a point set reference).
    """
    if geom is None or geom.is_empty or len(candidate_xy) == 0:
        return geom
    return shapely.snap(geom, MultiPoint(candidate_xy), tol)


# --------------------------------------------------------------------------
# 1. snap_vertices
# --------------------------------------------------------------------------

def _cluster(xy: np.ndarray, tol: float) -> np.ndarray:
    """
    Greedy, deterministic clustering of unique points.

    Points are visited in lexicographic (x, y) order. Each point that is not
    yet assigned becomes a cluster seed and captures every unassigned point
    within `tol`. Returns, for each point, the index of its seed. Seeds are
    pairwise farther apart than `tol`, and the visit order depends only on the
    coordinates, so the result does not depend on feature order.
    """
    m = len(xy)
    rep = np.full(m, -1, dtype=np.int64)
    if m == 0:
        return rep
    pts = shapely.points(xy)
    tree = STRtree(pts)
    src, dst = tree.query(pts, predicate='dwithin', distance=tol)
    order_pairs = np.lexsort((dst, src))
    src, dst = src[order_pairs], dst[order_pairs]
    indptr = np.searchsorted(src, np.arange(m + 1))
    visit = np.lexsort((xy[:, 1], xy[:, 0]))
    for i in visit:
        if rep[i] >= 0:
            continue
        rep[i] = i
        nbrs = dst[indptr[i]:indptr[i + 1]]
        free = nbrs[rep[nbrs] < 0]
        rep[free] = i
    return rep


def snap_vertices(
    gdf: gpd.GeoDataFrame, tolerance: float
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Snap the vertices of all features to each other within a tolerance.

    Step 1 clusters every vertex in the layer: vertices closer than
    `tolerance` collapse onto one shared position (an existing vertex chosen
    deterministically, the lexicographically smallest of the cluster), so
    borders that were digitized twice with small jitter become identical.
    Step 2 inserts vertices of neighbouring features into segments that pass
    within `tolerance` of them, which turns T-junctions into shared nodes.
    Geometries that become invalid are repaired with make_valid, and repeated
    consecutive vertices created by the snap are removed.

    Args:
        gdf: GeoDataFrame to process (any geometry types)
        tolerance: Snap distance in CRS units (must be > 0)

    Returns:
        Tuple of (snapped_geodataframe, report_dict) where the report holds
        features_changed, vertices_moved, vertices_inserted,
        geometries_repaired and geometries_emptied.
    """
    tol = _check_tolerance(tolerance)
    report = {
        'tolerance': tol,
        'features_changed': 0,
        'vertices_moved': 0,
        'vertices_inserted': 0,
        'geometries_repaired': 0,
        'geometries_emptied': 0,
    }
    if gdf.empty:
        return gdf.copy(), report

    old = np.array(gdf.geometry.values, dtype=object)
    xy, owner = _coords_xy(old)
    if len(xy) == 0:
        return gdf.copy(), report

    uniq, inverse = np.unique(xy, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    rep = _cluster(uniq, tol)
    new_xy = uniq[rep[inverse]]
    report['vertices_moved'] = _count_moved(xy, new_xy, owner)
    geoms = _set_xy(old, new_xy)

    # Step 2: insert neighbouring vertices into segments (T-junction noding).
    seeds = np.unique(rep)
    seed_xy = uniq[seeds]
    seed_tree = STRtree(shapely.points(seed_xy))
    seed_pos = np.full(len(uniq), -1, dtype=np.int64)
    seed_pos[seeds] = np.arange(len(seeds))
    vertex_seed = seed_pos[rep[inverse]]  # per original vertex, index into seed_xy

    nonpoint = np.array(
        [g is not None and not g.is_empty and g.geom_type not in _POINT_TYPES for g in geoms],
        dtype=bool,
    )
    cand_in, cand_tree = seed_tree.query(geoms, predicate='dwithin', distance=tol)
    before_counts = shapely.get_num_coordinates(geoms)
    for i in np.unique(cand_in):
        if not nonpoint[i]:
            continue
        cands = np.unique(cand_tree[cand_in == i])
        own = np.unique(vertex_seed[owner == i])
        extra = np.setdiff1d(cands, own, assume_unique=True)
        if len(extra):
            geoms[i] = _insert_vertices(geoms[i], seed_xy[extra], tol)
    after_counts = shapely.get_num_coordinates(geoms)
    report['vertices_inserted'] = int(np.maximum(after_counts - before_counts, 0).sum())

    repaired = 0
    emptied = 0
    for i, (g, o) in enumerate(zip(geoms, old)):
        if g is None or g.is_empty:
            continue
        fam = _family(o)
        if fam in ('polygon', 'line'):
            g = _drop_repeated(g)
        g, did = _repair(g, fam)
        repaired += int(did)
        if g is not None and g.is_empty:
            emptied += 1
        geoms[i] = g
    report['geometries_repaired'] = repaired
    report['geometries_emptied'] = emptied
    report['features_changed'] = int(_changed(geoms, old).sum())
    return _with_geometry(gdf, geoms), report


# --------------------------------------------------------------------------
# 2. snap_to_layer
# --------------------------------------------------------------------------

def _same_crs(a, b) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return a == b


def snap_to_layer(
    gdf: gpd.GeoDataFrame,
    reference_gdf: gpd.GeoDataFrame,
    tolerance: float,
    snap_edges: bool = True,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Snap the vertices of `gdf` to a reference layer.

    Each vertex within `tolerance` of a reference vertex moves onto the
    nearest one (ties go to the lexicographically smallest reference vertex).
    With snap_edges=True, vertices that found no reference vertex move onto
    the nearest point of a reference line or polygon boundary within
    `tolerance`, and reference vertices lying within `tolerance` of a segment
    are inserted into it, so borders shared with the reference match exactly.
    The reference layer is never modified.

    Args:
        gdf: GeoDataFrame to snap
        reference_gdf: Reference layer; must have the same CRS as gdf
        tolerance: Snap distance in CRS units (must be > 0)
        snap_edges: Also snap to reference edges (default True)

    Returns:
        Tuple of (snapped_geodataframe, report_dict)

    Raises:
        RepairError: when the CRSs differ or the tolerance is not positive
    """
    tol = _check_tolerance(tolerance)
    if not _same_crs(gdf.crs, reference_gdf.crs):
        a = gdf.crs.to_string() if gdf.crs is not None else 'none'
        b = reference_gdf.crs.to_string() if reference_gdf.crs is not None else 'none'
        raise RepairError(
            f"snap-to reference layer CRS ({b}) does not match the input CRS ({a}); "
            "reproject one of them first"
        )
    report = {
        'tolerance': tol,
        'snap_edges': bool(snap_edges),
        'reference_features': int(len(reference_gdf)),
        'features_changed': 0,
        'vertices_snapped_to_vertices': 0,
        'vertices_snapped_to_edges': 0,
        'vertices_inserted': 0,
        'geometries_repaired': 0,
        'geometries_emptied': 0,
    }
    if gdf.empty:
        return gdf.copy(), report

    old = np.array(gdf.geometry.values, dtype=object)
    ref = np.array(reference_gdf.geometry.values, dtype=object)
    ref_xy = shapely.get_coordinates(ref)
    xy, owner = _coords_xy(old)
    if len(xy) == 0 or len(ref_xy) == 0:
        return gdf.copy(), report

    ref_uniq = np.unique(ref_xy, axis=0)  # sorted lexicographically
    ref_tree = STRtree(shapely.points(ref_uniq))

    uniq, inverse = np.unique(xy, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    target = uniq.copy()
    kind = np.zeros(len(uniq), dtype=np.int8)  # 0 none, 1 vertex, 2 edge

    upts = shapely.points(uniq)
    q_in, q_ref = ref_tree.query_nearest(upts, max_distance=tol, all_matches=True)
    if len(q_in):
        order = np.lexsort((q_ref, q_in))
        q_in, q_ref = q_in[order], q_ref[order]
        first = np.unique(q_in, return_index=True)[1]
        target[q_in[first]] = ref_uniq[q_ref[first]]
        kind[q_in[first]] = 1

    if snap_edges:
        lines = []
        for g in ref:
            fam = _family(g)
            if fam == 'polygon':
                lines.append(g.boundary)
            elif fam == 'line':
                lines.append(g)
        lines = [ln for ln in lines if ln is not None and not ln.is_empty]
        todo = np.where(kind == 0)[0]
        if lines and len(todo):
            line_arr = np.array(lines, dtype=object)
            line_tree = STRtree(line_arr)
            e_in, e_ln = line_tree.query_nearest(upts[todo], max_distance=tol, all_matches=False)
            if len(e_in):
                idx = todo[e_in]
                connectors = shapely.shortest_line(upts[idx], line_arr[e_ln])
                ends = shapely.get_coordinates(connectors).reshape(-1, 2, 2)[:, 1, :]
                target[idx] = ends
                kind[idx] = 2

    new_xy = target[inverse]
    vkind = kind[inverse]
    report['vertices_snapped_to_vertices'] = _count_moved(xy, new_xy, owner, vkind == 1)
    report['vertices_snapped_to_edges'] = _count_moved(xy, new_xy, owner, vkind == 2)
    geoms = _set_xy(old, new_xy)

    if snap_edges:
        before = shapely.get_num_coordinates(geoms)
        c_in, c_ref = ref_tree.query(geoms, predicate='dwithin', distance=tol)
        for i in np.unique(c_in):
            g = geoms[i]
            if g is None or g.is_empty or g.geom_type in _POINT_TYPES:
                continue
            cand = ref_uniq[np.unique(c_ref[c_in == i])]
            own = shapely.get_coordinates(g)
            # Skip reference vertices that are already vertices of this geometry.
            own_set = {(float(x), float(y)) for x, y in own}
            extra = np.array([c for c in cand if (float(c[0]), float(c[1])) not in own_set])
            if len(extra):
                geoms[i] = _insert_vertices(g, extra, tol)
        after = shapely.get_num_coordinates(geoms)
        report['vertices_inserted'] = int(np.maximum(after - before, 0).sum())

    repaired = 0
    emptied = 0
    for i, (g, o) in enumerate(zip(geoms, old)):
        if g is None or g.is_empty:
            continue
        fam = _family(o)
        if fam in ('polygon', 'line'):
            g = _drop_repeated(g)
        g, did = _repair(g, fam)
        repaired += int(did)
        if g is not None and g.is_empty:
            emptied += 1
        geoms[i] = g
    report['geometries_repaired'] = repaired
    report['geometries_emptied'] = emptied
    report['features_changed'] = int(_changed(geoms, old).sum())
    return _with_geometry(gdf, geoms), report


# --------------------------------------------------------------------------
# 3. fix_dangles
# --------------------------------------------------------------------------

def _line_parts(geom) -> List[LineString]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == 'LineString':
        return [geom]
    if geom.geom_type == 'MultiLineString':
        return [p for p in geom.geoms if not p.is_empty]
    return []


def _end_info(coords: np.ndarray, end: str):
    """Return (endpoint, previous distinct vertex) for the given end, or None."""
    seq = coords if end == 'end' else coords[::-1]
    p = seq[-1]
    for q in seq[-2::-1]:
        if q[0] != p[0] or q[1] != p[1]:
            return p, q
    return None


def fix_dangles(
    gdf: gpd.GeoDataFrame, tolerance: float
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Fix undershoots and overshoots in a line layer.

    A dangling endpoint is a line end that touches no other line.
    - Overshoot: the line crosses another line and then continues for less
      than `tolerance` before it ends. The short tail is trimmed so the line
      ends exactly on the crossing.
    - Undershoot: the line stops short of another line. If extending the last
      segment along its direction by up to `tolerance` hits a line, the end is
      moved to the first hit.
    The junction point is also inserted as a vertex into the line that was
    hit, so both lines share an exact node. Decisions are made on the input
    geometry, so the result does not depend on feature order. Non-line
    features are left untouched.

    Args:
        gdf: GeoDataFrame with LineString/MultiLineString features
        tolerance: Maximum extension / trim length in CRS units (must be > 0)

    Returns:
        Tuple of (fixed_geodataframe, report_dict) with dangles_found,
        extended, trimmed and features_changed.
    """
    tol = _check_tolerance(tolerance)
    report = {
        'applicable': False,
        'tolerance': tol,
        'dangles_found': 0,
        'extended': 0,
        'trimmed': 0,
        'unresolved': 0,
        'features_changed': 0,
    }
    if gdf.empty:
        return gdf.copy(), report

    old = np.array(gdf.geometry.values, dtype=object)
    positions = _positions(old, _LINE_TYPES)
    if len(positions) == 0:
        return gdf.copy(), report
    report['applicable'] = True

    parts: List[LineString] = []
    part_owner: List[int] = []
    for pos in positions:
        for part in _line_parts(old[pos]):
            parts.append(part)
            part_owner.append(int(pos))
    part_arr = np.array(parts, dtype=object)
    tree = STRtree(part_arr)
    eps = max(_extent_eps(part_arr), tol * 1e-9)

    # edits[pid] = {'start': (x, y), 'end': (x, y), 'cut_start': d, 'cut_end': d}
    edits: Dict[int, Dict[str, Any]] = {}
    inserts: Dict[int, List[Tuple[float, float]]] = {}
    extensions: List[Tuple[int, str, Tuple[float, float], Tuple[float, float], int]] = []

    for pid, part in enumerate(parts):
        coords = shapely.get_coordinates(part)
        if len(coords) < 2 or (coords[0] == coords[-1]).all():
            continue  # degenerate or closed ring: no dangling ends
        length = part.length
        crossings = None  # lazily computed list of (distance_along, x, y, other_pid)
        for end in ('start', 'end'):
            info = _end_info(coords, end)
            if info is None:
                continue
            p, q = info
            touching = [int(j) for j in tree.query(Point(p), predicate='intersects') if int(j) != pid]
            if touching:
                continue
            report['dangles_found'] += 1

            # Overshoot: a crossing with another line within tol of this end.
            if crossings is None:
                crossings = []
                for j in tree.query(part, predicate='intersects'):
                    j = int(j)
                    if j == pid:
                        continue
                    inter = part.intersection(parts[j])
                    for x, y in shapely.get_coordinates(inter):
                        crossings.append((part.project(Point(x, y)), float(x), float(y), j))
            best = None
            for d, x, y, j in crossings:
                tail = (length - d) if end == 'end' else d
                if eps < tail <= tol and (best is None or tail < best[0]):
                    best = (tail, d, x, y, j)
            if best is not None:
                _, d, x, y, j = best
                e = edits.setdefault(pid, {})
                e[end] = (x, y)
                e['cut_' + end] = d
                inserts.setdefault(j, []).append((x, y))
                report['trimmed'] += 1
                continue

            # Undershoot: extend along the last segment direction.
            direction = np.asarray(p, dtype=float) - np.asarray(q, dtype=float)
            norm = float(np.hypot(direction[0], direction[1]))
            if norm == 0:
                continue
            far = np.asarray(p, dtype=float) + direction / norm * tol
            ray = LineString([tuple(p), tuple(far)])
            hit = None
            for j in tree.query(ray, predicate='intersects'):
                j = int(j)
                inter = ray.intersection(parts[j])
                for x, y in shapely.get_coordinates(inter):
                    dist = float(np.hypot(x - p[0], y - p[1]))
                    if dist <= eps:
                        continue
                    if hit is None or dist < hit[0]:
                        hit = (dist, float(x), float(y), j)
            if hit is not None:
                _, x, y, j = hit
                extensions.append((pid, end, (float(p[0]), float(p[1])), (x, y), j))

    # Two dangles facing each other would each extend onto the other's end and
    # overlap. Keep only the extension from the lower part id in that case.
    ext_from = {(pid, src): tgt_pid for pid, _, src, _, tgt_pid in extensions}
    for pid, end, src, (x, y), j in extensions:
        if j != pid and ext_from.get((j, (x, y))) == pid and j < pid:
            continue
        edits.setdefault(pid, {})[end] = (x, y)
        inserts.setdefault(j, []).append((x, y))
        report['extended'] += 1

    if not edits:
        report['unresolved'] = report['dangles_found']
        return gdf.copy(), report

    new_parts = list(parts)
    for pid, e in edits.items():
        part = parts[pid]
        d0 = e.get('cut_start', 0.0)
        d1 = e.get('cut_end', part.length)
        if 'cut_start' in e or 'cut_end' in e:
            if d1 - d0 <= eps:
                # Trimming both ends would collapse the line; leave it as is.
                report['trimmed'] -= int('cut_start' in e) + int('cut_end' in e)
                continue
            part = substring(part, d0, d1)
        coords = [tuple(c) for c in shapely.get_coordinates(part)]
        if 'start' in e:
            coords[0] = e['start']
        if 'end' in e:
            coords[-1] = e['end']
        new_parts[pid] = LineString(coords)

    snap_eps = max(eps, tol * 1e-6)
    for pid, pts in inserts.items():
        line = new_parts[pid]
        own = {tuple(map(float, c)) for c in shapely.get_coordinates(line)}
        extra = [pt for pt in pts if pt not in own]
        if extra:
            new_parts[pid] = _insert_vertices(line, np.array(extra), snap_eps)

    geoms = old.copy()
    by_owner: Dict[int, List[int]] = {}
    for pid, pos in enumerate(part_owner):
        by_owner.setdefault(pos, []).append(pid)
    for pos, pids in by_owner.items():
        if not any(pid in edits or pid in inserts for pid in pids):
            continue
        lines = [_drop_repeated(new_parts[pid]) for pid in pids]
        if old[pos].geom_type == 'LineString':
            geoms[pos] = lines[0]
        else:
            geoms[pos] = MultiLineString(lines)

    report['unresolved'] = report['dangles_found'] - report['extended'] - report['trimmed']
    report['features_changed'] = int(_changed(geoms, old).sum())
    return _with_geometry(gdf, geoms), report


# --------------------------------------------------------------------------
# 4. clean_coverage
# --------------------------------------------------------------------------

def _overlap_pairs(geoms: np.ndarray, tree: STRtree) -> np.ndarray:
    """(k, 2) array of position pairs (i < j) whose interiors overlap by area."""
    a, b = tree.query(geoms, predicate='intersects')
    keep = a < b
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return np.empty((0, 2), dtype=np.int64)
    areas = shapely.area(shapely.intersection(geoms[a], geoms[b]))
    keep = areas > 0
    return np.column_stack([a[keep], b[keep]])


def _gap_polygons(geoms: np.ndarray) -> List[Any]:
    """Interior rings of the union of the coverage, as polygons."""
    union = shapely.union_all(geoms)
    gaps = []
    for poly in shapely.get_parts(union):
        if poly.geom_type != 'Polygon':
            continue
        for ring in poly.interiors:
            gaps.append(shapely.Polygon(ring))
    return gaps


def _pick(scores: Dict[int, float], areas: np.ndarray) -> int:
    """Highest score, then larger feature area, then lower position."""
    top = max(scores.values())
    tol = abs(top) * 1e-9
    best = [c for c, s in scores.items() if s >= top - tol]
    return min(best, key=lambda c: (-areas[c], c))


def _clean_pass(geoms: np.ndarray, areas: np.ndarray, max_gap_area: Optional[float], eps: float):
    """
    One overlap/gap resolution pass over an array of polygons (None = removed).

    Returns (new_geoms, stats).
    """
    stats = {
        'overlap_pairs': 0, 'overlap_faces_resolved': 0, 'overlap_area_resolved': 0.0,
        'gaps_found': 0, 'gaps_filled': 0, 'gap_area_filled': 0.0,
        'gaps_skipped_too_large': 0, 'holes_kept': 0,
    }
    alive = np.array([g is not None and not g.is_empty for g in geoms], dtype=bool)
    idx = np.where(alive)[0]
    if len(idx) == 0:
        return geoms, stats
    sub = geoms[idx]
    tree = STRtree(sub)

    pairs = _overlap_pairs(sub, tree)
    stats['overlap_pairs'] = int(len(pairs))

    gaps = _gap_polygons(sub)
    fillable = []
    for gap in gaps:
        if max_gap_area is not None and gap.area > max_gap_area:
            stats['gaps_skipped_too_large'] += 1
        else:
            fillable.append(gap)

    affected = set(int(i) for i in pairs.ravel())
    gap_arr = np.array(fillable, dtype=object)
    if len(fillable):
        g_in, g_sub = tree.query(gap_arr, predicate='dwithin', distance=eps)
        affected.update(int(i) for i in g_sub)
    if not affected:
        stats['gaps_found'] = 0
        return geoms, stats

    aff = np.array(sorted(affected), dtype=np.int64)
    _, nb = tree.query(sub[aff], predicate='intersects')
    group = np.unique(np.concatenate([aff, nb]))
    gsub = sub[group]

    # Planar partition of the group's linework.
    noded = shapely.union_all(shapely.boundary(gsub))
    faces = np.array(
        [f for f in shapely.get_parts(shapely.polygonize(shapely.get_parts(noded))) if f.area > 0],
        dtype=object,
    )
    if len(faces) == 0:
        return geoms, stats
    rp = shapely.point_on_surface(faces)

    gtree = STRtree(gsub)
    f_in, f_cov = gtree.query(rp, predicate='within')
    cover: List[List[int]] = [[] for _ in range(len(faces))]
    for f, c in zip(f_in, f_cov):
        cover[int(f)].append(int(c))

    gap_of = np.full(len(faces), -1, dtype=np.int64)
    if len(fillable):
        gp_tree = STRtree(gap_arr)
        p_in, p_gap = gp_tree.query(rp, predicate='within')
        for f, gidx in zip(p_in, p_gap):
            if not cover[int(f)]:
                gap_of[int(f)] = int(gidx)

    owner = np.full(len(faces), -1, dtype=np.int64)  # index into group
    for f, cov in enumerate(cover):
        if len(cov) == 1:
            owner[f] = cov[0]
    overlap_faces = [f for f, cov in enumerate(cover) if len(cov) > 1]
    gap_faces = [f for f in range(len(faces)) if gap_of[f] >= 0]

    # Face adjacency with shared boundary length.
    interest = np.array(overlap_faces + gap_faces, dtype=np.int64)
    adjacency: Dict[int, List[Tuple[int, float]]] = {int(f): [] for f in interest}
    if len(interest):
        ftree = STRtree(faces)
        a_in, a_f = ftree.query(faces[interest], predicate='intersects')
        a_src = interest[a_in]
        keep = a_src != a_f
        a_src, a_f = a_src[keep], a_f[keep]
        if len(a_src):
            shared = shapely.length(
                shapely.intersection(shapely.boundary(faces[a_src]), shapely.boundary(faces[a_f]))
            )
            for s, t, ln in zip(a_src, a_f, shared):
                if ln > 0:
                    adjacency[int(s)].append((int(t), float(ln)))

    garea = areas[idx[group]]

    for f in overlap_faces:
        scores = {c: 0.0 for c in cover[f]}
        for t, ln in adjacency[f]:
            if len(cover[t]) == 1 and cover[t][0] in scores:
                scores[cover[t][0]] += ln
        owner[f] = _pick(scores, garea)
        stats['overlap_faces_resolved'] += 1
        stats['overlap_area_resolved'] += float(faces[f].area)

    # Gaps: group faces by source gap polygon so one gap is one decision unit.
    gap_units: Dict[int, List[int]] = {}
    for f in gap_faces:
        gap_units.setdefault(int(gap_of[f]), []).append(f)
    for gidx, fs in sorted(gap_units.items()):
        scores: Dict[int, float] = {}
        for f in fs:
            for t, ln in adjacency[f]:
                if owner[t] >= 0 and gap_of[t] < 0:
                    scores[int(owner[t])] = scores.get(int(owner[t]), 0.0) + ln
        if len(scores) < 2:
            stats['holes_kept'] += 1
            continue
        stats['gaps_found'] += 1
        winner = _pick(scores, garea)
        for f in fs:
            owner[f] = winner
        stats['gaps_filled'] += 1
        stats['gap_area_filled'] += float(sum(faces[f].area for f in fs))

    if stats['overlap_faces_resolved'] == 0 and stats['gaps_filled'] == 0:
        return geoms, stats

    new = geoms.copy()
    order = np.argsort(owner, kind='stable')
    bounds = np.searchsorted(owner[order], np.arange(len(group) + 1))
    for k, g_local in enumerate(group):
        mine = faces[order[bounds[k]:bounds[k + 1]]]
        pos = idx[g_local]
        if len(mine) == 0:
            new[pos] = None
            continue
        try:
            merged = shapely.coverage_union_all(mine)
        except Exception:  # noqa: BLE001 - fall back to an overlay union
            merged = shapely.union_all(mine)
        merged = _extract_family(merged, 'polygon')
        new[pos] = _match_orientation(merged, geoms[pos])
    return new, stats


def clean_coverage(
    gdf: gpd.GeoDataFrame, max_gap_area: Optional[float] = None, max_passes: int = 3
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Remove overlaps and fill enclosed gaps in a polygon coverage.

    The linework of the affected polygons (and their direct neighbours) is
    noded and polygonized into faces.
    - A face covered by two or more polygons (an overlap) goes to the polygon
      whose exclusive area shares the longest boundary with it; ties go to the
      larger polygon, then to the earlier row.
    - A face covered by no polygon that is an enclosed hole of the coverage (a
      gap) and touches at least two polygons goes to the neighbour with the
      longest shared edge (same tie-break). Holes that touch a single polygon
      are that polygon's own holes and are kept. With max_gap_area set, larger
      gaps are left open.
    Every rebuilt polygon is the union of its faces, so shared borders are
    vertex-for-vertex identical. Attributes and row order are kept. A polygon
    that loses all its area (for example an exact duplicate) is dropped and
    reported in removed_indices. Non-polygon rows are left untouched.

    Args:
        gdf: GeoDataFrame holding a polygon coverage
        max_gap_area: Only fill gaps with area <= this (CRS units); None = all
        max_passes: Safety bound on repeated passes (default 3)

    Returns:
        Tuple of (cleaned_geodataframe, report_dict)
    """
    if max_gap_area is not None:
        max_gap_area = float(max_gap_area)
        if not np.isfinite(max_gap_area) or max_gap_area < 0:
            raise RepairError(f"max_gap_area must be a non-negative number, got {max_gap_area!r}")
    report: Dict[str, Any] = {
        'applicable': False,
        'max_gap_area': max_gap_area,
        'overlaps_found': 0,
        'overlap_faces_resolved': 0,
        'overlap_area_resolved': 0.0,
        'gaps_found': 0,
        'gaps_filled': 0,
        'gap_area_filled': 0.0,
        'gaps_skipped_too_large': 0,
        'holes_kept': 0,
        'geometries_repaired': 0,
        'features_changed': 0,
        'features_removed': 0,
        'removed_indices': [],
        'passes': 0,
        'coverage_valid': None,
    }
    if gdf.empty:
        return gdf.copy(), report

    old = np.array(gdf.geometry.values, dtype=object)
    positions = _positions(old, _POLYGON_TYPES)
    if len(positions) == 0:
        return gdf.copy(), report
    report['applicable'] = True

    work = np.empty(len(positions), dtype=object)
    for k, pos in enumerate(positions):
        g, did = _repair(old[pos], 'polygon')
        report['geometries_repaired'] += int(did)
        work[k] = g if (g is not None and not g.is_empty) else None
    areas = np.array([g.area if g is not None else 0.0 for g in work], dtype=float)
    eps = _extent_eps(work)

    for n in range(max(1, int(max_passes))):
        work, stats = _clean_pass(work, areas, max_gap_area, eps)
        report['passes'] = n + 1
        if n == 0:
            report['overlaps_found'] = stats['overlap_pairs']
            report['gaps_found'] = stats['gaps_found']
            report['gaps_skipped_too_large'] = stats['gaps_skipped_too_large']
            report['holes_kept'] = stats['holes_kept']
        for key in ('overlap_faces_resolved', 'gaps_filled'):
            report[key] += stats[key]
        report['overlap_area_resolved'] += stats['overlap_area_resolved']
        report['gap_area_filled'] += stats['gap_area_filled']
        if stats['overlap_faces_resolved'] == 0 and stats['gaps_filled'] == 0:
            break

    new = old.copy()
    removed_local = []
    for k, pos in enumerate(positions):
        g = work[k]
        if g is None or g.is_empty:
            if old[pos] is not None and not old[pos].is_empty:
                removed_local.append(pos)
            new[pos] = None
        else:
            new[pos] = g

    changed = 0
    for pos in positions:
        a, b = new[pos], old[pos]
        if a is None or b is None:
            continue
        if not a.equals(b):
            changed += 1
    report['features_changed'] = changed

    out = _with_geometry(gdf, new)
    if removed_local:
        report['removed_indices'] = [
            int(i) if isinstance(i, (np.integer, int)) else str(i) for i in gdf.index[removed_local]
        ]
        out = out.drop(index=gdf.index[removed_local])
    report['features_removed'] = len(removed_local)

    survivors = [g for g in work if g is not None and not g.is_empty]
    if survivors:
        try:
            report['coverage_valid'] = bool(shapely.coverage_is_valid(np.array(survivors, dtype=object)))
        except Exception:  # noqa: BLE001 - informational only
            report['coverage_valid'] = None
    return out, report


# --------------------------------------------------------------------------
# 5. coverage_simplify
# --------------------------------------------------------------------------

def _require_coverage_simplify():
    parts = re.findall(r'\d+', shapely.__version__)[:2]
    version = tuple(int(x) for x in parts) if len(parts) == 2 else (0, 0)
    if version < (2, 1) or not hasattr(shapely, 'coverage_simplify'):
        raise RepairError(
            f"coverage simplification needs shapely >= 2.1 (GEOS >= 3.12); "
            f"installed shapely is {shapely.__version__}. Upgrade with: pip install -U 'shapely>=2.1'"
        )
    return shapely.coverage_simplify


def coverage_simplify(
    gdf: gpd.GeoDataFrame, tolerance: float, preserve_boundary: bool = False
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    Topology-preserving simplification of a polygon coverage.

    Uses shapely.coverage_simplify (Visvalingam-Whyatt on shared edges), so
    every border shared by two polygons is simplified once and stays shared:
    no gaps or overlaps appear, which plain per-feature simplification cannot
    guarantee. The input should be a valid coverage (no overlaps, matching
    vertices on shared borders); run clean_coverage or snap_vertices first if
    it is not. Non-polygon rows are left untouched.

    Args:
        gdf: GeoDataFrame holding a polygon coverage
        tolerance: Simplification tolerance in CRS units (must be > 0)
        preserve_boundary: Keep the outer boundary of the coverage unchanged

    Returns:
        Tuple of (simplified_geodataframe, report_dict)

    Raises:
        RepairError: when shapely is older than 2.1
    """
    tol = _check_tolerance(tolerance)
    func = _require_coverage_simplify()
    report: Dict[str, Any] = {
        'applicable': False,
        'tolerance': tol,
        'preserve_boundary': bool(preserve_boundary),
        'input_coverage_valid': None,
        'features_changed': 0,
        'original_vertices': 0,
        'simplified_vertices': 0,
        'vertices_reduced': 0,
        'warnings': [],
    }
    if gdf.empty:
        return gdf.copy(), report

    old = np.array(gdf.geometry.values, dtype=object)
    positions = _positions(old, _POLYGON_TYPES)
    if len(positions) == 0:
        return gdf.copy(), report
    report['applicable'] = True

    sub = old[positions]
    try:
        valid = bool(shapely.coverage_is_valid(sub))
    except Exception:  # noqa: BLE001
        valid = False
    report['input_coverage_valid'] = valid
    if not valid:
        report['warnings'].append(
            'input is not a valid coverage (overlaps or unmatched shared vertices); '
            'run clean_coverage or snap_vertices first for gap-free results'
        )

    simplified = func(sub, tol, simplify_boundary=not preserve_boundary)
    new = old.copy()
    for k, pos in enumerate(positions):
        g = simplified[k]
        g, _ = _repair(g, 'polygon')
        new[pos] = g

    report['original_vertices'] = int(shapely.get_num_coordinates(sub).sum())
    report['simplified_vertices'] = int(shapely.get_num_coordinates(new[positions]).sum())
    report['vertices_reduced'] = report['original_vertices'] - report['simplified_vertices']
    report['features_changed'] = int(_changed(new, old).sum())
    return _with_geometry(gdf, new), report


# --------------------------------------------------------------------------
# Pipeline used by `geolint fix`
# --------------------------------------------------------------------------

def run_repairs(
    gdf: gpd.GeoDataFrame,
    *,
    snap_to: Optional[gpd.GeoDataFrame] = None,
    snap_to_tolerance: Optional[float] = None,
    snap: Optional[float] = None,
    dangles: Optional[float] = None,
    clean: bool = False,
    max_gap_area: Optional[float] = None,
    simplify_coverage: Optional[float] = None,
) -> Tuple[gpd.GeoDataFrame, List[Dict[str, Any]]]:
    """
    Apply the requested repairs in a fixed order: snap-to, snap, fix-dangles,
    clean-coverage, coverage-simplify.

    Returns:
        Tuple of (repaired_geodataframe, operations) where operations is a
        list of report dicts, each with an 'operation' key.
    """
    operations: List[Dict[str, Any]] = []
    if snap_to is not None:
        if snap_to_tolerance is None:
            raise RepairError('snap_to requires snap_to_tolerance')
        gdf, rep = snap_to_layer(gdf, snap_to, snap_to_tolerance)
        operations.append({'operation': 'snap_to_layer', **rep})
    if snap is not None:
        gdf, rep = snap_vertices(gdf, snap)
        operations.append({'operation': 'snap_vertices', **rep})
    if dangles is not None:
        gdf, rep = fix_dangles(gdf, dangles)
        operations.append({'operation': 'fix_dangles', **rep})
    if clean:
        gdf, rep = clean_coverage(gdf, max_gap_area=max_gap_area)
        operations.append({'operation': 'clean_coverage', **rep})
    if simplify_coverage is not None:
        gdf, rep = coverage_simplify(gdf, simplify_coverage)
        operations.append({'operation': 'coverage_simplify', **rep})
    return gdf, operations

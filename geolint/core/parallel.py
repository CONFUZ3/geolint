"""
Parallel execution helpers for the expensive pairwise checks and for batch runs.

The pairwise checks (overlapping polygons, line dangles with a snap tolerance)
are split into spatial tiles. Every tile is processed in its own worker process
(``concurrent.futures.ProcessPoolExecutor``) and the per-tile results are merged
in the parent. The merged result is identical to the serial check:

* Tiles are closed rectangles from a grid whose edges are quantiles of the
  feature bounding-box centres, so dense areas get smaller tiles.
* A feature belongs to every tile its bounding box touches, so any pair of
  interacting features is always present together in at least one tile.
* A pair found in several tiles is reported only by the tile that contains its
  reference point (the lower-left corner of the two bounding boxes'
  intersection), so boundary pairs are never double counted.
* Each worker applies exactly the same predicate, with the same argument order,
  as the serial check.

The coverage-gap check is deliberately left serial: it unions the whole
coverage, and a union assembled from per-tile partial unions differs from the
single global union in the last floating-point bits, which would break the
"same result as serial" guarantee.

If anything goes wrong in the parallel path (for example a GEOS topology error
on an invalid polygon) the serial check is re-run, so callers always get the
serial result or the serial error.
"""

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Point

from geolint.core import checks as _checks

# Below this many candidate features the process-pool overhead outweighs the
# gain, so the serial implementation is used.
PARALLEL_MIN_FEATURES = 2000

# Feature caps grow with the worker count, up to this multiple of the serial cap.
MAX_CAP_MULTIPLIER = 10

# Tiles per worker: more tiles than workers keeps the pool busy when the data is
# unevenly distributed.
_TILES_PER_WORKER = 4


def effective_cap(base_cap: int, workers: int) -> int:
    """
    Feature cap used when running with ``workers`` processes.

    The serial cap is multiplied by the worker count, up to
    ``MAX_CAP_MULTIPLIER`` (so 20,000 polygons becomes at most 200,000).
    """
    workers = max(1, int(workers or 1))
    return int(base_cap) * min(workers, MAX_CAP_MULTIPLIER)


def _tile_edges(values: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    """Monotonic tile edges along one axis from quantiles of ``values``."""
    if n <= 1 or len(values) == 0:
        return np.array([lo, hi], dtype=float)
    inner = np.quantile(values, np.linspace(0.0, 1.0, n + 1)[1:-1])
    edges = np.concatenate([[lo], inner, [hi]]).astype(float)
    return np.maximum.accumulate(edges)


def _grid(bounds: np.ndarray, workers: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build x/y tile edges covering ``bounds`` (an (n, 4) array)."""
    tiles = max(1, workers * _TILES_PER_WORKER)
    side = max(1, int(math.ceil(math.sqrt(tiles))))
    cx = (bounds[:, 0] + bounds[:, 2]) / 2.0
    cy = (bounds[:, 1] + bounds[:, 3]) / 2.0
    xe = _tile_edges(cx, float(bounds[:, 0].min()), float(bounds[:, 2].max()), side)
    ye = _tile_edges(cy, float(bounds[:, 1].min()), float(bounds[:, 3].max()), side)
    return xe, ye


def _owner(edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index of the (closed) tile along one axis that owns each value."""
    n = len(edges) - 1
    return np.clip(np.searchsorted(edges, values, side='right') - 1, 0, n - 1)


def _tile_members(bounds: np.ndarray, xe: np.ndarray, ye: np.ndarray, halo: float = 0.0):
    """
    Yield (ix, iy, member_indices) for each tile with at least one member.

    A feature is a member of every closed tile (grown by ``halo``) that its
    bounding box touches.
    """
    nx = len(xe) - 1
    ny = len(ye) - 1
    minx = bounds[:, 0] - halo
    miny = bounds[:, 1] - halo
    maxx = bounds[:, 2] + halo
    maxy = bounds[:, 3] + halo
    x_lo = np.clip(np.searchsorted(xe[1:], minx, side='left'), 0, nx - 1)
    x_hi = np.clip(np.searchsorted(xe[:-1], maxx, side='right') - 1, 0, nx - 1)
    y_lo = np.clip(np.searchsorted(ye[1:], miny, side='left'), 0, ny - 1)
    y_hi = np.clip(np.searchsorted(ye[:-1], maxy, side='right') - 1, 0, ny - 1)

    buckets: Dict[Tuple[int, int], List[int]] = {}
    for i in range(len(bounds)):
        for ix in range(int(x_lo[i]), int(x_hi[i]) + 1):
            for iy in range(int(y_lo[i]), int(y_hi[i]) + 1):
                buckets.setdefault((ix, iy), []).append(i)
    for (ix, iy), members in sorted(buckets.items()):
        yield ix, iy, np.asarray(members, dtype=np.int64)


def _mp_context():
    """
    Multiprocessing start method for the worker pool.

    ``forkserver`` (the Python 3.14+ default on Linux) where available, else
    ``spawn``. Plain ``fork`` is avoided by default because the parent is
    multi-threaded once numpy is loaded. Override with the GEOLINT_MP_START
    environment variable (fork / forkserver / spawn).
    """
    methods = multiprocessing.get_all_start_methods()
    wanted = os.environ.get('GEOLINT_MP_START', '').strip().lower()
    if wanted in methods:
        return multiprocessing.get_context(wanted)
    if 'forkserver' in methods:
        ctx = multiprocessing.get_context('forkserver')
        # Import the heavy modules once in the server so each worker forks warm.
        ctx.set_forkserver_preload(['__main__', 'geolint.core.parallel'])
        return ctx
    return multiprocessing.get_context('spawn')


def _run_pool(func, tasks: Sequence, workers: int) -> list:
    """Run ``func`` over ``tasks`` in a process pool, preserving task order."""
    if not tasks:
        return []
    n = max(1, min(workers, len(tasks)))
    with ProcessPoolExecutor(max_workers=n, mp_context=_mp_context()) as pool:
        return list(pool.map(func, tasks))


# ---------------------------------------------------------------------------
# Overlapping polygons
# ---------------------------------------------------------------------------

def _overlap_tile(task) -> List[Tuple[int, int]]:
    """
    Worker: overlapping pairs owned by one tile.

    ``task`` is (geoms, positions, ix, iy, xe, ye). Positions are ascending, so
    comparing them reproduces the serial "input_i > tree_j" ordering.
    """
    geoms, positions, ix, iy, xe, ye = task
    if len(geoms) < 2:
        return []
    tree = STRtree(geoms)
    inp, tre = tree.query(geoms, predicate='intersects')
    keep = positions[inp] > positions[tre]
    inp = inp[keep]
    tre = tre[keep]
    if len(inp) == 0:
        return []

    b = shapely.bounds(geoms)
    ref_x = np.maximum(b[inp, 0], b[tre, 0])
    ref_y = np.maximum(b[inp, 1], b[tre, 1])
    own = (_owner(xe, ref_x) == ix) & (_owner(ye, ref_y) == iy)
    inp = inp[own]
    tre = tre[own]
    if len(inp) == 0:
        return []

    # Serial order: a = lower position (tree side), b = higher position.
    areas = shapely.area(shapely.intersection(geoms[tre], geoms[inp]))
    hit = areas > 0
    return [(int(lo), int(hi)) for lo, hi in zip(positions[tre[hit]], positions[inp[hit]])]


def parallel_overlapping_polygons(gdf, force: bool = False, *, workers: int = 2,
                                  min_features: int = None) -> dict:
    """
    Parallel version of ``check_overlapping_polygons`` with an identical result.

    The polygon cap is ``effective_cap(_OVERLAP_FEATURE_CAP, workers)``.
    """
    if min_features is None:
        min_features = PARALLEL_MIN_FEATURES
    if workers <= 1 or gdf.empty:
        return _checks.check_overlapping_polygons(gdf, force=force)

    gdf = gdf.reset_index(drop=True)
    positions = _checks._polygon_positions(gdf)
    cap = effective_cap(_checks._OVERLAP_FEATURE_CAP, workers)
    if len(positions) > cap and not force:
        return {
            'applicable': True,
            'skipped': True,
            'overlap_pair_count': 0,
            'features_involved': 0,
            'sample_pairs': [],
        }
    if len(positions) < max(2, min_features):
        return _checks.check_overlapping_polygons(gdf, force=True)

    try:
        geoms = gdf.geometry.to_numpy()[positions]
        bounds = shapely.bounds(geoms)
        xe, ye = _grid(bounds, workers)
        tasks = [
            (geoms[m], positions[m], ix, iy, xe, ye)
            for ix, iy, m in _tile_members(bounds, xe, ye)
            if len(m) >= 2
        ]
        overlap_pairs = []
        for part in _run_pool(_overlap_tile, tasks, workers):
            overlap_pairs.extend(part)
    except Exception:  # noqa: BLE001 - fall back to the serial result / error
        return _checks.check_overlapping_polygons(gdf, force=True)

    overlap_pairs.sort()
    involved = {p for pair in overlap_pairs for p in pair}
    return {
        'applicable': True,
        'skipped': False,
        'overlap_pair_count': len(overlap_pairs),
        'features_involved': len(involved),
        'sample_pairs': [[int(a), int(b)] for a, b in overlap_pairs[:_checks._MAX_SAMPLE]],
    }


# ---------------------------------------------------------------------------
# Line dangles (snap tolerance > 0)
# ---------------------------------------------------------------------------

def _dangle_tile(task) -> List[Tuple[int, bool]]:
    """
    Worker: connectivity of the endpoints owned by one tile.

    ``task`` is (coords, global_ids, owned_mask, tolerance). ``coords`` holds the
    owned endpoints plus every endpoint in the tolerance halo around the tile.
    """
    coords, ids, owned, tolerance = task
    pts = [Point(c) for c in coords]
    tree = STRtree(pts)
    out = []
    for local in np.where(owned)[0]:
        me = ids[local]
        connected = False
        for j in tree.query(pts[local].buffer(tolerance), predicate='intersects'):
            if ids[int(j)] != me:
                connected = True
                break
        out.append((int(me), connected))
    return out


def _parallel_connected_mask(records, tolerance: float, workers: int) -> List[bool]:
    """Parallel equivalent of ``checks._endpoint_connected_mask`` for tolerance > 0."""
    coords = np.asarray([c for (_, _, c) in records], dtype=float)
    bounds = np.column_stack([coords, coords])
    xe, ye = _grid(bounds, workers)
    owner_x = _owner(xe, coords[:, 0])
    owner_y = _owner(ye, coords[:, 1])
    # A halo of twice the tolerance comfortably contains every buffer polygon;
    # extra candidates outside the buffer fail the predicate exactly as in serial.
    halo = 2.0 * float(tolerance)
    tasks = []
    for ix, iy, members in _tile_members(bounds, xe, ye, halo=halo):
        owned = (owner_x[members] == ix) & (owner_y[members] == iy)
        if not owned.any():
            continue
        tasks.append((coords[members], members, owned, float(tolerance)))

    connected = [False] * len(records)
    for part in _run_pool(_dangle_tile, tasks, workers):
        for idx, conn in part:
            connected[idx] = conn
    return connected


def parallel_line_dangles(gdf, *, tolerance: float = 0.0, force: bool = False,
                          workers: int = 2, min_features: int = None) -> dict:
    """
    Parallel version of ``check_line_dangles`` with an identical result.

    Only the tolerance > 0 path is pairwise; exact matching (tolerance 0) is a
    linear hash count and stays serial. The line cap is
    ``effective_cap(_LINE_FEATURE_CAP, workers)``.
    """
    if min_features is None:
        min_features = PARALLEL_MIN_FEATURES
    if workers <= 1 or gdf.empty:
        return _checks.check_line_dangles(gdf, tolerance=tolerance, force=force)

    gdf = gdf.reset_index(drop=True)
    positions = _checks._line_positions(gdf)
    cap = effective_cap(_checks._LINE_FEATURE_CAP, workers)
    if len(positions) > cap and not force:
        return {
            'applicable': True,
            'skipped': True,
            'tolerance': float(tolerance),
            'dangle_count': 0,
            'sample_endpoints': [],
        }
    if not tolerance or tolerance <= 0 or len(positions) < max(2, min_features):
        return _checks.check_line_dangles(gdf, tolerance=tolerance, force=True)

    geoms = gdf.geometry.to_numpy()
    records = []
    for pos in positions:
        for part in _checks._iter_line_parts(geoms[pos]):
            for end_label, coord in _checks._part_endpoints(part):
                records.append((int(pos), end_label, coord))
    if not records:
        return _checks.check_line_dangles(gdf, tolerance=tolerance, force=True)

    try:
        connected = _parallel_connected_mask(records, tolerance, workers)
    except Exception:  # noqa: BLE001 - fall back to the serial result / error
        return _checks.check_line_dangles(gdf, tolerance=tolerance, force=True)

    dangles = [rec for rec, conn in zip(records, connected) if not conn]
    sample = [
        {'feature_index': fpos, 'end': end_label, 'coord': [float(c[0]), float(c[1])]}
        for (fpos, end_label, c) in dangles[:_checks._MAX_SAMPLE]
    ]
    return {
        'applicable': True,
        'skipped': False,
        'tolerance': float(tolerance),
        'dangle_count': len(dangles),
        'sample_endpoints': sample,
    }


def parallel_pseudo_nodes(gdf, *, force: bool = False, workers: int = 2) -> dict:
    """
    ``check_pseudo_nodes`` with the worker-scaled line cap.

    Pseudo-node detection is a linear hash count, so it runs serially; only the
    cap changes with ``workers``.
    """
    if workers <= 1:
        return _checks.check_pseudo_nodes(gdf, force=force)
    positions = _checks._line_positions(gdf.reset_index(drop=True)) if not gdf.empty else []
    cap = effective_cap(_checks._LINE_FEATURE_CAP, workers)
    within_cap = len(positions) <= cap
    return _checks.check_pseudo_nodes(gdf, force=force or within_cap)


# ---------------------------------------------------------------------------
# Batch: validate many files in parallel
# ---------------------------------------------------------------------------

def _validate_one(task):
    path, kwargs = task
    from geolint.core.validation import run_validation
    return run_validation(path, **kwargs)


def validate_files(paths: Sequence, *, workers: int = 1, **kwargs) -> list:
    """
    Run ``run_validation`` on each path and return [(report, gdf), ...] in input order.

    With ``workers`` > 1 the files are validated in a process pool.
    """
    tasks = [(p, kwargs) for p in paths]
    if workers <= 1 or len(tasks) <= 1:
        return [_validate_one(t) for t in tasks]
    return _run_pool(_validate_one, tasks, workers)

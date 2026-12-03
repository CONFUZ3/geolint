"""
Line network analysis: connectivity (disconnected subnetworks) and flow
direction consistency for a single line layer.

The network is a node graph built from line part endpoints. Endpoints are
merged into one node when they coincide exactly (tolerance 0, compared after
rounding to 10 decimals) or lie within ``tolerance`` of each other (chained
transitively). Optionally, lines that cross or touch away from their endpoints
are also treated as connected. Connected components are found with a small
union-find, so no graph library is needed.

``check_network`` is wired into ``run_checks`` under
``checks['topology']['network']``; ``analyze_network`` backs the
``geolint network`` command.
"""

from collections import Counter
from pathlib import Path
from typing import Dict, Optional

import geopandas as gpd
import numpy as np
import shapely
from shapely import STRtree

_MAX_SAMPLE = 20

# Line feature count above which network analysis is skipped unless forced.
_NETWORK_FEATURE_CAP = 50000

# Minimum share of usable geometries that must be lines for the analysis to run.
_MIN_LINE_SHARE = 0.5

_LINE_TYPES = (1, 2, 5)  # LineString, LinearRing, MultiLineString

_ROUND_DIGITS = 10


class _UnionFind:
    """Array-backed union-find with path halving and union by size."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def roots(self) -> np.ndarray:
        return np.fromiter((self.find(i) for i in range(len(self.parent))),
                           dtype=np.int64, count=len(self.parent))


def _near_pairs(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Index pairs (2, N) of distinct points within ``tolerance`` of each other."""
    coords = shapely.get_coordinates(points)
    boxes = shapely.box(coords[:, 0] - tolerance, coords[:, 1] - tolerance,
                        coords[:, 0] + tolerance, coords[:, 1] + tolerance)
    pairs = STRtree(points).query(boxes)
    keep = pairs[0] < pairs[1]
    pairs = pairs[:, keep]
    if pairs.shape[1]:
        close = shapely.distance(points[pairs[0]], points[pairs[1]]) <= tolerance
        pairs = pairs[:, close]
    return pairs


def _base(tolerance, use_intersections) -> Dict:
    return {
        'applicable': False,
        'skipped': False,
        'tolerance': float(tolerance or 0.0),
        'use_intersections': bool(use_intersections),
    }


def _empty_connectivity(tolerance, use_intersections, **extra) -> Dict:
    return {
        **_base(tolerance, use_intersections),
        'line_feature_count': 0,
        'edge_count': 0,
        'node_count': 0,
        'component_count': 0,
        'largest_component_edges': 0,
        'components': [],
        'disconnected_feature_count': 0,
        'sample_indices': [],
        'degree_histogram': {},
        'dangle_node_count': 0,
        **extra,
    }


def _empty_direction(enabled, **extra) -> Dict:
    return {
        'applicable': False,
        'skipped': False,
        'enabled': bool(enabled),
        'degree2_node_count': 0,
        'flip_count': 0,
        'head_to_head': 0,
        'tail_to_tail': 0,
        'sample_nodes': [],
        'sample_indices': [],
        **extra,
    }


def analyze_network(gdf: gpd.GeoDataFrame, *, tolerance: float = 0.0,
                    use_intersections: bool = False, check_direction: bool = True,
                    force: bool = False, full: bool = False) -> Dict:
    """
    Build the node graph of a line layer and analyse it.

    Args:
        gdf: Layer to analyse. It must be predominantly lines (at least half of
            the usable geometries); otherwise the result is not applicable.
        tolerance: Endpoints closer than this are the same node.
        use_intersections: Also connect lines that cross or touch anywhere.
        check_direction: Run the flow direction check at degree-2 nodes.
        force: Run past the line feature cap.
        full: Also return complete (uncapped) per-feature lists under
            'disconnected_indices', 'direction_flip_indices', 'dangle_indices'
            and 'feature_component' (rank of the component holding each
            feature's first part, 0 = largest, -1 = not a line). These are
            numpy-free Python lists, but can be large.

    Returns:
        {'connectivity': {...}, 'direction': {...}} plus the full lists when
        ``full`` is True.
    """
    tolerance = float(tolerance or 0.0)
    conn = _empty_connectivity(tolerance, use_intersections)
    direc = _empty_direction(check_direction)
    out = {'connectivity': conn, 'direction': direc}
    if full:
        out.update({'disconnected_indices': [], 'direction_flip_indices': [],
                    'dangle_indices': [], 'feature_component': []})

    if gdf is None or len(gdf) == 0:
        return out
    geoms = np.asarray(gdf.geometry.to_numpy(), dtype=object)
    if full:
        out['feature_component'] = [-1] * len(geoms)
    usable = ~shapely.is_missing(geoms) & ~shapely.is_empty(geoms)
    line_mask = usable & np.isin(shapely.get_type_id(geoms), _LINE_TYPES)
    n_usable = int(usable.sum())
    n_lines = int(line_mask.sum())
    if n_lines == 0 or n_lines < _MIN_LINE_SHARE * n_usable:
        reason = 'layer is not predominantly lines'
        conn['reason'] = direc['reason'] = reason
        return out

    conn['line_feature_count'] = n_lines
    if n_lines > _NETWORK_FEATURE_CAP and not force:
        conn.update(applicable=True, skipped=True)
        direc.update(applicable=bool(check_direction), skipped=True)
        return out

    line_pos = np.where(line_mask)[0]
    parts, idx = shapely.get_parts(geoms[line_pos], return_index=True)
    keep = ~shapely.is_empty(parts) & (shapely.get_num_points(parts) >= 2)
    parts, idx = parts[keep], idx[keep]
    edge_feat = line_pos[idx]
    n_edges = len(parts)
    conn['applicable'] = True
    direc['applicable'] = bool(check_direction)
    if n_edges == 0:
        return out

    starts = shapely.get_coordinates(shapely.get_point(parts, 0))
    ends = shapely.get_coordinates(shapely.get_point(parts, -1))
    all_pts = np.vstack([starts, ends])

    # --- node assignment -------------------------------------------------- #
    if tolerance > 0:
        pt_geoms = shapely.points(all_pts)
        uf_pts = _UnionFind(len(all_pts))
        for a, b in _near_pairs(pt_geoms, tolerance).T.tolist():
            uf_pts.union(a, b)
        _, first, node_of = np.unique(uf_pts.roots(), return_index=True,
                                      return_inverse=True)
        node_xy = all_pts[first]
    else:
        keys = np.round(all_pts, _ROUND_DIGITS)
        node_xy, node_of = np.unique(keys, axis=0, return_inverse=True)
    node_of = np.asarray(node_of).reshape(-1)
    start_node = node_of[:n_edges]
    end_node = node_of[n_edges:]
    n_nodes = int(node_of.max()) + 1

    # --- connected components -------------------------------------------- #
    uf = _UnionFind(n_nodes)
    for s, e in zip(start_node.tolist(), end_node.tolist()):
        uf.union(s, e)
    if use_intersections and n_edges > 1:
        pairs = STRtree(parts).query(parts, predicate='intersects')
        pairs = pairs[:, pairs[0] < pairs[1]]
        for a, b in zip(start_node[pairs[0]].tolist(), start_node[pairs[1]].tolist()):
            uf.union(a, b)
    node_root = uf.roots()
    _, edge_comp = np.unique(node_root[start_node], return_inverse=True)
    edge_comp = np.asarray(edge_comp).reshape(-1)
    n_comp = int(edge_comp.max()) + 1

    lengths = shapely.length(parts)
    comp_edges = np.bincount(edge_comp, minlength=n_comp)
    comp_length = np.bincount(edge_comp, weights=lengths, minlength=n_comp)
    comp_features = [set() for _ in range(n_comp)]
    for c, f in zip(edge_comp.tolist(), edge_feat.tolist()):
        comp_features[c].add(f)
    # Rank components: most edges first, then longest.
    order = sorted(range(n_comp), key=lambda c: (-comp_edges[c], -comp_length[c], c))
    rank = np.empty(n_comp, dtype=np.int64)
    rank[order] = np.arange(n_comp)
    largest = order[0]

    disconnected = sorted({f for c in order[1:] for f in comp_features[c]})

    # --- degrees ---------------------------------------------------------- #
    degree = np.bincount(node_of, minlength=n_nodes)
    histogram = Counter(degree.tolist())
    dangle_nodes = np.where(degree == 1)[0]

    conn.update({
        'edge_count': int(n_edges),
        'node_count': n_nodes,
        'component_count': n_comp,
        'largest_component_edges': int(comp_edges[largest]),
        'components': [
            {'rank': int(rank[c]), 'edges': int(comp_edges[c]),
             'features': len(comp_features[c]), 'length': float(comp_length[c])}
            for c in order[:_MAX_SAMPLE]
        ],
        'disconnected_feature_count': len(disconnected),
        'sample_indices': disconnected[:_MAX_SAMPLE],
        'degree_histogram': {str(k): int(v) for k, v in sorted(histogram.items())},
        'dangle_node_count': int(len(dangle_nodes)),
    })

    # --- direction consistency ------------------------------------------- #
    flip_features = set()
    if check_direction:
        inc_node = node_of
        inc_edge = np.concatenate([np.arange(n_edges), np.arange(n_edges)])
        inc_is_end = np.concatenate([np.zeros(n_edges, bool), np.ones(n_edges, bool)])
        order_inc = np.argsort(inc_node, kind='stable')
        offsets = np.concatenate([[0], np.cumsum(degree)])
        deg2 = np.where(degree == 2)[0]
        first = order_inc[offsets[deg2]]
        second = order_inc[offsets[deg2] + 1]
        distinct = inc_edge[first] != inc_edge[second]
        deg2, first, second = deg2[distinct], first[distinct], second[distinct]
        same_kind = inc_is_end[first] == inc_is_end[second]
        flip_nodes = deg2[same_kind]
        f1 = edge_feat[inc_edge[first[same_kind]]]
        f2 = edge_feat[inc_edge[second[same_kind]]]
        heads = inc_is_end[first[same_kind]]
        samples = []
        for node, a, b, head in zip(flip_nodes.tolist(), f1.tolist(), f2.tolist(),
                                    heads.tolist()):
            flip_features.update((a, b))
            if len(samples) < _MAX_SAMPLE:
                samples.append({
                    'coord': [float(node_xy[node][0]), float(node_xy[node][1])],
                    'feature_indices': sorted({int(a), int(b)}),
                    'kind': 'head_to_head' if head else 'tail_to_tail',
                })
        n_head = int(heads.sum())
        direc.update({
            'degree2_node_count': int(len(deg2)),
            'flip_count': int(len(flip_nodes)),
            'head_to_head': n_head,
            'tail_to_tail': int(len(flip_nodes)) - n_head,
            'sample_nodes': samples,
            'sample_indices': sorted(flip_features)[:_MAX_SAMPLE],
        })

    if full:
        dangle_feats = set()
        inc_edge_all = np.concatenate([np.arange(n_edges), np.arange(n_edges)])
        is_dangle = np.isin(node_of, dangle_nodes)
        dangle_feats.update(edge_feat[inc_edge_all[is_dangle]].tolist())
        feature_component = out['feature_component']
        for c, f in zip(edge_comp.tolist(), edge_feat.tolist()):
            if feature_component[f] == -1:
                feature_component[f] = int(rank[c])
        out['disconnected_indices'] = [int(f) for f in disconnected]
        out['direction_flip_indices'] = sorted(int(f) for f in flip_features)
        out['dangle_indices'] = sorted(int(f) for f in dangle_feats)
    return out


def check_network(gdf: gpd.GeoDataFrame, *, tolerance: float = 0.0,
                  use_intersections: bool = False, check_direction: bool = True,
                  force: bool = False) -> Dict:
    """
    Network checks for ``run_checks``: returns
    ``{'connectivity': {...}, 'direction': {...}}`` with capped samples.
    The input is re-indexed positionally first.
    """
    if gdf is not None and len(gdf):
        gdf = gdf.reset_index(drop=True)
    return analyze_network(gdf, tolerance=tolerance, use_intersections=use_intersections,
                           check_direction=check_direction, force=force)


def network_report(gdf: gpd.GeoDataFrame, *, tolerance: float = 0.0,
                   use_intersections: bool = False, check_direction: bool = True,
                   force: bool = False) -> Dict:
    """
    Full report for the ``geolint network`` command: graph statistics,
    components, dangles (via the existing dangle check), degree histogram and
    direction flips, plus complete per-feature lists for the error layer.
    """
    from geolint.core.checks import check_line_dangles

    gdf = gdf.reset_index(drop=True) if gdf is not None and len(gdf) else gdf
    result = analyze_network(gdf, tolerance=tolerance, use_intersections=use_intersections,
                             check_direction=check_direction, force=force, full=True)
    if gdf is not None and len(gdf):
        result['dangles'] = check_line_dangles(gdf, tolerance=tolerance, force=force)
    else:
        result['dangles'] = {'applicable': False, 'dangle_count': 0, 'sample_endpoints': []}
    return result


def write_network_error_layer(gdf: gpd.GeoDataFrame, result: Dict, output_path) -> Path:
    """
    Write the features flagged by ``network_report`` to a GeoJSON error layer.

    Properties: geolint_index (positional), geolint_issues (comma-separated:
    disconnected, direction_flip, dangle) and geolint_component (component rank,
    0 = largest). An empty FeatureCollection is written when nothing is flagged.
    """
    import json

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    issues: Dict[int, list] = {}
    for key, label in (('disconnected_indices', 'disconnected'),
                       ('direction_flip_indices', 'direction_flip'),
                       ('dangle_indices', 'dangle')):
        for i in result.get(key) or []:
            issues.setdefault(int(i), []).append(label)
    if not issues:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({'type': 'FeatureCollection', 'features': []}, f)
        return output_path
    gdf = gdf.reset_index(drop=True)
    positions = sorted(issues)
    comp = result.get('feature_component') or []
    subset = gdf.iloc[positions].copy()
    subset['geolint_index'] = positions
    subset['geolint_issues'] = [', '.join(issues[p]) for p in positions]
    subset['geolint_component'] = [comp[p] if p < len(comp) else -1 for p in positions]
    subset.to_file(output_path, driver='GeoJSON')
    return output_path


def strip_full_lists(result: Dict, *, max_items: Optional[int] = _MAX_SAMPLE) -> Dict:
    """Copy of a network_report result with the per-feature lists capped for display."""
    out = dict(result)
    for key in ('disconnected_indices', 'direction_flip_indices', 'dangle_indices'):
        if key in out:
            out[key] = list(out[key])[:max_items]
    out.pop('feature_component', None)
    return out

"""
Tests for geolint.core.repair (topology repair operations).

Every scenario is a small hand-built layer with a known defect. Tests assert
the exact repaired geometry where practical, and that the existing checks in
geolint.core.checks report no remaining overlaps / gaps after repair.
"""

import math

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from geolint.core import repair
from geolint.core.checks import (
    check_coverage_gaps,
    check_line_dangles,
    check_overlapping_polygons,
)
from geolint.core.geometry import simplify_geometries
from geolint.core.repair import (
    RepairError,
    clean_coverage,
    coverage_simplify,
    fix_dangles,
    run_repairs,
    snap_to_layer,
    snap_vertices,
)

J = 0.003  # jitter applied to the shared corner of the 2x2 grid


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def jittered_grid():
    """2x2 grid of unit squares whose shared centre vertex was digitized 4 times."""
    geoms = [
        Polygon([(0, 0), (1, 0), (1 + J, 1 - J), (0, 1)]),
        Polygon([(1, 0), (2, 0), (2, 1), (1 - J, 1 + J)]),
        Polygon([(0, 1 + J), (1, 1), (1, 2), (0, 2)]),
        Polygon([(1 + J, 1), (2, 1), (2, 2), (1, 2)]),
    ]
    return gpd.GeoDataFrame(
        {'id': [1, 2, 3, 4], 'name': ['sw', 'se', 'nw', 'ne']},
        geometry=geoms, crs='EPSG:3857',
    )


def overlap_gap_coverage():
    """
    A | gap | B in the middle row, C on top, a bottom bar D that overlaps the
    lower 0.1 of A and B. The gap strip (x 1..1.05, y 0.1..1) is enclosed.
    """
    geoms = [
        box(0, 0, 1, 1),        # A
        box(1.05, 0, 2, 1),     # B
        box(0, 1, 2, 2),        # C
        box(0, -1, 2, 0.1),     # D overlaps A and B
    ]
    return gpd.GeoDataFrame(
        {'id': [1, 2, 3, 4], 'name': list('ABCD')}, geometry=geoms, crs='EPSG:3857'
    )


def line_network():
    """Roads with one undershoot (C), one overshoot (D) and one T undershoot (F)."""
    lines = [
        LineString([(0, 0), (10, 0)]),        # A
        LineString([(10, 0), (20, 0)]),       # B
        LineString([(10, 10), (10, 0.5)]),    # C: stops 0.5 short of node (10, 0)
        LineString([(20, 10), (20, -0.3)]),   # D: runs 0.3 past node (20, 0)
        LineString([(20, 0), (30, 0)]),       # E
        LineString([(5, 5), (5, 0.4)]),       # F: stops 0.4 short of A's interior
    ]
    return gpd.GeoDataFrame({'id': list(range(6))}, geometry=lines, crs='EPSG:3857')


def t_layout():
    """
    A top polygon sharing a wiggly border with two bottom polygons. The node
    at x=3 sits in the middle of the top polygon's bottom edge, so per-feature
    Douglas-Peucker simplification drops it on one side only.
    """
    xs = np.linspace(0, 6, 25)
    ys = 3 + 0.12 * np.sin(xs * 4.1)
    ys[0] = ys[-1] = 3
    border = list(zip(xs, ys))
    top = Polygon(border + [(6, 6), (0, 6)])
    bottom_left = Polygon([(0, 0), (3, 0)] + border[12::-1])
    bottom_right = Polygon([(3, 0), (6, 0)] + border[:11:-1])
    return gpd.GeoDataFrame(
        {'id': [1, 2, 3]}, geometry=[top, bottom_left, bottom_right], crs='EPSG:3857'
    )


def assert_clean_coverage(gdf):
    assert check_overlapping_polygons(gdf)['overlap_pair_count'] == 0
    assert check_coverage_gaps(gdf)['gap_count'] == 0


# --------------------------------------------------------------------------- #
# snap_vertices
# --------------------------------------------------------------------------- #

class TestSnapVertices:
    def test_fixture_is_broken(self):
        g = jittered_grid()
        assert check_overlapping_polygons(g)['overlap_pair_count'] > 0
        assert check_coverage_gaps(g)['gap_count'] > 0

    def test_grid_shares_one_centre_vertex(self):
        g = jittered_grid()
        out, rep = snap_vertices(g, 0.01)
        assert_clean_coverage(out)
        assert shapely.coverage_is_valid(out.geometry.values)
        # The cluster's lexicographically smallest member is the shared position.
        centre = (1 - J, 1 + J)
        for geom in out.geometry:
            assert centre in [tuple(c) for c in geom.exterior.coords]
        assert rep['vertices_moved'] == 4  # distinct (feature, vertex) pairs
        assert rep['features_changed'] == 3
        assert rep['geometries_repaired'] == 0
        assert list(out['name']) == ['sw', 'se', 'nw', 'ne']
        assert list(out.index) == list(g.index)

    def test_order_independent(self):
        g = jittered_grid()
        out1, _ = snap_vertices(g, 0.01)
        out2, _ = snap_vertices(g.iloc[::-1], 0.01)
        out2 = out2.sort_values('id')
        for a, b in zip(out1.geometry, out2.geometry):
            assert shapely.equals_exact(a, b, 0.0)

    def test_tolerance_below_jitter_changes_nothing(self):
        g = jittered_grid()
        out, rep = snap_vertices(g, 1e-6)
        assert rep['features_changed'] == 0
        assert rep['vertices_moved'] == 0
        for a, b in zip(out.geometry, g.geometry):
            assert shapely.equals_exact(a, b, 0.0)

    def test_t_junction_vertex_inserted(self):
        top = box(0, 1, 2, 2)
        left = Polygon([(0, 0), (1, 0), (1, 1.001), (0, 1)])
        right = Polygon([(1, 0), (2, 0), (2, 1), (1, 1.001)])
        g = gpd.GeoDataFrame({'id': [1, 2, 3]}, geometry=[top, left, right], crs='EPSG:3857')
        assert check_overlapping_polygons(g)['overlap_pair_count'] > 0
        out, rep = snap_vertices(g, 0.01)
        assert rep['vertices_inserted'] == 1
        assert (1.0, 1.001) in [tuple(c) for c in out.geometry.iloc[0].exterior.coords]
        assert_clean_coverage(out)
        assert shapely.coverage_is_valid(out.geometry.values)

    def test_collapsed_polygon_reported(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]}, geometry=[box(0, 0, 0.001, 0.001), box(5, 5, 6, 6)], crs='EPSG:3857'
        )
        out, rep = snap_vertices(g, 0.01)
        assert rep['geometries_emptied'] == 1
        assert out.geometry.iloc[0].is_empty
        assert out.geometry.iloc[1].equals(box(5, 5, 6, 6))
        assert len(out) == 2

    def test_points_cluster(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2, 3]}, geometry=[Point(0, 0), Point(0.004, 0), Point(5, 5)], crs='EPSG:3857'
        )
        out, rep = snap_vertices(g, 0.01)
        assert out.geometry.iloc[1].equals(Point(0, 0))
        assert out.geometry.iloc[2].equals(Point(5, 5))
        assert rep['features_changed'] == 1

    def test_null_and_empty_rows_kept(self):
        g = jittered_grid()
        extra = gpd.GeoDataFrame(
            {'id': [5, 6], 'name': ['null', 'empty']}, geometry=[None, Polygon()], crs='EPSG:3857'
        )
        g = gpd.GeoDataFrame(
            gpd.pd.concat([g, extra], ignore_index=True), geometry='geometry', crs='EPSG:3857'
        )
        out, _ = snap_vertices(g, 0.01)
        assert len(out) == 6
        assert out.geometry.iloc[4] is None
        assert out.geometry.iloc[5].is_empty
        assert_clean_coverage(out)

    def test_z_values_preserved(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]},
            geometry=[LineString([(0, 0, 1), (1, 0, 2)]), LineString([(1.004, 0, 7), (2, 0, 8)])],
            crs='EPSG:3857',
        )
        out, _ = snap_vertices(g, 0.01)
        coords = list(out.geometry.iloc[1].coords)
        assert coords[0] == (1.0, 0.0, 7.0)

    def test_empty_gdf(self):
        g = gpd.GeoDataFrame({'id': []}, geometry=[], crs='EPSG:3857')
        out, rep = snap_vertices(g, 1.0)
        assert out.empty
        assert rep['features_changed'] == 0

    @pytest.mark.parametrize('tol', [0, -1, float('nan'), 'abc'])
    def test_bad_tolerance(self, tol):
        with pytest.raises(RepairError):
            snap_vertices(jittered_grid(), tol)


# --------------------------------------------------------------------------- #
# snap_to_layer
# --------------------------------------------------------------------------- #

class TestSnapToLayer:
    def reference(self, crs='EPSG:3857'):
        # Reference parcel to the left of x = 1, with a vertex in the middle of its right edge.
        ref = Polygon([(0, 0), (1, 0), (1, 0.5), (1, 1), (0, 1)])
        return gpd.GeoDataFrame({'rid': [1]}, geometry=[ref], crs=crs)

    def test_vertices_and_edges_snap(self):
        # Neighbour digitized with jitter: corners near reference corners, one
        # vertex near the reference edge, and no vertex at the reference node (1, 0.5).
        nb = Polygon([(1.004, -0.003), (2, 0), (2, 1), (0.997, 1.002), (1.003, 0.8)])
        g = gpd.GeoDataFrame({'id': [7]}, geometry=[nb], crs='EPSG:3857')
        ref = self.reference()
        assert check_overlapping_polygons(gpd.pd.concat([ref, g]))['overlap_pair_count'] == 1
        out, rep = snap_to_layer(g, ref, 0.01)
        coords = [tuple(c) for c in out.geometry.iloc[0].exterior.coords]
        assert (1.0, 0.0) in coords
        assert (1.0, 1.0) in coords
        assert (1.0, 0.8) in coords          # snapped onto the reference edge
        assert (1.0, 0.5) in coords          # reference node inserted
        assert rep['vertices_snapped_to_vertices'] == 2
        assert rep['vertices_snapped_to_edges'] == 1
        assert rep['vertices_inserted'] == 1
        assert rep['features_changed'] == 1
        combined = gpd.GeoDataFrame(
            gpd.pd.concat([ref, out], ignore_index=True), geometry='geometry', crs='EPSG:3857'
        )
        assert_clean_coverage(combined)
        # The reference is read-only, so it does not gain the (1, 0.8) vertex;
        # the borders still coincide exactly (zero overlap, zero gap).
        assert out['id'].tolist() == [7]

    def test_reference_untouched(self):
        ref = self.reference()
        before = ref.geometry.iloc[0].wkb
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[box(1.002, 0, 2, 1)], crs='EPSG:3857')
        snap_to_layer(g, ref, 0.01)
        assert ref.geometry.iloc[0].wkb == before

    def test_vertices_only(self):
        nb = Polygon([(1.004, -0.003), (2, 0), (2, 1), (0.997, 1.002), (1.003, 0.8)])
        g = gpd.GeoDataFrame({'id': [7]}, geometry=[nb], crs='EPSG:3857')
        out, rep = snap_to_layer(g, self.reference(), 0.01, snap_edges=False)
        coords = [tuple(c) for c in out.geometry.iloc[0].exterior.coords]
        assert (1.003, 0.8) in coords
        assert (1.0, 0.5) not in coords
        assert rep['vertices_snapped_to_edges'] == 0
        assert rep['vertices_inserted'] == 0

    def test_nearest_reference_vertex_wins(self):
        ref = gpd.GeoDataFrame({'rid': [1, 2]}, geometry=[Point(0, 0), Point(0.01, 0)], crs='EPSG:3857')
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[Point(0.008, 0)], crs='EPSG:3857')
        out, _ = snap_to_layer(g, ref, 0.05)
        assert out.geometry.iloc[0].equals(Point(0.01, 0))

    def test_crs_mismatch_raises(self):
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[box(1, 0, 2, 1)], crs='EPSG:3857')
        with pytest.raises(RepairError, match='CRS'):
            snap_to_layer(g, self.reference('EPSG:4326'), 0.01)

    def test_missing_crs_on_one_side_raises(self):
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[box(1, 0, 2, 1)])
        with pytest.raises(RepairError, match='CRS'):
            snap_to_layer(g, self.reference(), 0.01)

    def test_both_without_crs_allowed(self):
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[box(1.002, 0, 2, 1)])
        ref = gpd.GeoDataFrame({'rid': [1]}, geometry=[box(0, 0, 1, 1)])
        out, rep = snap_to_layer(g, ref, 0.01)
        assert rep['features_changed'] == 1
        assert out.geometry.iloc[0].equals(box(1, 0, 2, 1))

    def test_empty_inputs(self):
        empty = gpd.GeoDataFrame({'id': []}, geometry=[], crs='EPSG:3857')
        out, rep = snap_to_layer(empty, self.reference(), 0.01)
        assert out.empty and rep['features_changed'] == 0
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[box(1, 0, 2, 1)], crs='EPSG:3857')
        out, rep = snap_to_layer(g, empty, 0.01)
        assert rep['features_changed'] == 0


# --------------------------------------------------------------------------- #
# fix_dangles
# --------------------------------------------------------------------------- #

class TestFixDangles:
    def test_network_exact_outcome(self):
        g = line_network()
        assert check_line_dangles(g)['dangle_count'] == 8
        out, rep = fix_dangles(g, 1.0)
        wkt = list(out.geometry.to_wkt())
        assert wkt == [
            'LINESTRING (0 0, 5 0, 10 0)',     # node for F inserted
            'LINESTRING (10 0, 20 0)',
            'LINESTRING (10 10, 10 0)',        # extended
            'LINESTRING (20 10, 20 0)',        # trimmed
            'LINESTRING (20 0, 30 0)',
            'LINESTRING (5 5, 5 0)',           # extended onto A
        ]
        assert rep['dangles_found'] == 8
        assert rep['extended'] == 2
        assert rep['trimmed'] == 1
        assert rep['unresolved'] == 5
        assert rep['features_changed'] == 4

    def test_remaining_dangles_are_network_ends(self):
        out, _ = fix_dangles(line_network(), 1.0)
        res = check_line_dangles(out)
        coords = {tuple(s['coord']) for s in res['sample_endpoints']}
        # Network terminals, plus F's T-junction end: check_line_dangles only
        # counts endpoint-to-endpoint connections, and A runs through (5, 0).
        assert coords == {(0, 0), (10, 10), (20, 10), (30, 0), (5, 5), (5, 0)}
        assert res['dangle_count'] == 6

    def test_order_independent(self):
        g = line_network()
        out1, _ = fix_dangles(g, 1.0)
        out2, _ = fix_dangles(g.iloc[::-1], 1.0)
        out2 = out2.sort_values('id')
        assert list(out1.geometry.to_wkt()) == list(out2.geometry.to_wkt())

    def test_small_tolerance_leaves_lines(self):
        g = line_network()
        out, rep = fix_dangles(g, 0.1)
        assert rep['extended'] == 0 and rep['trimmed'] == 0
        assert rep['features_changed'] == 0
        assert list(out.geometry.to_wkt()) == list(g.geometry.to_wkt())

    def test_facing_dangles_close_once(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]},
            geometry=[LineString([(0, 0), (5, 0)]), LineString([(5.5, 0), (10, 0)])],
            crs='EPSG:3857',
        )
        out, rep = fix_dangles(g, 1.0)
        assert rep['extended'] == 1
        assert out.geometry.iloc[0].equals(LineString([(0, 0), (5.5, 0)]))
        assert out.geometry.iloc[1].equals(LineString([(5.5, 0), (10, 0)]))
        assert math.isclose(out.geometry.length.sum(), 10.0)
        assert check_line_dangles(out)['dangle_count'] == 2

    def test_multilinestring_feature(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]},
            geometry=[
                MultiLineString([[(0, 0), (10, 0)], [(20, 0), (30, 0)]]),
                LineString([(10, 5), (10, 0.2)]),
            ],
            crs='EPSG:3857',
        )
        out, rep = fix_dangles(g, 0.5)
        assert out.geometry.iloc[0].geom_type == 'MultiLineString'
        assert out.geometry.iloc[1].equals(LineString([(10, 5), (10, 0)]))
        assert rep['extended'] == 1

    def test_overshoot_at_start(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]},
            geometry=[LineString([(0, 0), (10, 0)]), LineString([(5, -0.2), (5, 8)])],
            crs='EPSG:3857',
        )
        out, rep = fix_dangles(g, 0.5)
        assert rep['trimmed'] == 1
        assert out.geometry.iloc[1].equals(LineString([(5, 0), (5, 8)]))
        assert (5.0, 0.0) in list(out.geometry.iloc[0].coords)

    def test_closed_ring_ignored(self):
        ring = LineString([(0, 0), (1, 0), (1, 1), (0, 0)])
        g = gpd.GeoDataFrame({'id': [1]}, geometry=[ring], crs='EPSG:3857')
        out, rep = fix_dangles(g, 5.0)
        assert rep['dangles_found'] == 0
        assert out.geometry.iloc[0].equals(ring)

    def test_non_line_layer_not_applicable(self):
        out, rep = fix_dangles(jittered_grid(), 1.0)
        assert rep['applicable'] is False
        assert rep['features_changed'] == 0
        assert len(out) == 4

    def test_mixed_layer_keeps_points(self):
        g = line_network()
        g.loc[len(g)] = [99, Point(100, 100)]
        out, _ = fix_dangles(g, 1.0)
        assert out.geometry.iloc[-1].equals(Point(100, 100))
        assert len(out) == 7

    def test_empty(self):
        g = gpd.GeoDataFrame({'id': []}, geometry=[], crs='EPSG:3857')
        out, rep = fix_dangles(g, 1.0)
        assert out.empty and rep['applicable'] is False


# --------------------------------------------------------------------------- #
# clean_coverage
# --------------------------------------------------------------------------- #

class TestCleanCoverage:
    def test_jittered_grid(self):
        g = jittered_grid()
        union_area = shapely.union_all(g.geometry.values).area
        out, rep = clean_coverage(g)
        assert_clean_coverage(out)
        assert len(out) == 4
        assert list(out['name']) == ['sw', 'se', 'nw', 'ne']
        assert rep['overlaps_found'] == 3
        assert rep['gaps_filled'] == 1
        assert rep['features_removed'] == 0
        assert rep['coverage_valid'] is True
        # No area is lost or double counted: the cleaned parts tile the union exactly.
        assert math.isclose(out.geometry.area.sum(), union_area + rep['gap_area_filled'], rel_tol=1e-9)

    def test_overlap_and_gap_exact(self):
        g = overlap_gap_coverage()
        assert check_overlapping_polygons(g)['overlap_pair_count'] == 2
        assert check_coverage_gaps(g)['gap_count'] == 1
        out, rep = clean_coverage(g)
        assert_clean_coverage(out)
        a, b, c, d = out.geometry
        # Overlap strips: equal shared boundary on both sides, so the larger D keeps them.
        assert d.equals(box(0, -1, 2, 0.1))
        # Gap: A and B share the longest edge (0.9 each); A is larger, so A takes it.
        assert a.equals(box(0, 0.1, 1.05, 1))
        assert b.equals(box(1.05, 0.1, 2, 1))
        assert c.equals(box(0, 1, 2, 2))
        assert rep['overlaps_found'] == 2
        assert rep['overlap_faces_resolved'] == 2
        assert math.isclose(rep['overlap_area_resolved'], 0.195)
        assert rep['gaps_found'] == 1 and rep['gaps_filled'] == 1
        assert math.isclose(rep['gap_area_filled'], 0.045)
        assert rep['features_changed'] == 2
        assert list(out['name']) == list('ABCD')

    def test_longest_shared_boundary_beats_area(self):
        a = box(0, 0, 2, 1)
        b = box(1.9, 0.4, 20, 0.6)  # larger than A, pokes 0.1 into it
        g = gpd.GeoDataFrame({'id': [1, 2]}, geometry=[a, b], crs='EPSG:3857')
        out, _ = clean_coverage(g)
        assert out.geometry.iloc[0].equals(a)
        assert out.geometry.iloc[1].equals(box(2, 0.4, 20, 0.6))
        assert_clean_coverage(out)

    def test_duplicate_removed_and_reported(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2, 3]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 0, 1, 1)],
            crs='EPSG:3857', index=['a', 'b', 'c'],
        )
        out, rep = clean_coverage(g)
        assert rep['features_removed'] == 1
        assert rep['removed_indices'] == ['c']
        assert list(out.index) == ['a', 'b']
        assert_clean_coverage(out)

    def test_contained_polygon_removed(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]}, geometry=[box(0.4, 0.4, 0.6, 0.6), box(0, 0, 1, 1)], crs='EPSG:3857'
        )
        out, rep = clean_coverage(g)
        assert rep['removed_indices'] == [0]
        assert len(out) == 1
        assert out.geometry.iloc[0].equals(box(0, 0, 1, 1))

    def test_single_polygon_hole_kept(self):
        donut = box(0, 0, 3, 3).difference(box(1, 1, 2, 2))
        g = gpd.GeoDataFrame({'id': [1, 2]}, geometry=[donut, box(3, 0, 4, 3)], crs='EPSG:3857')
        out, rep = clean_coverage(g)
        assert rep['holes_kept'] == 1
        assert rep['gaps_filled'] == 0
        assert rep['features_changed'] == 0
        assert out.geometry.iloc[0].equals(donut)

    def test_max_gap_area_skips_large_gaps(self):
        g = overlap_gap_coverage()
        out, rep = clean_coverage(g, max_gap_area=0.01)
        assert rep['gaps_skipped_too_large'] == 1
        assert rep['gaps_filled'] == 0
        assert check_overlapping_polygons(out)['overlap_pair_count'] == 0
        assert check_coverage_gaps(out)['gap_count'] == 1
        out, rep = clean_coverage(g, max_gap_area=0.05)
        assert rep['gaps_filled'] == 1
        assert_clean_coverage(out)

    def test_keeps_orientation(self):
        g = overlap_gap_coverage()
        g['geometry'] = g.geometry.apply(lambda p: shapely.geometry.polygon.orient(p, -1.0))
        out, _ = clean_coverage(g)
        for geom in out.geometry:
            assert not geom.exterior.is_ccw

    def test_invalid_input_repaired(self):
        bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
        g = gpd.GeoDataFrame({'id': [1, 2]}, geometry=[bowtie, box(1, 0, 2, 1)], crs='EPSG:3857')
        out, rep = clean_coverage(g)
        assert rep['geometries_repaired'] == 1
        assert out.geometry.is_valid.all()

    def test_mixed_layer_non_polygons_untouched(self):
        g = overlap_gap_coverage()
        g.loc[len(g)] = [9, 'P', Point(50, 50)]
        out, _ = clean_coverage(g)
        assert out.geometry.iloc[-1].equals(Point(50, 50))
        assert check_overlapping_polygons(out)['overlap_pair_count'] == 0

    def test_null_geometry_rows_kept(self):
        g = overlap_gap_coverage()
        g.loc[len(g)] = [9, 'N', None]
        out, rep = clean_coverage(g)
        assert len(out) == 5
        assert out.geometry.iloc[-1] is None
        assert rep['features_removed'] == 0

    def test_clean_input_unchanged(self):
        g = gpd.GeoDataFrame(
            {'id': [1, 2]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs='EPSG:3857'
        )
        out, rep = clean_coverage(g)
        assert rep['features_changed'] == 0
        assert rep['passes'] == 1
        for a, b in zip(out.geometry, g.geometry):
            assert shapely.equals_exact(a, b, 0.0)

    def test_not_applicable(self):
        out, rep = clean_coverage(line_network())
        assert rep['applicable'] is False
        out, rep = clean_coverage(gpd.GeoDataFrame({'id': []}, geometry=[], crs='EPSG:3857'))
        assert rep['applicable'] is False

    def test_bad_max_gap_area(self):
        with pytest.raises(RepairError):
            clean_coverage(overlap_gap_coverage(), max_gap_area=-1)


# --------------------------------------------------------------------------- #
# coverage_simplify
# --------------------------------------------------------------------------- #

class TestCoverageSimplify:
    def test_plain_simplify_breaks_coverage(self):
        # Guard for the fixture: the existing --simplify creates overlaps and a gap.
        out, _ = simplify_geometries(t_layout(), 0.1)
        assert check_overlapping_polygons(out)['overlap_pair_count'] > 0
        assert check_coverage_gaps(out)['gap_count'] > 0

    @pytest.mark.parametrize('tol', [0.05, 0.1, 0.3])
    def test_shared_borders_stay_shared(self, tol):
        g = t_layout()
        out, rep = coverage_simplify(g, tol)
        assert_clean_coverage(out)
        assert shapely.coverage_is_valid(out.geometry.values)
        assert rep['input_coverage_valid'] is True
        assert rep['vertices_reduced'] > 0
        assert rep['features_changed'] >= 2
        assert math.isclose(
            shapely.union_all(out.geometry.values).area, out.geometry.area.sum(), rel_tol=1e-9
        )

    def test_preserve_boundary_keeps_total_area(self):
        g = t_layout()
        out, rep = coverage_simplify(g, 0.3, preserve_boundary=True)
        assert rep['preserve_boundary'] is True
        assert math.isclose(out.geometry.area.sum(), g.geometry.area.sum(), rel_tol=1e-9)
        assert shapely.union_all(out.geometry.values).equals(box(0, 0, 6, 6))

    def test_invalid_coverage_warns(self):
        out, rep = coverage_simplify(overlap_gap_coverage(), 0.01)
        assert rep['input_coverage_valid'] is False
        assert rep['warnings']

    def test_non_polygons_untouched(self):
        g = t_layout()
        g.loc[len(g)] = [9, LineString([(0, 0), (0.5, 0.01), (1, 0)])]
        out, _ = coverage_simplify(g, 0.1)
        assert out.geometry.iloc[-1].equals(g.geometry.iloc[-1])

    def test_old_shapely_errors(self, monkeypatch):
        monkeypatch.setattr(shapely, '__version__', '2.0.6')
        with pytest.raises(RepairError, match='shapely >= 2.1'):
            coverage_simplify(t_layout(), 0.1)

    def test_not_applicable(self):
        out, rep = coverage_simplify(line_network(), 0.1)
        assert rep['applicable'] is False
        assert list(out.geometry.to_wkt()) == list(line_network().geometry.to_wkt())


# --------------------------------------------------------------------------- #
# run_repairs pipeline
# --------------------------------------------------------------------------- #

class TestRunRepairs:
    def test_order(self):
        ref = gpd.GeoDataFrame({'rid': [1]}, geometry=[box(-1, 0, 0, 2)], crs='EPSG:3857')
        out, ops = run_repairs(
            jittered_grid(), snap_to=ref, snap_to_tolerance=0.01, snap=0.01,
            dangles=1.0, clean=True, simplify_coverage=0.001,
        )
        assert [op['operation'] for op in ops] == [
            'snap_to_layer', 'snap_vertices', 'fix_dangles', 'clean_coverage', 'coverage_simplify',
        ]
        assert_clean_coverage(out)

    def test_nothing_requested(self):
        g = jittered_grid()
        out, ops = run_repairs(g)
        assert ops == []
        assert out is g

    def test_snap_to_needs_tolerance(self):
        with pytest.raises(RepairError):
            run_repairs(jittered_grid(), snap_to=jittered_grid())

    def test_snap_then_clean_gives_valid_coverage(self):
        out, ops = run_repairs(jittered_grid(), snap=0.01, clean=True)
        assert ops[1]['overlaps_found'] == 0  # snapping already fixed it
        assert_clean_coverage(out)
        assert repair.shapely.coverage_is_valid(out.geometry.values)

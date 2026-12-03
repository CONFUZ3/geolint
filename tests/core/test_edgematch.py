"""Tests for geolint.core.edgematch (edge-matching across adjacent tiles)."""

import json

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from geolint.core.diff import write_vector_layer
from geolint.core.edgematch import edgematch_tiles, format_edgematch_text

CRS = "EPSG:32633"


def _tile(geoms, crs=CRS, **cols):
    return gpd.GeoDataFrame(cols, geometry=geoms, crs=crs)


def _roads(west_ys, east_ys, west_names=None, east_names=None):
    """West tile x 0..10 and east tile x 10..20 with horizontal roads."""
    west = _tile([LineString([(0, y), (10, y)]) for y in west_ys],
                 name=west_names or [f"r{i}" for i in range(len(west_ys))])
    east = _tile([LineString([(10, y), (20, y)]) for y in east_ys],
                 name=east_names or [f"r{i}" for i in range(len(east_ys))])
    return {"west": west, "east": east}


class TestLines:
    def test_perfect_match(self):
        report, layer = edgematch_tiles(_roads([1, 5, 9], [1, 5, 9]))
        s = report["summary"]
        assert s["adjacent_pair_count"] == 1
        assert s["edge_points_checked"] == 6
        assert s["mismatch_count"] == 0
        pair = report["adjacent_pairs"][0]
        assert (pair["side_a"], pair["side_b"]) == ("east", "west")
        assert pair["edge"] == "LINESTRING (10.0 1.0, 10.0 9.0)"
        assert len(layer) == 0

    def test_offset_beyond_tolerance_flagged_both_sides(self):
        report, layer = edgematch_tiles(_roads([1, 5, 9], [1, 5.5, 9]), tolerance=0.1)
        s = report["summary"]
        assert s["missing_counterparts"] == 2
        locs = sorted((m["tile"], m["x"], m["y"]) for m in report["mismatches"])
        assert locs == [("east", 10.0, 5.5), ("west", 10.0, 5.0)]
        m = next(m for m in report["mismatches"] if m["tile"] == "west")
        assert m["nearest_distance"] == pytest.approx(0.5)
        assert m["point_kind"] == "line_endpoint"
        assert m["feature_index"] == 1
        assert len(layer) == 2
        assert set(layer["mismatch_type"]) == {"missing_counterpart"}

    def test_offset_within_tolerance_passes(self):
        report, _ = edgematch_tiles(_roads([1, 5, 9], [1, 5.05, 9]), tolerance=0.1)
        assert report["summary"]["mismatch_count"] == 0

    def test_missing_line_in_neighbour(self):
        report, _ = edgematch_tiles(_roads([1, 5, 9], [1, 9]))
        assert report["summary"]["missing_counterparts"] == 1
        assert report["mismatches"][0]["y"] == 5.0

    def test_attribute_mismatch(self):
        tiles = _roads([1, 5, 9], [1, 5, 9], ["A", "B", "C"], ["A", "X", "C"])
        report, layer = edgematch_tiles(tiles, key_columns=["name"])
        s = report["summary"]
        assert s["missing_counterparts"] == 0
        assert s["attribute_mismatches"] == 2
        m = next(m for m in report["mismatches"] if m["tile"] == "west")
        assert m["values"] == {"name": "B"}
        assert m["neighbour_values"] == {"name": "X"}
        assert set(layer["mismatch_type"]) == {"attribute_mismatch"}

    def test_missing_key_column_raises(self):
        with pytest.raises(ValueError, match="not found"):
            edgematch_tiles(_roads([1], [1]), key_columns=["nope"])

    def test_multipart_lines(self):
        west = _tile([MultiLineString([[(0, 1), (10, 1)], [(0, 5), (10, 5)]])], name=["m"])
        east = _tile([LineString([(10, 1), (20, 1)]), LineString([(10, 5), (20, 5)])],
                     name=["m", "m"])
        report, _ = edgematch_tiles({"w": west, "e": east}, key_columns=["name"])
        assert report["summary"]["edge_points_checked"] == 4
        assert report["summary"]["mismatch_count"] == 0

    def test_null_and_empty_geometries_ignored(self):
        tiles = _roads([1, 9], [1, 9])
        tiles["west"] = gpd.GeoDataFrame(
            {"name": ["a", "b", "c", "d"]},
            geometry=list(tiles["west"].geometry) + [None, LineString()], crs=CRS)
        report, _ = edgematch_tiles(tiles)
        assert report["summary"]["mismatch_count"] == 0


class TestPolygonsAndAdjacency:
    def _grid(self, shift=0.0):
        """2x2 grid of 10x10 sheets, each with two polygons split at y or x = 5."""
        tiles = {}
        for i in range(2):
            for j in range(2):
                x0, y0 = i * 10, j * 10
                split = y0 + 5 + (shift if (i, j) == (1, 0) else 0)
                tiles[f"t{i}{j}"] = _tile(
                    [box(x0, y0, x0 + 10, split), box(x0, split, x0 + 10, y0 + 10)],
                    # Bands continue across sheet edges: A|B in the south row, B|C north.
                    zone=[chr(65 + j), chr(66 + j)])
        return tiles

    def test_grid_matches(self):
        report, _ = edgematch_tiles(self._grid(), key_columns=["zone"])
        s = report["summary"]
        # Four edge-sharing pairs; diagonal tiles only meet at a corner.
        assert s["adjacent_pair_count"] == 4
        pairs = {(p["tile_a"], p["tile_b"]) for p in report["adjacent_pairs"]}
        assert ("t00", "t11") not in pairs and ("t01", "t10") not in pairs
        assert s["mismatch_count"] == 0

    def test_polygon_vertex_mismatch(self):
        report, layer = edgematch_tiles(self._grid(shift=1.0), tolerance=0.01)
        bad = [p for p in report["adjacent_pairs"] if p["missing_counterparts"]]
        assert [(p["tile_a"], p["tile_b"]) for p in bad] == [("t00", "t10")]
        ys = sorted(m["y"] for m in report["mismatches"])
        assert ys == [5.0, 5.0, 6.0, 6.0]
        assert set(m["point_kind"] for m in report["mismatches"]) == {"polygon_vertex"}

    def test_polygon_with_hole_and_multipolygon(self):
        from shapely.geometry import MultiPolygon
        west = _tile([Polygon([(0, 0), (10, 0), (10, 10), (0, 10)],
                              [[(2, 2), (4, 2), (4, 4), (2, 4)]])])
        east = _tile([MultiPolygon([box(10, 0, 20, 5), box(10, 5, 20, 10)])])
        report, _ = edgematch_tiles({"w": west, "e": east})
        # West has (10,0),(10,10); east has (10,0),(10,5)x2,(10,10).
        assert report["summary"]["missing_counterparts"] == 1
        assert report["mismatches"][0]["tile"] == "e"
        assert report["mismatches"][0]["y"] == 5.0

    def test_points_beyond_neighbour_extent_not_checked(self):
        # East tile is taller; its road at y=15 lies beyond the west tile's extent.
        west = _tile([LineString([(0, 0), (10, 0)]), LineString([(0, 10), (10, 10)])])
        east = _tile([LineString([(10, 0), (20, 0)]), LineString([(10, 10), (20, 10)]),
                      LineString([(10, 15), (20, 20)])])
        report, _ = edgematch_tiles({"w": west, "e": east})
        assert report["summary"]["mismatch_count"] == 0

    def test_vertical_stack(self):
        south = _tile([LineString([(5, 0), (5, 10)]), LineString([(0, 0), (10, 5)])])
        north = _tile([LineString([(5, 10), (5, 20)]), LineString([(0, 20), (10, 15)])])
        report, _ = edgematch_tiles({"s": south, "n": north})
        pair = report["adjacent_pairs"][0]
        assert (pair["side_a"], pair["side_b"]) == ("north", "south")
        assert report["summary"]["mismatch_count"] == 0

    def test_non_adjacent_tiles(self):
        a = _tile([LineString([(0, 0), (10, 10)])])
        b = _tile([LineString([(50, 0), (60, 10)])])
        report, layer = edgematch_tiles({"a": a, "b": b})
        assert report["summary"]["adjacent_pair_count"] == 0
        assert any("No adjacent tiles" in w for w in report["warnings"])
        assert len(layer) == 0

    def test_gap_within_tolerance_counts_as_adjacent(self):
        west = _tile([LineString([(0, 5), (10, 5)]), LineString([(0, 0), (0, 10)])])
        east = _tile([LineString([(10.05, 5), (20, 5)]), LineString([(20, 0), (20, 10)])])
        report, _ = edgematch_tiles({"w": west, "e": east}, tolerance=0.1)
        assert report["summary"]["adjacent_pair_count"] == 1
        assert report["summary"]["mismatch_count"] == 0
        report0, _ = edgematch_tiles({"w": west, "e": east}, tolerance=0.0)
        assert report0["summary"]["adjacent_pair_count"] == 0


class TestInputsAndOutput:
    def test_needs_two_tiles(self):
        with pytest.raises(ValueError, match="two tiles"):
            edgematch_tiles({"a": _tile([Point(0, 0)])})

    def test_negative_tolerance(self):
        with pytest.raises(ValueError):
            edgematch_tiles(_roads([1], [1]), tolerance=-1)

    def test_crs_alignment(self):
        tiles = _roads([1, 5], [1, 5])
        tiles["east"] = tiles["east"].to_crs(3857)
        report, _ = edgematch_tiles(tiles, tolerance=0.001)
        assert report["crs"] == CRS
        assert any("reprojected" in w for w in report["warnings"])
        assert report["summary"]["mismatch_count"] == 0

    def test_empty_tile_skipped(self):
        tiles = _roads([1, 5], [1, 5])
        tiles["empty"] = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=CRS), crs=CRS)
        report, _ = edgematch_tiles(tiles)
        assert any("no geometries" in w for w in report["warnings"])
        assert report["summary"]["adjacent_pair_count"] == 1

    def test_point_only_tiles_have_no_edge_points(self):
        a = _tile([Point(0, 0), Point(10, 10)])
        b = _tile([Point(10, 0), Point(20, 10)])
        report, _ = edgematch_tiles({"a": a, "b": b})
        assert report["summary"]["edge_points_checked"] == 0

    def test_mismatch_cap(self):
        report, layer = edgematch_tiles(_roads(list(range(1, 10)), []) | {
            "east": _tile([LineString([(10, 0.5), (20, 0.5)]), LineString([(10, 9.5), (20, 9.5)])],
                          name=["x", "y"])}, max_mismatches=3)
        assert len(report["mismatches"]) == 3
        assert report["mismatches_truncated"]
        assert len(layer) == report["summary"]["mismatch_count"] > 3

    @pytest.mark.parametrize("suffix", [".gpkg", ".geojson"])
    def test_error_layer_written(self, tmp_path, suffix):
        _, layer = edgematch_tiles(_roads([1, 5, 9], [1, 6, 9]))
        out = write_vector_layer(layer, tmp_path / f"err{suffix}")
        back = gpd.read_file(out)
        assert len(back) == 2
        assert set(back.geom_type) == {"Point"}

    def test_report_json_and_text(self):
        report, _ = edgematch_tiles(_roads([1, 5], [1, 6]))
        json.dumps(report)
        text = format_edgematch_text(report)
        assert "MISMATCH" in text and "missing_counterpart" in text

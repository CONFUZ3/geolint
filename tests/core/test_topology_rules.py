"""Tests for geolint.core.topology_rules (cross-layer and single-layer rules)."""

import json

import geopandas as gpd
import pytest
import shapely
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from geolint.core import topology_rules as tr
from geolint.core.checks import run_multilayer_checks
from geolint.core.config import DEFAULT_SEVERITIES, Config, load_config
from geolint.core.findings import collect_findings
from geolint.core.validation import run_multilayer_validation


def _gdf(geoms, crs="EPSG:3857"):
    return gpd.GeoDataFrame({"id": list(range(len(geoms)))}, geometry=list(geoms), crs=crs)


EMPTY = gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:3857")


# --------------------------------------------------------------------------- #
# must_not_intersect
# --------------------------------------------------------------------------- #

class TestMustNotIntersect:
    def test_cross_layer_violation_and_geometry(self):
        roads = _gdf([LineString([(0, 0), (10, 0)]), LineString([(0, 5), (10, 5)])])
        bld = _gdf([box(1, -1, 2, 1), box(3, 2, 4, 3)])
        res = tr.must_not_intersect(roads, bld, name_a="roads", name_b="bld")
        assert res["applicable"] and not res["skipped"]
        assert res["violation_count"] == 1
        assert res["pair_count"] == 1
        assert res["sample_indices"] == [0]
        v = res["violations"][0]
        assert v["a_index"] == 0 and v["b_index"] == 0
        assert shapely.from_wkt(v["geometry"]).equals(LineString([(1, 0), (2, 0)]))

    def test_clean(self):
        a = _gdf([Point(0, 0)])
        b = _gdf([box(5, 5, 6, 6)])
        res = tr.must_not_intersect(a, b)
        assert res["applicable"] and res["violation_count"] == 0
        assert res["violations"] == []

    def test_touching_counts_at_zero_tolerance(self):
        a = _gdf([box(0, 0, 1, 1)])
        b = _gdf([box(1, 0, 2, 1)])
        assert tr.must_not_intersect(a, b)["violation_count"] == 1

    def test_tolerance_ignores_small_intersections(self):
        a = _gdf([box(0, 0, 1, 1), box(10, 10, 15, 15)])
        b = _gdf([box(0.9, 0.9, 2, 2), box(12, 12, 20, 20)])
        res = tr.must_not_intersect(a, b, tolerance=0.5)
        # first pair overlaps by 0.1 x 0.1 (ignored); second by 3 x 3
        assert res["violation_count"] == 1
        assert res["sample_indices"] == [1]

    def test_same_layer_excludes_self_pairs(self):
        lines = _gdf([
            LineString([(0, 0), (2, 2)]),
            LineString([(0, 2), (2, 0)]),
            LineString([(5, 5), (6, 6)]),
        ])
        res = tr.must_not_intersect(lines, lines, name_a="l", name_b="l")
        assert res["same_layer"] is True
        assert res["pair_count"] == 1
        assert res["violation_count"] == 2
        assert res["sample_indices"] == [0, 1]

    def test_same_layer_detected_by_name(self):
        lines = _gdf([LineString([(0, 0), (1, 0)])])
        copy = lines.copy()
        res = tr.must_not_intersect(lines, copy, name_a="x", name_b="x")
        assert res["violation_count"] == 0

    def test_empty_and_null_geometries(self):
        a = _gdf([None, Point(0, 0), Polygon()])
        b = _gdf([box(-1, -1, 1, 1)])
        res = tr.must_not_intersect(a, b)
        assert res["violation_count"] == 1
        assert res["sample_indices"] == [1]
        assert tr.must_not_intersect(EMPTY, b)["applicable"] is False

    def test_feature_cap(self, monkeypatch):
        monkeypatch.setattr(tr, "_RULE_FEATURE_CAP", 1)
        a = _gdf([Point(0, 0), Point(1, 1)])
        b = _gdf([box(-1, -1, 2, 2)])
        res = tr.must_not_intersect(a, b)
        assert res["skipped"] is True and res["violation_count"] == 0
        assert tr.must_not_intersect(a, b, force=True)["violation_count"] == 2

    def test_result_is_json_serializable(self):
        a = _gdf([box(0, 0, 2, 2)])
        b = _gdf([box(1, 1, 3, 3)])
        json.dumps(tr.must_not_intersect(a, b))


# --------------------------------------------------------------------------- #
# must_be_inside
# --------------------------------------------------------------------------- #

class TestMustBeInside:
    def test_points(self):
        pts = _gdf([Point(1, 1), Point(5, 5), Point(2, 1)])  # last on boundary
        zones = _gdf([box(0, 0, 2, 2)])
        res = tr.must_be_inside(pts, zones)
        assert res["violation_count"] == 2
        assert res["sample_indices"] == [1, 2]

    def test_line_partly_outside_reports_outside_part(self):
        lines = _gdf([LineString([(1, 1), (3, 1)]), LineString([(0.5, 0.5), (1.5, 1.5)])])
        zones = _gdf([box(0, 0, 2, 2)])
        res = tr.must_be_inside(lines, zones)
        assert res["sample_indices"] == [0]
        outside = shapely.from_wkt(res["violations"][0]["geometry"])
        assert outside.equals(LineString([(2, 1), (3, 1)]))

    def test_polygon_straddling_two_polygons_violates(self):
        a = _gdf([box(1, 0.2, 3, 0.8)])
        b = _gdf([box(0, 0, 2, 1), box(2, 0, 4, 1)])
        assert tr.must_be_inside(a, b)["violation_count"] == 1

    def test_tolerance_allows_edge_contact(self):
        pts = _gdf([Point(2, 1)])
        zones = _gdf([box(0, 0, 2, 2)])
        assert tr.must_be_inside(pts, zones, tolerance=0.01)["violation_count"] == 0

    def test_b_without_polygons_not_applicable(self):
        res = tr.must_be_inside(_gdf([Point(0, 0)]), _gdf([Point(0, 0)]))
        assert res["applicable"] is False
        assert "no polygons" in res["reason"]

    def test_multipolygon_container(self):
        pts = _gdf([Point(11, 11)])
        b = _gdf([MultiPolygon([box(0, 0, 1, 1), box(10, 10, 12, 12)])])
        assert tr.must_be_inside(pts, b)["violation_count"] == 0


# --------------------------------------------------------------------------- #
# boundary_must_be_covered_by
# --------------------------------------------------------------------------- #

class TestBoundaryCoveredBy:
    def test_covered_by_lines(self):
        parcels = _gdf([box(0, 0, 1, 1)])
        lines = _gdf([LineString([(0, 0), (1, 0), (1, 1)]), LineString([(1, 1), (0, 1), (0, 0)])])
        res = tr.boundary_must_be_covered_by(parcels, lines)
        assert res["applicable"] and res["violation_count"] == 0

    def test_partial_cover_reports_uncovered_part(self):
        parcels = _gdf([box(0, 0, 1, 1), box(5, 5, 6, 6)])
        lines = _gdf([LineString([(0, 0), (1, 0), (1, 1), (0, 1)])])
        res = tr.boundary_must_be_covered_by(parcels, lines)
        assert res["violation_count"] == 2
        assert res["uncovered_length_total"] == pytest.approx(1.0 + 4.0)
        first = shapely.from_wkt(res["violations"][0]["geometry"])
        assert first.length == pytest.approx(1.0)

    def test_covered_by_polygon_boundaries(self):
        parcels = _gdf([box(0, 0, 1, 1), box(1, 0, 2, 1)])
        blocks = _gdf([box(0, 0, 2, 1), box(0, 0, 1, 1)])
        res = tr.boundary_must_be_covered_by(parcels, blocks)
        # parcel 1's left edge x=1 is the right edge of block 1
        assert res["violation_count"] == 0

    def test_tolerance(self):
        parcels = _gdf([box(0, 0, 1, 1)])
        shifted = _gdf([LineString([(0, 0.01), (1, 0.01), (1, 1.01), (0, 1.01), (0, 0.01)])])
        assert tr.boundary_must_be_covered_by(parcels, shifted)["violation_count"] == 1
        assert tr.boundary_must_be_covered_by(
            parcels, shifted, tolerance=0.05)["violation_count"] == 0

    def test_not_applicable_without_polygons(self):
        res = tr.boundary_must_be_covered_by(_gdf([Point(0, 0)]), _gdf([LineString([(0, 0), (1, 1)])]))
        assert res["applicable"] is False


# --------------------------------------------------------------------------- #
# point_covered_by_line / endpoint_covered_by
# --------------------------------------------------------------------------- #

class TestPointCoveredByLine:
    def test_basic_with_tolerance(self):
        pts = _gdf([Point(5, 0), Point(5, 0.05), Point(5, 3)])
        lines = _gdf([LineString([(0, 0), (10, 0)])])
        assert tr.point_covered_by_line(pts, lines)["violation_count"] == 2
        res = tr.point_covered_by_line(pts, lines, tolerance=0.1)
        assert res["violation_count"] == 1
        assert res["sample_indices"] == [2]

    def test_multipoint_partially_off(self):
        pts = _gdf([MultiPoint([(1, 0), (2, 0)]), MultiPoint([(1, 0), (2, 2), (3, 3)])])
        lines = _gdf([LineString([(0, 0), (10, 0)])])
        res = tr.point_covered_by_line(pts, lines)
        assert res["violation_count"] == 1
        assert res["uncovered_point_count"] == 2
        geom = shapely.from_wkt(res["violations"][0]["geometry"])
        assert geom.geom_type == "MultiPoint" and len(geom.geoms) == 2

    def test_not_applicable_without_lines(self):
        res = tr.point_covered_by_line(_gdf([Point(0, 0)]), _gdf([box(0, 0, 1, 1)]))
        assert res["applicable"] is False


class TestEndpointCoveredBy:
    def test_endpoints(self):
        lines = _gdf([LineString([(0, 0), (10, 0)]), LineString([(0, 5), (10, 5)])])
        nodes = _gdf([Point(0, 0), Point(10, 0), Point(0, 5)])
        res = tr.endpoint_covered_by(lines, nodes)
        assert res["violation_count"] == 1
        assert res["uncovered_endpoint_count"] == 1
        assert shapely.from_wkt(res["violations"][0]["geometry"]).equals(Point(10, 5))

    def test_closed_ring_single_endpoint(self):
        ring = _gdf([LineString([(0, 0), (1, 0), (1, 1), (0, 0)])])
        assert tr.endpoint_covered_by(ring, _gdf([Point(5, 5)]))["uncovered_endpoint_count"] == 1
        assert tr.endpoint_covered_by(ring, _gdf([Point(0, 0)]))["violation_count"] == 0

    def test_multilinestring_and_tolerance(self):
        lines = _gdf([MultiLineString([[(0, 0), (1, 0)], [(2, 0), (3, 0)]])])
        nodes = _gdf([MultiPoint([(0, 0), (1, 0), (2, 0), (3.05, 0)])])
        assert tr.endpoint_covered_by(lines, nodes)["uncovered_endpoint_count"] == 1
        assert tr.endpoint_covered_by(lines, nodes, tolerance=0.1)["violation_count"] == 0


# --------------------------------------------------------------------------- #
# Single-layer rules
# --------------------------------------------------------------------------- #

class TestMustNotSelfOverlap:
    def test_doubling_back(self):
        lines = _gdf([
            LineString([(0, 0), (1, 0), (0.5, 0), (2, 0)]),
            LineString([(0, 0), (1, 1), (1, 0), (0, 1)]),  # self-crossing only
            LineString([(0, 0), (1, 0), (2, 0)]),
        ])
        res = tr.must_not_self_overlap(lines, name="l")
        assert res["layer_b"] is None
        assert res["sample_indices"] == [0]
        assert res["overlap_length_total"] == pytest.approx(0.5)

    def test_multilinestring_duplicate_parts(self):
        lines = _gdf([MultiLineString([[(0, 0), (2, 0)], [(1, 0), (3, 0)]])])
        res = tr.must_not_self_overlap(lines)
        assert res["violation_count"] == 1
        assert res["overlap_length_total"] == pytest.approx(1.0)

    def test_tolerance(self):
        lines = _gdf([LineString([(0, 0), (1, 0), (0.9, 0)])])
        assert tr.must_not_self_overlap(lines)["violation_count"] == 1
        assert tr.must_not_self_overlap(lines, tolerance=0.2)["violation_count"] == 0

    def test_two_features_overlapping_each_other_are_not_self_overlap(self):
        lines = _gdf([LineString([(0, 0), (2, 0)]), LineString([(1, 0), (3, 0)])])
        assert tr.must_not_self_overlap(lines)["violation_count"] == 0

    def test_not_applicable(self):
        assert tr.must_not_self_overlap(_gdf([Point(0, 0)]))["applicable"] is False
        assert tr.must_not_self_overlap(EMPTY)["applicable"] is False


class TestMustBeSinglePart:
    def test_multipart(self):
        g = _gdf([
            Point(0, 0),
            MultiPoint([(0, 0), (1, 1)]),
            MultiPolygon([box(0, 0, 1, 1)]),  # single member passes
            GeometryCollection([Point(0, 0), LineString([(0, 0), (1, 1)])]),
            None,
        ])
        res = tr.must_be_single_part(g)
        assert res["violation_count"] == 2
        assert res["sample_indices"] == [1, 3]
        assert res["max_part_count"] == 2


# --------------------------------------------------------------------------- #
# Specs, runner, findings
# --------------------------------------------------------------------------- #

class TestSpecsAndRunner:
    def test_normalize_errors(self):
        with pytest.raises(ValueError, match="unknown rule 'bogus'"):
            tr.normalize_rule_spec({"rule": "bogus", "a": "x", "b": "y"})
        with pytest.raises(ValueError, match="needs layer 'b'"):
            tr.normalize_rule_spec({"rule": "must_be_inside", "a": "x"})
        with pytest.raises(ValueError, match="needs layer 'a'"):
            tr.normalize_rule_spec({"rule": "must_be_single_part"})
        with pytest.raises(ValueError, match="tolerance"):
            tr.normalize_rule_spec({"rule": "must_be_single_part", "a": "x", "tolerance": -1})
        with pytest.raises(ValueError, match="severity"):
            tr.normalize_rule_spec({"rule": "must_be_single_part", "a": "x", "severity": "fatal"})

    def test_single_layer_rule_drops_b(self):
        spec = tr.normalize_rule_spec({"rule": "must_be_single_part", "a": "x", "b": "y"})
        assert spec["b"] is None

    def test_run_multilayer_checks_keys(self):
        layers = {"roads": _gdf([LineString([(0, 0), (10, 0)])]),
                  "bld": _gdf([box(1, -1, 2, 1)])}
        out = run_multilayer_checks(layers, topology_rules=[
            {"rule": "must_not_intersect", "a": "roads", "b": "bld"},
            {"rule": "must_be_single_part", "a": "roads"},
        ])
        for name in tr.TOPOLOGY_RULE_NAMES:
            assert name in out
        assert out["must_not_intersect"][0]["violation_count"] == 1
        assert out["must_be_single_part"][0]["violation_count"] == 0
        # existing keys untouched
        assert "must_not_overlap" in out and "coverage_gaps" in out

    def test_missing_layer_cli_vs_config(self):
        layers = {"roads": _gdf([LineString([(0, 0), (1, 0)])])}
        cli = tr.specs_from_pairs("must_not_intersect", [("roads", "ghost")])
        cfg = [tr.normalize_rule_spec({"rule": "must_not_intersect", "a": "roads", "b": "ghost"})]
        out = tr.run_topology_rules(layers, cli + cfg)
        cli_res, cfg_res = out["must_not_intersect"]
        assert "ghost" in cli_res["error"]
        assert cfg_res["skipped"] is True and "error" not in cfg_res

    def test_rule_exception_is_isolated(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("kaboom")
        monkeypatch.setitem(tr.RULE_FUNCTIONS, "must_be_inside", boom)
        layers = {"a": _gdf([Point(0, 0)]), "b": _gdf([box(-1, -1, 1, 1)])}
        out = tr.run_topology_rules(layers, [
            {"rule": "must_be_inside", "a": "a", "b": "b"},
            {"rule": "must_not_intersect", "a": "a", "b": "b"},
        ])
        assert out["must_be_inside"][0]["error"] == "kaboom"
        assert out["must_not_intersect"][0]["violation_count"] == 1

    def test_findings_from_multilayer_report(self):
        report = {"inter_layer": {"checks": {
            "must_not_intersect": [{"rule": "must_not_intersect", "layer_a": "r", "layer_b": "b",
                                    "applicable": True, "violation_count": 3,
                                    "sample_indices": [0, 1, 2]}],
            "must_be_inside": [{"rule": "must_be_inside", "layer_a": "p", "layer_b": "z",
                                "applicable": True, "violation_count": 2,
                                "sample_indices": [4], "severity": "info"}],
            "point_covered_by_line": [{"rule": "point_covered_by_line", "layer_a": "p",
                                       "layer_b": "l", "error": "layer not found: l"}],
            "endpoint_covered_by": [{"rule": "endpoint_covered_by", "layer_a": "p",
                                     "layer_b": "l", "applicable": True, "skipped": True,
                                     "violation_count": 0}],
        }}}
        findings = {f["check_id"]: f for f in collect_findings(report)}
        f = findings["rule.must_not_intersect"]
        assert f["severity"] == "error" and f["count"] == 3
        assert f["fingerprint"] == "rule.must_not_intersect.r:b"
        assert f["locations"] == [0, 1, 2]
        assert findings["rule.must_be_inside"]["severity"] == "info"
        assert "could not run" in findings["rule.point_covered_by_line"]["message"]
        assert "rule.endpoint_covered_by" not in findings

    def test_config_severity_override(self):
        cfg = Config(severities={**DEFAULT_SEVERITIES, "rule.must_not_intersect": "off"})
        report = {"inter_layer": {"checks": {"must_not_intersect": [
            {"rule": "must_not_intersect", "layer_a": "a", "layer_b": "b",
             "applicable": True, "violation_count": 1, "sample_indices": [0]}]}}}
        assert collect_findings(report, cfg) == []

    def test_default_severities_registered(self):
        for name in tr.TOPOLOGY_RULE_NAMES:
            assert DEFAULT_SEVERITIES[f"rule.{name}"] == "error"

    def test_error_layer(self, tmp_path):
        checks = {"must_not_intersect": [tr.must_not_intersect(
            _gdf([box(0, 0, 2, 2)]), _gdf([box(1, 1, 3, 3)]), name_a="a", name_b="b")]}
        out = tr.write_rule_error_layer(checks, tmp_path / "err.geojson", crs="EPSG:3857")
        gdf = gpd.read_file(out)
        assert len(gdf) == 1
        assert gdf.iloc[0]["rule"] == "must_not_intersect"
        assert gdf.iloc[0]["severity"] == "error"
        assert gdf.geometry.iloc[0].area == pytest.approx(1.0)

    def test_error_layer_empty(self, tmp_path):
        out = tr.write_rule_error_layer({}, tmp_path / "e.geojson")
        assert json.loads(out.read_text()) == {"type": "FeatureCollection", "features": []}


class TestConfigTopologyRules:
    def test_parse_toml(self, tmp_path):
        cfg = tmp_path / "geolint.toml"
        cfg.write_text(
            '[[topology_rules]]\nrule = "must_not_intersect"\na = "roads"\nb = "buildings"\n'
            'tolerance = 0.5\nseverity = "warning"\n\n'
            '[[topology_rules]]\nrule = "must_be_single_part"\na = "roads"\n'
        )
        config = load_config(cfg)
        assert len(config.topology_rules) == 2
        first = config.topology_rules[0]
        assert first["rule"] == "must_not_intersect" and first["tolerance"] == 0.5
        assert first["severity"] == "warning" and first["source"] == "config"
        assert config.topology_rules[1]["b"] is None

    def test_unknown_rule_raises_clear_error(self, tmp_path):
        cfg = tmp_path / "geolint.toml"
        cfg.write_text('[[topology_rules]]\nrule = "must_be_pretty"\na = "x"\nb = "y"\n')
        with pytest.raises(ValueError, match=r"topology_rules\[0\]: unknown rule 'must_be_pretty'"):
            load_config(cfg)

    def test_default_is_empty(self, tmp_path):
        cfg = tmp_path / "geolint.toml"
        cfg.write_text('[thresholds]\ngap_area_tol = 1.0\n')
        assert load_config(cfg).topology_rules == []

    def test_multilayer_validation_runs_config_rules(self, tmp_path):
        roads = tmp_path / "roads.geojson"
        bld = tmp_path / "buildings.geojson"
        _gdf([LineString([(0, 0), (10, 0)])]).to_file(roads, driver="GeoJSON")
        _gdf([box(1, -1, 2, 1)]).to_file(bld, driver="GeoJSON")
        cfg = tmp_path / "geolint.toml"
        cfg.write_text('[[topology_rules]]\nrule = "must_not_intersect"\n'
                       'a = "roads"\nb = "buildings"\nseverity = "warning"\n')
        report, _ = run_multilayer_validation([roads, bld], config=load_config(cfg))
        res = report["inter_layer"]["checks"]["must_not_intersect"][0]
        assert res["violation_count"] == 1 and res["source"] == "config"
        assert report["findings"][0]["check_id"] == "rule.must_not_intersect"
        assert report["findings"][0]["severity"] == "warning"
        assert report["findings_summary"]["warning"] == 1
        json.dumps(report, default=str)

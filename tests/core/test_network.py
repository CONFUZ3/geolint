"""Tests for geolint.core.network (line network connectivity and direction)."""

import json

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString, Point, box

from geolint.core import network as nw
from geolint.core.checks import run_checks
from geolint.core.config import DEFAULT_SEVERITIES, load_config
from geolint.core.error_layer import flagged_index_map
from geolint.core.findings import collect_findings
from geolint.core.validation import run_validation


def _gdf(geoms, crs="EPSG:3857"):
    return gpd.GeoDataFrame({"id": list(range(len(geoms)))}, geometry=list(geoms), crs=crs)


def _chain_plus_island():
    return _gdf([
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0), (2, 0)]),
        LineString([(2, 0), (3, 0)]),
        LineString([(10, 10), (11, 10)]),
    ])


class TestConnectivity:
    def test_components(self):
        res = nw.analyze_network(_chain_plus_island())
        c = res["connectivity"]
        assert c["applicable"] and not c["skipped"]
        assert c["edge_count"] == 4
        assert c["node_count"] == 6
        assert c["component_count"] == 2
        assert c["largest_component_edges"] == 3
        assert [comp["edges"] for comp in c["components"]] == [3, 1]
        assert c["disconnected_feature_count"] == 1
        assert c["sample_indices"] == [3]
        assert c["degree_histogram"] == {"1": 4, "2": 2}
        assert c["dangle_node_count"] == 4

    def test_single_component(self):
        res = nw.analyze_network(_gdf([LineString([(0, 0), (1, 0)]),
                                       LineString([(1, 0), (1, 1)])]))
        assert res["connectivity"]["component_count"] == 1
        assert res["connectivity"]["disconnected_feature_count"] == 0

    def test_tolerance_snaps_endpoints(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(1.05, 0), (2, 0)])])
        assert nw.analyze_network(gdf)["connectivity"]["component_count"] == 2
        snapped = nw.analyze_network(gdf, tolerance=0.1)["connectivity"]
        assert snapped["component_count"] == 1
        assert snapped["node_count"] == 3

    def test_tolerance_chains_transitively(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]),
                    LineString([(1.08, 0), (2, 0)]),
                    LineString([(1.16, 0.0), (1.16, 5)])])
        assert nw.analyze_network(gdf, tolerance=0.1)["connectivity"]["component_count"] == 1

    def test_intersections_connect_crossing_lines(self):
        gdf = _gdf([LineString([(0, 0), (2, 2)]), LineString([(0, 2), (2, 0)])])
        assert nw.analyze_network(gdf)["connectivity"]["component_count"] == 2
        res = nw.analyze_network(gdf, use_intersections=True)["connectivity"]
        assert res["component_count"] == 1 and res["use_intersections"] is True

    def test_multilinestring_parts_are_edges(self):
        gdf = _gdf([MultiLineString([[(0, 0), (1, 0)], [(5, 5), (6, 5)]]),
                    LineString([(1, 0), (2, 0)])])
        c = nw.analyze_network(gdf)["connectivity"]
        assert c["edge_count"] == 3
        assert c["component_count"] == 2
        # feature 0 has a part in the smaller component
        assert c["sample_indices"] == [0]

    def test_closed_ring(self):
        ring = _gdf([LineString([(0, 0), (1, 0), (1, 1), (0, 0)])])
        res = nw.analyze_network(ring)
        assert res["connectivity"]["node_count"] == 1
        assert res["connectivity"]["degree_histogram"] == {"2": 1}
        assert res["direction"]["flip_count"] == 0

    def test_not_predominantly_lines(self):
        gdf = _gdf([Point(0, 0), Point(1, 1), LineString([(0, 0), (1, 0)])])
        res = nw.analyze_network(gdf)
        assert res["connectivity"]["applicable"] is False
        assert "not predominantly lines" in res["connectivity"]["reason"]

    def test_mixed_majority_lines_ignores_other_types(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)]), Point(9, 9)])
        c = nw.analyze_network(gdf)["connectivity"]
        assert c["applicable"] and c["line_feature_count"] == 2 and c["component_count"] == 1

    def test_empty_and_null(self):
        empty = gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:3857")
        assert nw.analyze_network(empty)["connectivity"]["applicable"] is False
        res = nw.analyze_network(_gdf([None, LineString(), LineString([(0, 0), (1, 0)])]))
        assert res["connectivity"]["edge_count"] == 1

    def test_feature_cap(self, monkeypatch):
        monkeypatch.setattr(nw, "_NETWORK_FEATURE_CAP", 2)
        res = nw.analyze_network(_chain_plus_island())
        assert res["connectivity"]["skipped"] is True
        assert res["direction"]["skipped"] is True
        forced = nw.analyze_network(_chain_plus_island(), force=True)
        assert forced["connectivity"]["component_count"] == 2

    def test_json_serializable(self):
        json.dumps(nw.analyze_network(_chain_plus_island()))
        json.dumps(nw.strip_full_lists(nw.network_report(_chain_plus_island())))


class TestDirection:
    def test_head_to_head_and_tail_to_tail(self):
        gdf = _gdf([
            LineString([(0, 0), (1, 0)]),
            LineString([(2, 0), (1, 0)]),  # head-to-head at (1,0)
            LineString([(2, 0), (3, 0)]),  # tail-to-tail at (2,0)
        ])
        d = nw.analyze_network(gdf)["direction"]
        assert d["applicable"] and d["enabled"]
        assert d["degree2_node_count"] == 2
        assert d["flip_count"] == 2
        assert d["head_to_head"] == 1 and d["tail_to_tail"] == 1
        kinds = {tuple(n["coord"]): n["kind"] for n in d["sample_nodes"]}
        assert kinds[(1.0, 0.0)] == "head_to_head"
        assert kinds[(2.0, 0.0)] == "tail_to_tail"
        assert d["sample_indices"] == [0, 1, 2]

    def test_consistent_chain_has_no_flips(self):
        d = nw.analyze_network(_chain_plus_island())["direction"]
        assert d["flip_count"] == 0 and d["degree2_node_count"] == 2

    def test_degree_three_nodes_ignored(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(2, 0), (1, 0)]),
                    LineString([(1, 1), (1, 0)])])
        assert nw.analyze_network(gdf)["direction"]["flip_count"] == 0

    def test_disabled(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(2, 0), (1, 0)])])
        d = nw.analyze_network(gdf, check_direction=False)["direction"]
        assert d["enabled"] is False and d["applicable"] is False and d["flip_count"] == 0


class TestIntegration:
    def test_run_checks_group(self):
        checks = run_checks(_chain_plus_island())
        net = checks["topology"]["network"]
        assert net["connectivity"]["disconnected_feature_count"] == 1
        assert net["direction"]["flip_count"] == 0

    def test_run_checks_polygons_not_applicable(self):
        net = run_checks(_gdf([box(0, 0, 1, 1)]))["topology"]["network"]
        assert net["connectivity"]["applicable"] is False

    def test_run_checks_kwargs(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(1.05, 0), (2, 0)])])
        net = run_checks(gdf, network_tolerance=0.1, network_direction=False)["topology"]["network"]
        assert net["connectivity"]["component_count"] == 1
        assert net["direction"]["enabled"] is False

    def test_findings(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(2, 0), (1, 0)]),
                    LineString([(10, 10), (11, 10)])])
        report = {"checks": run_checks(gdf)}
        findings = {f["check_id"]: f for f in collect_findings(report)}
        assert findings["network_disconnected"]["severity"] == "warning"
        assert findings["network_disconnected"]["count"] == 1
        assert findings["network_disconnected"]["locations"] == [2]
        assert findings["network_direction"]["severity"] == "info"
        assert findings["network_direction"]["count"] == 1
        assert DEFAULT_SEVERITIES["network_disconnected"] == "warning"
        assert DEFAULT_SEVERITIES["network_direction"] == "info"

    def test_error_layer_marks(self):
        gdf = _chain_plus_island()
        report = {"checks": run_checks(gdf)}
        assert "network_disconnected" in flagged_index_map(gdf, report)[3]

    def test_config_thresholds(self, tmp_path):
        path = tmp_path / "lines.geojson"
        _gdf([LineString([(0, 0), (1, 0)]), LineString([(1.05, 0), (2, 0)])]).to_file(
            path, driver="GeoJSON")
        cfg = tmp_path / "geolint.toml"
        cfg.write_text("[thresholds]\nnetwork_tolerance = 0.1\nnetwork_direction = false\n")
        report, _ = run_validation(path, config=load_config(cfg))
        net = report["checks"]["topology"]["network"]
        assert net["connectivity"]["component_count"] == 1
        assert net["direction"]["enabled"] is False
        assert not any(f["check_id"].startswith("network") for f in report["findings"])


class TestNetworkReport:
    def test_full_lists_and_dangles(self):
        gdf = _gdf([LineString([(0, 0), (1, 0)]), LineString([(2, 0), (1, 0)]),
                    LineString([(10, 10), (11, 10)])])
        res = nw.network_report(gdf)
        assert res["disconnected_indices"] == [2]
        assert res["direction_flip_indices"] == [0, 1]
        assert res["dangle_indices"] == [0, 1, 2]
        assert res["feature_component"] == [0, 0, 1]
        assert res["dangles"]["dangle_count"] == 4
        stripped = nw.strip_full_lists(res, max_items=1)
        assert stripped["dangle_indices"] == [0]
        assert "feature_component" not in stripped

    def test_write_error_layer(self, tmp_path):
        gdf = _chain_plus_island()
        res = nw.network_report(gdf)
        out = nw.write_network_error_layer(gdf, res, tmp_path / "net.geojson")
        layer = gpd.read_file(out)
        row = layer[layer["geolint_index"] == 3].iloc[0]
        assert "disconnected" in row["geolint_issues"]
        assert row["geolint_component"] == 1

    def test_write_error_layer_empty(self, tmp_path):
        ring = _gdf([LineString([(0, 0), (1, 0), (1, 1), (0, 0)])])
        out = nw.write_network_error_layer(ring, nw.network_report(ring), tmp_path / "e.geojson")
        assert json.loads(out.read_text())["features"] == []


@pytest.mark.parametrize("n", [200])
def test_grid_network_scales(n):
    lines = []
    for i in range(n):
        lines.append(LineString([(i, 0), (i + 1, 0)]))
        lines.append(LineString([(i, 0), (i, 1)]))
    res = nw.analyze_network(_gdf(lines))
    assert res["connectivity"]["component_count"] == 1

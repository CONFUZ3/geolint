"""CLI tests for topology rule flags, [[topology_rules]] config and `geolint network`."""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_cli(*args, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "geolint.cli.main", *args],
        capture_output=True, text=True, cwd=str(cwd), env=env,
    )


def _write(path, geoms, crs="EPSG:3857"):
    gpd.GeoDataFrame({"id": list(range(len(geoms)))}, geometry=list(geoms),
                     crs=crs).to_file(path, driver="GeoJSON")
    return path


@pytest.fixture
def layers(tmp_path):
    roads = _write(tmp_path / "roads.geojson",
                   [LineString([(0, 0), (10, 0)]), LineString([(0, 5), (10, 5)])])
    bld = _write(tmp_path / "buildings.geojson", [box(1, -1, 2, 1), box(3, 2, 4, 3)])
    nodes = _write(tmp_path / "nodes.geojson", [Point(0, 0), Point(10, 0), Point(0, 5)])
    return tmp_path, roads, bld, nodes


class TestRuleFlags:
    def test_must_not_intersect_json(self, layers):
        tmp, roads, bld, _ = layers
        r = run_cli("validate", str(roads), "--against", str(bld),
                    "--must-not-intersect", "roads:buildings", "--json", cwd=tmp)
        assert r.returncode == 0, r.stdout + r.stderr
        data = json.loads(r.stdout)
        res = data["inter_layer"]["checks"]["must_not_intersect"][0]
        assert res["violation_count"] == 1 and res["source"] == "cli"
        f = data["findings"][0]
        assert f["check_id"] == "rule.must_not_intersect" and f["severity"] == "error"

    def test_flag_alone_switches_to_multilayer(self, layers):
        tmp, roads, _, _ = layers
        r = run_cli("validate", str(roads), "--must-not-intersect", "roads:roads", "--json", cwd=tmp)
        assert r.returncode == 0, r.stdout + r.stderr
        data = json.loads(r.stdout)
        assert data["inter_layer"]["checks"]["must_not_intersect"][0]["same_layer"] is True
        assert data["inter_layer"]["checks"]["must_not_intersect"][0]["violation_count"] == 0

    def test_all_flags_text_output(self, layers):
        tmp, roads, bld, nodes = layers
        pts = _write(tmp / "stops.geojson", [Point(5, 0), Point(5, 3)])
        r = run_cli(
            "validate", str(roads), "--against", str(bld), "--against", str(nodes),
            "--against", str(pts),
            "--must-not-intersect", "roads:buildings",
            "--must-be-inside", "stops:buildings",
            "--boundary-must-be-covered-by", "buildings:roads",
            "--point-covered-by-line", "stops:roads",
            "--endpoint-covered-by", "roads:nodes",
            cwd=tmp,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        out = r.stdout
        assert "rule must_not_intersect [roads:buildings]: 1 violation" in out
        assert "rule must_be_inside [stops:buildings]: 2 violations" in out
        assert "rule boundary_must_be_covered_by [buildings:roads]: 2 violations" in out
        assert "rule point_covered_by_line [stops:roads]: 1 violation" in out
        assert "rule endpoint_covered_by [roads:nodes]: 1 violation" in out
        assert "Findings: 5 error" in out

    def test_strict_exit_code(self, layers):
        tmp, roads, bld, _ = layers
        r = run_cli("validate", str(roads), "--against", str(bld),
                    "--must-not-intersect", "roads:buildings", "--strict", cwd=tmp)
        assert r.returncode == 1

    def test_strict_exit_codes_with_tolerance(self, layers):
        tmp, roads, _, nodes = layers
        r = run_cli("validate", str(roads), "--against", str(nodes),
                    "--must-not-intersect", "roads:nodes", "--strict", cwd=tmp)
        # nodes (0,0) and (10,0) and (0,5) lie on the roads
        assert r.returncode == 1
        r2 = run_cli("validate", str(roads), "--against", str(nodes),
                     "--endpoint-covered-by", "roads:nodes", "--rule-tolerance", "100",
                     "--strict", cwd=tmp)
        assert r2.returncode == 0, r2.stdout

    def test_rule_tolerance(self, layers):
        tmp, roads, _, _ = layers
        pts = _write(tmp / "stops.geojson", [Point(5, 0.05)])
        base = ["validate", str(roads), "--against", str(pts),
                "--point-covered-by-line", "stops:roads", "--json"]
        r0 = json.loads(run_cli(*base, cwd=tmp).stdout)
        r1 = json.loads(run_cli(*base, "--rule-tolerance", "0.1", cwd=tmp).stdout)
        assert r0["inter_layer"]["checks"]["point_covered_by_line"][0]["violation_count"] == 1
        res = r1["inter_layer"]["checks"]["point_covered_by_line"][0]
        assert res["violation_count"] == 0 and res["tolerance"] == 0.1

    def test_unknown_layer_is_error_finding(self, layers):
        tmp, roads, bld, _ = layers
        r = run_cli("validate", str(roads), "--against", str(bld),
                    "--must-be-inside", "roads:ghost", "--strict", cwd=tmp)
        assert r.returncode == 1
        assert "layer not found: ghost" in r.stdout

    def test_bad_pair_syntax(self, layers):
        tmp, roads, _, _ = layers
        r = run_cli("validate", str(roads), "--must-not-intersect", "roads", cwd=tmp)
        assert r.returncode == 1
        assert "LAYER_A:LAYER_B" in r.stdout

    def test_error_layer(self, layers):
        tmp, roads, bld, _ = layers
        out = tmp / "errors.geojson"
        r = run_cli("validate", str(roads), "--against", str(bld),
                    "--must-not-intersect", "roads:buildings", "--error-layer", str(out), cwd=tmp)
        assert r.returncode == 0, r.stdout + r.stderr
        gdf = gpd.read_file(out)
        assert len(gdf) == 1
        assert gdf.iloc[0]["rule"] == "must_not_intersect"
        assert gdf.crs.to_epsg() == 3857

    def test_gpkg_layers(self, tmp_path):
        path = tmp_path / "city.gpkg"
        gpd.GeoDataFrame(geometry=[LineString([(0, 0), (10, 0)])], crs="EPSG:3857").to_file(
            path, layer="roads", driver="GPKG")
        gpd.GeoDataFrame(geometry=[box(1, -1, 2, 1)], crs="EPSG:3857").to_file(
            path, layer="buildings", driver="GPKG")
        r = run_cli("validate", str(path), "--must-not-intersect", "roads:buildings",
                    "--json", cwd=tmp_path)
        data = json.loads(r.stdout)
        assert data["inter_layer"]["checks"]["must_not_intersect"][0]["violation_count"] == 1


class TestConfigRules:
    TOML = (
        '[[topology_rules]]\n'
        'rule = "must_not_intersect"\n'
        'a = "roads"\n'
        'b = "buildings"\n'
        'tolerance = 0.5\n'
        'severity = "warning"\n'
        '\n'
        '[[topology_rules]]\n'
        'rule = "endpoint_covered_by"\n'
        'a = "roads"\n'
        'b = "nodes"\n'
        '\n'
        '[[topology_rules]]\n'
        'rule = "must_be_single_part"\n'
        'a = "roads"\n'
    )

    def test_config_rules_run_and_gate(self, layers):
        tmp, roads, bld, nodes = layers
        (tmp / "geolint.toml").write_text(self.TOML)
        r = run_cli("validate", str(roads), "--against", str(bld), "--against", str(nodes),
                    "--json", cwd=tmp)
        data = json.loads(r.stdout)
        checks = data["inter_layer"]["checks"]
        assert checks["must_not_intersect"][0]["violation_count"] == 1
        assert checks["must_not_intersect"][0]["tolerance"] == 0.5
        assert checks["endpoint_covered_by"][0]["violation_count"] == 1
        assert checks["must_be_single_part"][0]["violation_count"] == 0
        sev = {f["check_id"]: f["severity"] for f in data["findings"]}
        assert sev == {"rule.must_not_intersect": "warning", "rule.endpoint_covered_by": "error"}
        # config present => error-severity findings gate the exit code
        assert r.returncode == 1

    def test_warning_only_passes_without_strict(self, layers):
        tmp, roads, bld, _ = layers
        (tmp / "geolint.toml").write_text(
            '[[topology_rules]]\nrule = "must_not_intersect"\na = "roads"\nb = "buildings"\n'
            'severity = "warning"\n')
        args = ["validate", str(roads), "--against", str(bld)]
        assert run_cli(*args, cwd=tmp).returncode == 0
        assert run_cli(*args, "--strict", cwd=tmp).returncode == 1

    def test_config_rule_switches_single_file_to_multilayer(self, layers):
        tmp, roads, _, _ = layers
        (tmp / "geolint.toml").write_text(
            '[[topology_rules]]\nrule = "must_be_single_part"\na = "roads"\n')
        r = run_cli("validate", str(roads), "--json", cwd=tmp)
        data = json.loads(r.stdout)
        assert data["inter_layer"]["checks"]["must_be_single_part"][0]["violation_count"] == 0
        assert r.returncode == 0

    def test_config_rule_for_other_layers_keeps_single_mode(self, layers):
        tmp, roads, _, _ = layers
        (tmp / "geolint.toml").write_text(
            '[[topology_rules]]\nrule = "must_be_single_part"\na = "parcels"\n')
        r = run_cli("validate", str(roads), "--json", cwd=tmp)
        data = json.loads(r.stdout)
        assert "inter_layer" not in data
        assert "checks" in data

    def test_unknown_rule_name_fails_clearly(self, layers):
        tmp, roads, bld, _ = layers
        cfg = tmp / "custom.toml"
        cfg.write_text('[[topology_rules]]\nrule = "must_sparkle"\na = "roads"\nb = "buildings"\n')
        r = run_cli("validate", str(roads), "--against", str(bld), "--config", str(cfg), cwd=tmp)
        assert r.returncode == 1
        assert "unknown rule 'must_sparkle'" in r.stdout

    def test_config_rule_missing_layer_is_skipped(self, layers):
        tmp, roads, bld, _ = layers
        (tmp / "geolint.toml").write_text(
            '[[topology_rules]]\nrule = "must_not_intersect"\na = "roads"\nb = "rails"\n')
        r = run_cli("validate", str(roads), "--against", str(bld), cwd=tmp)
        assert r.returncode == 0, r.stdout
        assert "skipped - layer not found: rails" in r.stdout


class TestNetworkCommand:
    def _lines(self, tmp):
        return _write(tmp / "net.geojson", [
            LineString([(0, 0), (1, 0)]),
            LineString([(2, 0), (1, 0)]),
            LineString([(10, 10), (11, 10)]),
        ])

    def test_text(self, tmp_path):
        r = run_cli("network", str(self._lines(tmp_path)), cwd=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "Connected components: 2" in r.stdout
        assert "Features outside the largest component: 1" in r.stdout
        assert "Dangling endpoints: 4" in r.stdout
        assert "Node degree histogram: 1: 4, 2: 1" in r.stdout
        assert "Direction flips: 1 (head-to-head 1" in r.stdout

    def test_json(self, tmp_path):
        r = run_cli("network", str(self._lines(tmp_path)), "--json", cwd=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        data = json.loads(r.stdout)
        assert data["connectivity"]["component_count"] == 2
        assert data["direction"]["flip_count"] == 1
        assert data["dangles"]["dangle_count"] == 4
        assert data["disconnected_indices"] == [2]

    def test_tolerance_and_error_layer(self, tmp_path):
        path = _write(tmp_path / "gap.geojson",
                      [LineString([(0, 0), (1, 0)]), LineString([(1.05, 0), (2, 0)])])
        out = tmp_path / "net_err.geojson"
        r = run_cli("network", str(path), "--tolerance", "0.1", "--json",
                    "--error-layer", str(out), cwd=tmp_path)
        data = json.loads(r.stdout)
        assert data["connectivity"]["component_count"] == 1
        layer = gpd.read_file(out)
        assert set(layer["geolint_issues"]) == {"dangle"}

        r2 = run_cli("network", str(path), "--error-layer", str(out), cwd=tmp_path)
        assert r2.returncode == 0
        layer = gpd.read_file(out)
        assert "disconnected" in " ".join(layer["geolint_issues"])

    def test_intersections_flag(self, tmp_path):
        path = _write(tmp_path / "x.geojson",
                      [LineString([(0, 0), (2, 2)]), LineString([(0, 2), (2, 0)])])
        r = run_cli("network", str(path), "--intersections", "--json", cwd=tmp_path)
        assert json.loads(r.stdout)["connectivity"]["component_count"] == 1

    def test_polygons_not_applicable(self, tmp_path):
        path = _write(tmp_path / "polys.geojson", [box(0, 0, 1, 1)])
        r = run_cli("network", str(path), cwd=tmp_path)
        assert r.returncode == 1
        assert "not predominantly lines" in r.stdout

    def test_missing_input(self, tmp_path):
        r = run_cli("network", str(tmp_path / "nope.geojson"), cwd=tmp_path)
        assert r.returncode == 1
        assert "input not found" in r.stdout

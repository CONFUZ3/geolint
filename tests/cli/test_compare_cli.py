"""CLI tests for `geolint diff`, `geolint quality` and `geolint edgematch`."""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

REPO_ROOT = Path(__file__).resolve().parents[2]
UTM = "EPSG:32633"
X0, Y0 = 500000.0, 5000000.0


def run_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "geolint.cli.main", *map(str, args)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )


@pytest.fixture
def versions(tmp_path):
    old = gpd.GeoDataFrame(
        {"id": [1, 2, 3], "name": ["a", "b", "c"]},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)], crs="EPSG:4326")
    new = gpd.GeoDataFrame(
        {"id": [1, 2, 4], "name": ["a", "B", "d"]},
        geometry=[Point(0, 0), Point(1, 1), Point(3, 3)], crs="EPSG:4326")
    old_p, new_p = tmp_path / "old.geojson", tmp_path / "new.geojson"
    old.to_file(old_p, driver="GeoJSON")
    new.to_file(new_p, driver="GeoJSON")
    return old_p, new_p


class TestDiffCli:
    def test_json_output_and_default_exit_zero(self, versions):
        old, new = versions
        res = run_cli("diff", old, new, "--key", "id", "--json")
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        assert payload["summary"]["added"] == 1
        assert payload["summary"]["removed"] == 1
        assert payload["summary"]["attributes_changed"] == 1
        assert payload["samples"]["modified"][0]["changed_columns"] == {
            "name": {"old": "b", "new": "B"}}
        assert payload["old"]["path"].endswith("old.geojson")

    def test_fail_on_change(self, versions):
        old, new = versions
        assert run_cli("diff", old, new, "--fail-on-change").returncode == 1
        same = run_cli("diff", old, old, "--fail-on-change")
        assert same.returncode == 0
        assert "IDENTICAL" in same.stdout

    def test_ignore_columns_and_text(self, versions):
        old, new = versions
        res = run_cli("diff", old, new, "--key", "id", "--ignore-columns", "name")
        assert res.returncode == 0
        assert "Added: 1" in res.stdout and "Modified: 0" in res.stdout

    def test_geometry_matching_with_tolerance(self, tmp_path):
        a = gpd.GeoDataFrame({"v": [1]}, geometry=[Point(0, 0)], crs=UTM)
        b = gpd.GeoDataFrame({"v": [1]}, geometry=[Point(0.4, 0)], crs=UTM)
        a.to_file(tmp_path / "a.gpkg")
        b.to_file(tmp_path / "b.gpkg")
        res = run_cli("diff", tmp_path / "a.gpkg", tmp_path / "b.gpkg",
                      "--geom-tolerance", "0.5", "--json", "--fail-on-change")
        assert res.returncode == 0, res.stdout
        assert json.loads(res.stdout)["summary"]["unchanged"] == 1

    @pytest.mark.parametrize("suffix", [".gpkg", ".geojson"])
    def test_changes_layer_and_report(self, versions, tmp_path, suffix):
        old, new = versions
        layer = tmp_path / f"changes{suffix}"
        report = tmp_path / "diff.json"
        res = run_cli("diff", old, new, "--key", "id", "--changes-layer", layer,
                      "--report", report, "--json")
        assert res.returncode == 0, res.stderr
        json.loads(res.stdout)  # status lines must not pollute JSON stdout
        back = gpd.read_file(layer)
        assert sorted(back["change_type"]) == ["added", "modified", "removed"]
        removed = back[back["change_type"] == "removed"].iloc[0]
        assert removed.geometry.equals(Point(2, 2))
        assert json.loads(report.read_text())["has_changes"] is True

    def test_crs_change_reported(self, versions, tmp_path):
        old, _ = versions
        reproj = tmp_path / "old_3857.gpkg"
        gpd.read_file(old).to_crs(3857).to_file(reproj)
        res = run_cli("diff", old, reproj, "--key", "id", "--geom-tolerance", "1e-6")
        assert res.returncode == 0
        assert "reprojected" in res.stdout

    def test_read_errors_exit_two(self, versions, tmp_path):
        old, _ = versions
        res = run_cli("diff", old, tmp_path / "missing.gpkg")
        assert res.returncode == 2
        assert "not found" in res.stderr
        bad = tmp_path / "bad.geojson"
        bad.write_text("not json")
        assert run_cli("diff", old, bad).returncode == 2

    def test_bad_key_exit_two(self, versions):
        old, new = versions
        res = run_cli("diff", old, new, "--key", "nope")
        assert res.returncode == 2
        assert "nope" in res.stderr


class TestQualityCli:
    @pytest.fixture
    def files(self, tmp_path):
        ctrl = gpd.GeoDataFrame(
            {"cid": [1, 2, 3, 4]},
            geometry=[Point(X0, Y0), Point(X0 + 100, Y0), Point(X0, Y0 + 100),
                      Point(X0 + 100, Y0 + 100)], crs=UTM)
        offsets = [(3, 4), (-3, -4), (3, -4), (-3, 4)]
        ds = gpd.GeoDataFrame(
            {"cid": [1, 2, 3, 4]},
            geometry=[Point(p.x + dx, p.y + dy) for p, (dx, dy) in zip(ctrl.geometry, offsets)],
            crs=UTM)
        ref = gpd.GeoDataFrame({"cid": [1, 2, 3, 4, 5]},
                               geometry=list(ctrl.geometry) + [Point(X0 + 500, Y0)], crs=UTM)
        paths = {}
        for name, g in (("ctrl", ctrl), ("ds", ds), ("ref", ref)):
            paths[name] = tmp_path / f"{name}.gpkg"
            g.to_file(paths[name])
        return paths

    def test_json_known_answers(self, files, tmp_path):
        report = tmp_path / "q.json"
        res = run_cli("quality", files["ds"], "--reference", files["ref"],
                      "--control-points", files["ctrl"], "--match-tolerance", "10",
                      "--json", "--report", report)
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        comp = payload["completeness"]
        assert comp["omission"]["count"] == 1
        assert comp["omission"]["rate"] == pytest.approx(0.2)
        assert comp["commission"]["count"] == 0
        pa = payload["positional_accuracy"]
        assert pa["rmse_x"] == pytest.approx(3.0)
        assert pa["rmse_y"] == pytest.approx(4.0)
        assert pa["rmse_r"] == pytest.approx(5.0)
        assert pa["nssda"]["accuracy_95"] == pytest.approx(8.56695, abs=1e-5)
        assert json.loads(report.read_text())["completeness"]["matched"] == 4

    def test_text_table_with_keys(self, files):
        res = run_cli("quality", files["ds"], "--reference", files["ref"], "--key", "cid",
                      "--control-points", files["ctrl"], "--control-key", "cid")
        assert res.returncode == 0, res.stderr
        assert "Omission (missing)" in res.stdout
        assert "RMSE_r" in res.stdout and "5.000" in res.stdout

    def test_needs_reference_or_control(self, files):
        res = run_cli("quality", files["ds"])
        assert res.returncode == 2
        assert "--reference" in res.stderr

    def test_missing_file_exit_two(self, files, tmp_path):
        res = run_cli("quality", files["ds"], "--reference", tmp_path / "nope.gpkg")
        assert res.returncode == 2


class TestEdgematchCli:
    @pytest.fixture
    def tiles(self, tmp_path):
        west = gpd.GeoDataFrame(
            {"name": ["a", "b", "c"]},
            geometry=[LineString([(0, y), (10, y)]) for y in (1, 5, 9)], crs=UTM)
        east = gpd.GeoDataFrame(
            {"name": ["a", "x", "c"]},
            geometry=[LineString([(10, y), (20, y)]) for y in (1, 5.5, 9)], crs=UTM)
        w, e = tmp_path / "west.geojson", tmp_path / "east.geojson"
        west.to_file(w, driver="GeoJSON")
        east.to_file(e, driver="GeoJSON")
        return w, e

    def test_json_and_error_layer(self, tiles, tmp_path):
        w, e = tiles
        err = tmp_path / "err.gpkg"
        res = run_cli("edgematch", w, e, "--tolerance", "0.1", "--json", "--error-layer", err)
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        assert payload["summary"]["adjacent_pair_count"] == 1
        assert payload["summary"]["missing_counterparts"] == 2
        assert len(gpd.read_file(err)) == 2

    def test_fail_on_mismatch_and_key_columns(self, tiles):
        w, e = tiles
        res = run_cli("edgematch", w, e, "--tolerance", "1", "--key-columns", "name",
                      "--fail-on-mismatch")
        assert res.returncode == 1
        assert "attribute_mismatch" in res.stdout
        ok = run_cli("edgematch", w, e, "--tolerance", "1", "--fail-on-mismatch")
        assert ok.returncode == 0
        assert "ALL EDGES MATCH" in ok.stdout

    def test_geopackage_layers_as_tiles(self, tiles, tmp_path):
        w, e = tiles
        gpkg = tmp_path / "sheets.gpkg"
        gpd.read_file(w).to_file(gpkg, layer="west")
        gpd.read_file(e).to_file(gpkg, layer="east")
        res = run_cli("edgematch", gpkg, "--tolerance", "1", "--json")
        assert res.returncode == 0, res.stderr
        names = {t["name"] for t in json.loads(res.stdout)["tiles"]}
        assert names == {"west", "east"}

    def test_errors_exit_two(self, tiles, tmp_path):
        w, _ = tiles
        assert run_cli("edgematch", w, tmp_path / "missing.geojson").returncode == 2
        single = run_cli("edgematch", w)
        assert single.returncode == 2
        assert "two tiles" in single.stderr

    def test_help_lists_commands(self):
        res = run_cli("--help")
        for cmd in ("diff", "quality", "edgematch"):
            assert cmd in res.stdout

"""
CLI tests for the CRS diagnostics and datum transformation flags:
``geolint validate`` findings, ``geolint info --transformations`` and
``geolint fix --swap-axes / --transformation / --no-ballpark``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parents[2]

US = [(-74.0, 40.7), (-118.2, 34.05), (-87.6, 41.9), (-95.4, 29.8), (-122.4, 37.8)]
EUROPE = [(2.35, 48.85), (13.4, 52.5), (-3.7, 40.4), (12.5, 41.9), (4.9, 52.37)]


def _run(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "geolint.cli.main", *map(str, args)],
        capture_output=True, text=True, env=env, cwd=str(REPO_ROOT),
    )


def _json(proc):
    out = proc.stdout
    return json.loads(out[out.index("{"):])


@pytest.fixture
def swapped_gpkg(tmp_path):
    path = tmp_path / "swapped.gpkg"
    gpd.GeoDataFrame({"id": range(5)}, geometry=[Point(y, x, 10.0) for x, y in US],
                     crs=4326).to_file(path)
    return path


@pytest.fixture
def europe_gpkg(tmp_path):
    path = tmp_path / "europe.gpkg"
    gpd.GeoDataFrame({"id": range(5)}, geometry=[Point(p) for p in EUROPE],
                     crs=4326).to_file(path)
    return path


@pytest.fixture
def nad27_gpkg(tmp_path):
    path = tmp_path / "nad27.gpkg"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=[Point(-100, 35), Point(-99.5, 35.5)],
                     crs=4267).to_file(path)
    return path


@pytest.fixture
def ballpark_gpkg(tmp_path):
    path = tmp_path / "ballpark.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(10, 50)],
                     crs="+proj=longlat +ellps=intl +no_defs").to_file(path)
    return path


class TestValidate:

    def test_swapped_axes_finding(self, swapped_gpkg):
        proc = _run("validate", swapped_gpkg, "--json")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        report = _json(proc)
        ids = {f["check_id"]: f for f in report["findings"]}
        assert ids["axis_order_swapped"]["severity"] == "error"
        assert report["checks"]["crs"]["axis_order_swapped"]["swapped"] is True

    def test_swapped_axes_fails_strict(self, swapped_gpkg):
        proc = _run("validate", swapped_gpkg, "--strict")
        assert proc.returncode == 1
        assert "axis_order_swapped" in proc.stdout

    def test_clean_europe_passes_strict(self, europe_gpkg):
        proc = _run("validate", europe_gpkg, "--strict", "--json")
        assert proc.returncode == 0, proc.stdout
        report = _json(proc)
        crs_ids = {"axis_order_swapped", "crs_unit_mismatch", "crs_extent_mismatch"}
        assert not [f for f in report["findings"] if f["check_id"] in crs_ids]

    def test_config_gates_and_severity_off(self, swapped_gpkg, tmp_path):
        cfg = tmp_path / "geolint.toml"
        cfg.write_text('[severity]\ncoordinate_range = "off"\n')
        proc = _run("validate", swapped_gpkg, "--config", cfg)
        assert proc.returncode == 1, proc.stdout
        cfg.write_text('[severity]\naxis_order_swapped = "off"\n'
                       'crs_extent_mismatch = "off"\ncoordinate_range = "off"\n')
        proc = _run("validate", swapped_gpkg, "--config", cfg)
        assert proc.returncode == 0, proc.stdout

    def test_config_threshold(self, tmp_path):
        path = tmp_path / "east.gpkg"
        gpd.GeoDataFrame({"id": [1]}, geometry=[Point(14.9, 51.0)], crs=4326).to_crs(
            25832).to_file(path)
        cfg = tmp_path / "geolint.toml"
        cfg.write_text("[thresholds]\ncrs_extent_margin_deg = 5.0\n")
        assert _run("validate", path, "--config", cfg, "--strict").returncode == 0
        cfg.write_text("[thresholds]\ncrs_extent_margin_deg = 0.5\n")
        proc = _run("validate", path, "--config", cfg, "--strict")
        assert proc.returncode == 1
        assert "crs_extent_mismatch" in proc.stdout


class TestInfo:

    def test_transformations_table(self, nad27_gpkg):
        proc = _run("info", nad27_gpkg, "--transformations", "EPSG:4326")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "Transformations EPSG:4267 -> EPSG:4326" in proc.stdout
        assert "NAD27 to WGS 84" in proc.stdout
        assert "--transformation N" in proc.stdout

    def test_transformations_json(self, nad27_gpkg):
        proc = _run("info", nad27_gpkg, "--transformations", "EPSG:4326", "--json")
        assert proc.returncode == 0
        info = _json(proc)
        entries = info["transformations"]["transformations"]
        assert entries and entries[0]["index"] == 0
        assert "accuracy_m" in entries[0] and "is_ballpark" in entries[0]

    def test_transformations_requires_crs(self, tmp_path):
        path = tmp_path / "nocrs.gpkg"
        gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1, 1)]).to_file(path)
        proc = _run("info", path, "--transformations", "EPSG:4326")
        assert proc.returncode == 1
        assert "needs an input with a CRS" in proc.stdout

    def test_dynamic_crs_details(self, tmp_path):
        path = tmp_path / "itrf.gpkg"
        gpd.GeoDataFrame({"id": [1]}, geometry=[Point(10, 50)], crs=9000).to_file(path)
        proc = _run("info", path)
        assert proc.returncode == 0
        assert "Dynamic CRS:   yes" in proc.stdout
        assert "no coordinate epoch" in proc.stdout
        proc = _run("info", path, "--json")
        crs = _json(proc)["crs"]
        assert crs["is_dynamic"] is True and crs["coordinate_epoch"] is None

    def test_compound_crs_details(self, tmp_path):
        path = tmp_path / "compound.gpkg"
        gpd.GeoDataFrame({"id": [1]}, geometry=[Point(500000, 6600000, 12)],
                         crs=5972).to_file(path)
        proc = _run("info", path)
        assert proc.returncode == 0
        assert "Vertical CRS:  NN2000 height" in proc.stdout


class TestFix:

    def test_swap_axes(self, swapped_gpkg, tmp_path):
        out = tmp_path / "fixed.gpkg"
        proc = _run("fix", swapped_gpkg, "-o", out, "--swap-axes")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "Swapped x/y axes on 5 features" in proc.stdout
        fixed = gpd.read_file(out)
        first = fixed.geometry.iloc[0]
        assert (first.x, first.y, first.z) == pytest.approx((-74.0, 40.7, 10.0))
        proc = _run("validate", out, "--strict")
        assert proc.returncode == 0, proc.stdout

    def test_transformation_index(self, nad27_gpkg, tmp_path):
        out = tmp_path / "wgs.gpkg"
        proc = _run("fix", nad27_gpkg, "-o", out, "--target-crs", "EPSG:4326",
                    "--transformation", "0", "--json")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        report = _json(proc)
        used = report["transformation"]["transformation_used"]
        assert used["selection"] == "index 0"
        assert "accuracy_m" in used
        assert gpd.read_file(out).crs.to_epsg() == 4326

    def test_default_reports_transformation(self, nad27_gpkg, tmp_path):
        out = tmp_path / "wgs.gpkg"
        proc = _run("fix", nad27_gpkg, "-o", out, "--target-crs", "EPSG:4326")
        assert proc.returncode == 0
        assert "Transformation: NAD27 to WGS 84" in proc.stdout
        assert "accuracy" in proc.stdout

    def test_transformation_out_of_range(self, nad27_gpkg, tmp_path):
        proc = _run("fix", nad27_gpkg, "-o", tmp_path / "x.gpkg", "--target-crs", "EPSG:4326",
                    "--transformation", "999")
        assert proc.returncode == 1
        assert "out of range" in proc.stdout

    def test_no_ballpark_refuses(self, ballpark_gpkg, tmp_path):
        out = tmp_path / "x.gpkg"
        proc = _run("fix", ballpark_gpkg, "-o", out, "--target-crs", "EPSG:4326",
                    "--no-ballpark")
        assert proc.returncode == 1
        assert "ballpark" in proc.stdout
        assert not out.exists()

    def test_ballpark_allowed_by_default(self, ballpark_gpkg, tmp_path):
        proc = _run("fix", ballpark_gpkg, "-o", tmp_path / "x.gpkg", "--target-crs", "EPSG:4326")
        assert proc.returncode == 0, proc.stdout

    def test_no_ballpark_with_real_transformation(self, nad27_gpkg, tmp_path):
        proc = _run("fix", nad27_gpkg, "-o", tmp_path / "x.gpkg", "--target-crs", "EPSG:4326",
                    "--no-ballpark")
        assert proc.returncode == 0, proc.stdout
        assert "ballpark excluded" in proc.stdout

    def test_pipeline_string(self, europe_gpkg, tmp_path):
        out = tmp_path / "shifted.gpkg"
        proc = _run("fix", europe_gpkg, "-o", out, "--target-crs", "EPSG:4326",
                    "--transformation", "+proj=pipeline +step +proj=affine +xoff=1")
        assert proc.returncode == 0, proc.stdout
        assert gpd.read_file(out).geometry.iloc[0].x == pytest.approx(3.35)

    def test_transformation_requires_target(self, nad27_gpkg, tmp_path):
        proc = _run("fix", nad27_gpkg, "-o", tmp_path / "x.gpkg", "--transformation", "0")
        assert proc.returncode == 1
        assert "require --target-crs" in proc.stdout

"""
CLI tests for extended formats and data sources:
fix/batch -f choices, info --list-formats, --table/--sql/--source-layer/
--max-features, PostGIS output (--output-table/--if-exists) and credential
redaction.

PostGIS tests are skipped unless GEOLINT_TEST_PG_URI is set (see
tests/core/test_sources.py).
"""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from geolint.core.io import FORMAT_EXTENSIONS
from tests.ogc_test_server import start_server

REPO_ROOT = Path(__file__).resolve().parents[2]
PG_URI = os.environ.get("GEOLINT_TEST_PG_URI")
needs_pg = pytest.mark.skipif(not PG_URI, reason="GEOLINT_TEST_PG_URI not set")
NEW_FORMATS = ["fgb", "kml", "csv", "gdb", "gml", "dxf", "tab"]


def run_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONWARNINGS"] = "ignore"
    return subprocess.run(
        [sys.executable, "-m", "geolint.cli.main", *map(str, args)],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=env, timeout=180,
    )


@pytest.fixture
def poly_gpkg(tmp_path):
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2], "name": ["a", "b"]},
        geometry=[Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                  Polygon([(20, 20), (30, 20), (30, 30), (20, 30)])],
        crs="EPSG:3857",
    )
    path = tmp_path / "in.gpkg"
    gdf.to_file(path, driver="GPKG")
    return path


@pytest.fixture(scope="module")
def ogc_base():
    proc, base = start_server(25)
    try:
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=10)


class TestListFormats:
    def test_text(self):
        res = run_cli("info", "--list-formats")
        assert res.returncode == 0, res.stdout + res.stderr
        out = res.stdout
        assert "Input formats:" in out and "Output formats" in out
        for token in (".fgb", ".gpx", ".gdb.zip", ".kmz", "postgresql://", "OAPIF:"):
            assert token in out
        for fmt in NEW_FORMATS:
            assert f"  {fmt} " in out

    def test_json(self):
        res = run_cli("info", "--list-formats", "--json")
        assert res.returncode == 0
        data = json.loads(res.stdout)
        assert set(NEW_FORMATS) <= set(data["output"])
        assert ".tab" in data["input"]

    def test_info_without_input_mentions_flag(self):
        res = run_cli("info")
        assert res.returncode == 1
        assert "--list-formats" in res.stdout


class TestFixFormats:
    @pytest.mark.parametrize("fmt", NEW_FORMATS)
    def test_fix_writes_each_format(self, tmp_path, poly_gpkg, fmt):
        out = tmp_path / f"out{FORMAT_EXTENSIONS[fmt]}"
        res = run_cli("fix", poly_gpkg, "-o", out, "-f", fmt, "--json")
        assert res.returncode == 0, res.stdout + res.stderr
        data = json.loads(res.stdout)
        assert data["output"]["format"] == fmt
        assert Path(data["output"]["path"]).exists()

    def test_fix_kml_reports_reprojection(self, tmp_path, poly_gpkg):
        res = run_cli("fix", poly_gpkg, "-o", tmp_path / "o.kml", "--json")
        data = json.loads(res.stdout)
        assert any("reprojected from EPSG:3857 to EPSG:4326" in n
                   for n in data["output"]["notes"])

    def test_fix_dxf_text_warns(self, tmp_path, poly_gpkg):
        res = run_cli("fix", poly_gpkg, "-o", tmp_path / "o.dxf")
        assert res.returncode == 0
        assert "Note: Warning: DXF output keeps geometry only" in res.stdout

    def test_fix_inferred_from_extension(self, tmp_path, poly_gpkg):
        res = run_cli("fix", poly_gpkg, "-o", tmp_path / "o.fgb")
        assert res.returncode == 0
        assert (tmp_path / "o.fgb").exists()

    def test_fix_rejects_unknown_format(self, tmp_path, poly_gpkg):
        res = run_cli("fix", poly_gpkg, "-o", tmp_path / "o.x", "-f", "xlsx")
        assert res.returncode == 2

    def test_fix_shp_zip_unchanged(self, tmp_path, poly_gpkg):
        res = run_cli("fix", poly_gpkg, "-o", tmp_path / "o.zip", "-f", "shp")
        assert res.returncode == 0
        assert (tmp_path / "o.zip").exists()

    def test_output_table_requires_postgis_output(self, tmp_path, poly_gpkg):
        res = run_cli("fix", poly_gpkg, "-o", tmp_path / "o.gpkg", "--output-table", "x")
        assert res.returncode == 1
        assert "--output-table" in res.stdout

    def test_fix_from_new_input_format(self, tmp_path, poly_gpkg):
        fgb = tmp_path / "in.fgb"
        assert run_cli("fix", poly_gpkg, "-o", fgb).returncode == 0
        res = run_cli("fix", fgb, "-o", tmp_path / "back.tab")
        assert res.returncode == 0, res.stdout
        assert gpd.read_file(tmp_path / "back.tab").shape[0] == 2


class TestBatchFormats:
    @pytest.mark.parametrize("fmt", ["fgb", "gdb", "csv"])
    def test_batch_formats(self, tmp_path, poly_gpkg, fmt):
        second = tmp_path / "second.geojson"
        gpd.read_file(poly_gpkg).to_file(second, driver="GeoJSON")
        outdir = tmp_path / "out"
        res = run_cli("batch", poly_gpkg, second, "-o", outdir, "-f", fmt)
        assert res.returncode == 0, res.stdout + res.stderr
        written = sorted(p.name for p in outdir.iterdir()
                         if p.suffix == FORMAT_EXTENSIONS[fmt])
        assert written == [f"in{FORMAT_EXTENSIONS[fmt]}", f"second{FORMAT_EXTENSIONS[fmt]}"]

    def test_batch_merge_kml(self, tmp_path, poly_gpkg):
        outdir = tmp_path / "out"
        res = run_cli("batch", poly_gpkg, "-o", outdir, "-f", "kml", "--merge")
        assert res.returncode == 0, res.stdout
        assert (outdir / "merged.kml").exists()


class TestValidateNewInputs:
    def test_validate_gpx(self, tmp_path):
        gpx = tmp_path / "t.gpx"
        gpx.write_text(
            '<?xml version="1.0"?><gpx version="1.1" creator="t" '
            'xmlns="http://www.topografix.com/GPX/1/1">'
            '<wpt lat="1" lon="2"/><wpt lat="3" lon="4"/></gpx>')
        res = run_cli("validate", gpx, "--json")
        assert res.returncode == 0, res.stdout
        assert json.loads(res.stdout)["file_info"]["feature_count"] == 2

    def test_validate_source_layer_on_gpkg_skips_multilayer(self, tmp_path):
        path = tmp_path / "m.gpkg"
        gdf = gpd.GeoDataFrame({"a": [1, 2, 3]}, geometry=[Point(0, 0), Point(1, 1),
                                                          Point(2, 2)], crs=4326)
        gdf.to_file(path, layer="one", driver="GPKG")
        gdf.iloc[:1].to_file(path, layer="two", driver="GPKG")
        res = run_cli("validate", path, "--source-layer", "two", "--json")
        assert res.returncode == 0, res.stdout
        assert json.loads(res.stdout)["file_info"]["feature_count"] == 1

    def test_table_flag_on_file_input_fails(self, poly_gpkg):
        res = run_cli("validate", poly_gpkg, "--table", "x", "--json")
        assert res.returncode == 1
        assert "postgresql://" in res.stdout


class TestOgcCli:
    def test_validate_oapif_with_cap(self, ogc_base):
        res = run_cli("validate", f"OAPIF:{ogc_base}", "--source-layer", "pts",
                      "--max-features", "5", "--json")
        assert res.returncode == 0, res.stdout + res.stderr
        data = json.loads(res.stdout)
        assert data["file_info"]["feature_count"] == 5
        assert data["file_info"]["file_name"] == "pts"
        assert any("Feature cap reached" in w for w in data["warnings"])

    def test_validate_oapif_multiple_layers_needs_choice(self, ogc_base):
        res = run_cli("validate", f"OAPIF:{ogc_base}", "--json")
        assert res.returncode == 1
        assert "--source-layer" in res.stdout

    def test_info_items_url(self, ogc_base):
        res = run_cli("info", f"{ogc_base}/collections/pts2/items", "--json")
        assert res.returncode == 0, res.stdout + res.stderr
        data = json.loads(res.stdout)
        assert data["feature_count"] == 25
        assert data["file_name"] == "pts2"

    def test_fix_from_wfs(self, tmp_path, ogc_base):
        out = tmp_path / "roads.fgb"
        res = run_cli("fix", f"WFS:{ogc_base}/wfs", "--source-layer", "roads", "-o", out)
        assert res.returncode == 0, res.stdout + res.stderr
        assert len(gpd.read_file(out)) == 2


class TestRedactionCli:
    SECRET = "Pa55-NotForLogs"

    def _uri(self):
        return f"postgresql://alice:{self.SECRET}@127.0.0.1:1/gis"

    def test_validate_unreachable_db(self, tmp_path):
        sarif = tmp_path / "r.sarif"
        report = tmp_path / "r.json"
        res = run_cli("validate", self._uri(), "--table", "roads", "--json",
                      "--sarif", sarif, "--report", report)
        assert res.returncode == 1
        assert self.SECRET not in res.stdout + res.stderr
        assert "alice:***@" in res.stdout
        assert self.SECRET not in sarif.read_text()
        assert self.SECRET not in report.read_text()

    def test_validate_text_mode(self):
        res = run_cli("validate", self._uri(), "--sql", "select 1")
        assert res.returncode == 1
        assert self.SECRET not in res.stdout + res.stderr

    def test_info_and_fix(self, tmp_path, poly_gpkg):
        res = run_cli("info", self._uri(), "--table", "roads")
        assert res.returncode == 1
        assert self.SECRET not in res.stdout + res.stderr
        res = run_cli("fix", poly_gpkg, "-o", self._uri(), "--output-table", "public.x")
        assert res.returncode == 1
        assert "Fix failed" in res.stdout
        assert self.SECRET not in res.stdout + res.stderr


@needs_pg
class TestPostgisCli:
    @pytest.fixture
    def table(self):
        sqlalchemy = pytest.importorskip("sqlalchemy")
        from geolint.core import sources
        name = f"public.cli_{uuid.uuid4().hex[:10]}"
        yield name
        engine = sources._engine(sources.parse_pg_uri(PG_URI)[0])
        with engine.begin() as conn:
            conn.execute(sqlalchemy.text(f"DROP TABLE IF EXISTS {name}"))
        engine.dispose()

    def _secret(self):
        from sqlalchemy.engine import make_url
        from geolint.core.sources import parse_pg_uri
        return make_url(parse_pg_uri(PG_URI)[0]).password

    def test_round_trip_through_cli(self, tmp_path, poly_gpkg, table):
        res = run_cli("fix", poly_gpkg, "-o", PG_URI, "--output-table", table, "--json")
        assert res.returncode == 0, res.stdout + res.stderr
        data = json.loads(res.stdout)
        assert data["output"]["format"] == "postgis"
        assert table in data["output"]["path"]
        secret = self._secret()
        if secret:
            assert secret not in res.stdout

        # Existing table: default --if-exists fail.
        res = run_cli("fix", poly_gpkg, "-o", PG_URI, "--output-table", table)
        assert res.returncode == 1
        assert "already exists" in res.stdout

        res = run_cli("fix", poly_gpkg, "-o", PG_URI, "--output-table", table,
                      "--if-exists", "append")
        assert res.returncode == 0, res.stdout

        res = run_cli("validate", PG_URI, "--table", table, "--json")
        assert res.returncode == 0, res.stdout
        data = json.loads(res.stdout)
        assert data["file_info"]["feature_count"] == 4
        assert data["file_info"]["file_name"] == table
        if secret:
            assert secret not in res.stdout

        res = run_cli("info", PG_URI, "--sql", f"SELECT * FROM {table} WHERE id = 1",
                      "--json")
        assert res.returncode == 0, res.stdout
        assert json.loads(res.stdout)["feature_count"] == 2

        out = tmp_path / "from_pg.gpkg"
        res = run_cli("fix", PG_URI, "--table", table, "--max-features", "3", "-o", out,
                      "--json")
        assert res.returncode == 0, res.stdout
        assert len(gpd.read_file(out)) == 3

        res = run_cli("fix", poly_gpkg, "-o", PG_URI, "--output-table", table,
                      "--if-exists", "replace")
        assert res.returncode == 0
        res = run_cli("info", PG_URI, "--table", table, "--json")
        assert json.loads(res.stdout)["feature_count"] == 2

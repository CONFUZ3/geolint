"""
CLI tests for attribute validation and shapefile attribute fidelity:
--encoding on validate / fix / info, the fix field-name map, and contract
rules gating validate's exit code.
"""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(*args, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "geolint.cli.main", *args],
        capture_output=True, text=True, encoding="utf-8", env=env, cwd=cwd,
    )


def _gdf(data):
    n = len(next(iter(data.values())))
    return gpd.GeoDataFrame(data, geometry=[Point(i, i) for i in range(n)], crs="EPSG:4326")


@pytest.fixture
def no_cpg_zip(tmp_path):
    """UTF-8 shapefile zipped without its .cpg (GDAL then assumes ISO-8859-1)."""
    d = tmp_path / "shp"
    d.mkdir()
    _gdf({'name': ['café', 'Zürich'], 'id': [1, 2]}).to_file(
        d / "data.shp", driver="ESRI Shapefile", encoding="UTF-8")
    (d / "data.cpg").unlink()
    zp = tmp_path / "nocpg.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for f in sorted(d.iterdir()):
            zf.write(f, f.name)
    return zp


@pytest.fixture
def roads_geojson(tmp_path):
    path = tmp_path / "roads.geojson"
    _gdf({
        'type': ['road', 'road', 'river'],
        'width': [3.0, 0.0, 0.0],
        'code': ['A', 'B', 'Z'],
        'built': ['2001-01-01', '1850-01-01', 'unknown'],
    }).to_file(path, driver="GeoJSON")
    return path


class TestEncodingFlag:
    def test_validate_reports_mojibake_then_override_fixes(self, no_cpg_zip):
        r = _run("validate", str(no_cpg_zip), "--json")
        assert r.returncode == 0, r.stdout + r.stderr
        data = json.loads(r.stdout)
        te = data['checks']['attributes']['text_encoding']
        assert te['mojibake_count'] == 2
        assert te['source_encoding']['cpg_present'] is False
        ids = [f['check_id'] for f in data['findings']]
        assert ids.count('text_encoding') == 2

        r = _run("validate", str(no_cpg_zip), "--json", "--encoding", "UTF-8")
        assert r.returncode == 0
        data = json.loads(r.stdout)
        assert data['checks']['attributes']['text_encoding']['mojibake_count'] == 0
        assert 'text_encoding' not in [f['check_id'] for f in data['findings']]

    def test_strict_gates_on_text_encoding_warning(self, no_cpg_zip):
        assert _run("validate", str(no_cpg_zip), "--strict").returncode == 1
        assert _run("validate", str(no_cpg_zip), "--strict", "--encoding", "UTF-8").returncode == 0

    def test_info_shows_detected_encoding(self, no_cpg_zip):
        r = _run("info", str(no_cpg_zip))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "Encoding:      ISO-8859-1 (source: gdal_default)" in r.stdout
        assert ".cpg:        (missing)" in r.stdout
        assert "DBF LDID:" in r.stdout

        r = _run("info", str(no_cpg_zip), "--json", "--encoding", "UTF-8")
        enc = json.loads(r.stdout)['encoding']
        assert enc['effective_encoding'] == 'UTF-8' and enc['encoding_source'] == 'override'

    def test_info_geojson_encoding(self, roads_geojson):
        r = _run("info", str(roads_geojson), "--json")
        assert json.loads(r.stdout)['encoding']['effective_encoding'] == 'UTF-8'

    def test_fix_with_encoding_rewrites_clean_utf8(self, no_cpg_zip, tmp_path):
        out = tmp_path / "fixed.zip"
        r = _run("fix", str(no_cpg_zip), "-o", str(out), "--encoding", "UTF-8", "--json")
        assert r.returncode == 0, r.stdout + r.stderr
        report = json.loads(r.stdout)
        assert report['shapefile_export']['encoding'] == 'UTF-8'
        back = gpd.read_file(f"zip://{out}!data.shp")
        assert back['name'].iloc[0] == 'café'


class TestFixFieldMap:
    def test_human_output_lists_renamed_fields(self, tmp_path):
        src = tmp_path / "long.geojson"
        _gdf({'population_2020': [1], 'population_2021': [2], 'id': [1]}).to_file(src, driver="GeoJSON")
        out = tmp_path / "out.zip"
        r = _run("fix", str(src), "-o", str(out))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "Shapefile encoding: UTF-8 (.cpg written)" in r.stdout
        assert "population_2020 -> population" in r.stdout
        assert "population_2021 -> populati_1" in r.stdout
        assert "data_fieldmap.json" in r.stdout
        with zipfile.ZipFile(out) as zf:
            assert {'data.cpg', 'data_fieldmap.json'} <= set(zf.namelist())

    def test_json_report_contains_map(self, tmp_path):
        src = tmp_path / "long.geojson"
        _gdf({'a_very_long_name': [1], 'id': [1]}).to_file(src, driver="GeoJSON")
        out = tmp_path / "out.zip"
        report_path = tmp_path / "rep.json"
        r = _run("fix", str(src), "-o", str(out), "--json", "--report", str(report_path))
        assert r.returncode == 0
        exp = json.loads(r.stdout.split("Report written")[0])['shapefile_export']
        assert exp['renamed_fields'] == {'a_very_long_name': 'a_very_lon'}
        assert exp['field_map'] == {'a_very_long_name': 'a_very_lon', 'id': 'id'}
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        assert saved['shapefile_export']['renamed_fields'] == {'a_very_long_name': 'a_very_lon'}

    def test_no_rename_message_when_names_fit(self, tmp_path):
        src = tmp_path / "s.geojson"
        _gdf({'id': [1]}).to_file(src, driver="GeoJSON")
        r = _run("fix", str(src), "-o", str(tmp_path / "o.zip"))
        assert r.returncode == 0
        assert "Field names changed" not in r.stdout

    def test_gpkg_output_has_no_shapefile_section(self, tmp_path):
        src = tmp_path / "s.geojson"
        _gdf({'a_very_long_name': [1]}).to_file(src, driver="GeoJSON")
        r = _run("fix", str(src), "-o", str(tmp_path / "o.gpkg"), "--json")
        assert 'shapefile_export' not in json.loads(r.stdout)


class TestContractRulesCli:
    def _config(self, directory: Path, body: str) -> Path:
        cfg = directory / "geolint.toml"
        cfg.write_text(body, encoding="utf-8")
        return cfg

    def test_cross_field_rule_fails_validate(self, roads_geojson, tmp_path):
        cfg = self._config(tmp_path, (
            "[[contract.rules]]\n"
            "name = \"road_width\"\n"
            "when = \"type == 'road'\"\n"
            "then = \"width > 0\"\n"
            "message = \"roads need a width\"\n"
        ))
        r = _run("validate", str(roads_geojson), "--config", str(cfg), "--json")
        assert r.returncode == 1
        findings = json.loads(r.stdout)['findings']
        f = [x for x in findings if x['check_id'] == 'contract.rule.road_width'][0]
        assert f['count'] == 1 and f['locations'] == [1]
        assert f['message'] == 'roads need a width (1 rows)'

    def test_warning_rule_passes_unless_strict(self, roads_geojson, tmp_path):
        cfg = self._config(tmp_path, (
            "[[contract.rules]]\n"
            "name = \"road_width\"\n"
            "when = \"type == 'road'\"\n"
            "then = \"width > 0\"\n"
            "severity = \"warning\"\n"
        ))
        assert _run("validate", str(roads_geojson), "--config", str(cfg)).returncode == 0
        assert _run("validate", str(roads_geojson), "--config", str(cfg), "--strict").returncode == 1

    def test_injection_attempt_is_a_contract_error(self, roads_geojson, tmp_path):
        marker = tmp_path / "pwned"
        cfg = self._config(tmp_path, (
            "[[contract.rules]]\n"
            "name = \"evil\"\n"
            f"then = \"__import__('os').system('touch {marker.as_posix()}')\"\n"
        ))
        r = _run("validate", str(roads_geojson), "--config", str(cfg))
        assert r.returncode == 1
        assert "contract.rule.evil" in r.stdout
        assert "invalid contract rule 'evil'" in r.stdout
        assert not marker.exists()

    def test_lookup_domain_and_dates(self, roads_geojson, tmp_path):
        (tmp_path / "codes.csv").write_text("code,label\nA,x\nB,y\n", encoding="utf-8")
        cfg = self._config(tmp_path, (
            "[[contract.columns]]\n"
            "name = \"code\"\n"
            "lookup = \"codes.csv\"\n"
            "lookup_column = \"code\"\n"
            "[[contract.columns]]\n"
            "name = \"type\"\n"
            "domain = {road = \"Road\"}\n"
            "max_length = 4\n"
            "[[contract.columns]]\n"
            "name = \"built\"\n"
            "date_format = \"%Y-%m-%d\"\n"
            "min_date = 1900-01-01\n"
            "not_future = true\n"
        ))
        # Run from another directory: the lookup path must resolve next to the config.
        r = _run("validate", str(roads_geojson), "--config", str(cfg), "--json", cwd=str(REPO_ROOT))
        assert r.returncode == 1, r.stdout + r.stderr
        ids = {f['check_id']: f for f in json.loads(r.stdout)['findings']}
        assert ids['contract.lookup.code']['locations'] == [2]
        assert ids['contract.domain.type']['locations'] == [2]
        assert ids['contract.max_length.type']['locations'] == [2]
        assert ids['contract.date_format.built']['locations'] == [2]
        assert ids['contract.date_range.built']['locations'] == [1]


class TestFieldLengthCli:
    def test_field_length_limits_finding(self, tmp_path):
        src = tmp_path / "long.geojson"
        _gdf({'notes': ['x' * 300, 'short']}).to_file(src, driver="GeoJSON")
        r = _run("validate", str(src), "--json")
        assert r.returncode == 0
        ids = [f['check_id'] for f in json.loads(r.stdout)['findings']]
        assert 'field_length_limits' in ids
        assert _run("validate", str(src), "--strict").returncode == 1


def test_help_lists_encoding_flag():
    for cmd in ("validate", "fix", "info"):
        r = _run(cmd, "--help")
        assert "--encoding ENC" in r.stdout

"""
Tests for attribute checks (field_length_limits, text_encoding), shapefile
encoding inspection, the encoding override and shapefile export fidelity.
"""

import json
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from geolint.core.attributes import (
    add_attribute_findings,
    check_field_length_limits,
    check_text_encoding,
    detect_encoding,
    is_mojibake,
    shapefile_encoding_info,
    shapefile_field_map,
)
from geolint.core.checks import run_checks
from geolint.core.config import DEFAULT_SEVERITIES, Config, default_config
from geolint.core.findings import collect_findings
from geolint.core.io import save_dataset
from geolint.core.validation import load_dataset, run_validation


def _gdf(data, crs="EPSG:4326"):
    n = len(next(iter(data.values())))
    return gpd.GeoDataFrame(data, geometry=[Point(i, i) for i in range(n)], crs=crs)


def _write_shp(gdf, directory: Path, name="data", encoding="UTF-8", keep_cpg=True, ldid=None):
    """Write a shapefile, optionally drop its .cpg and patch the DBF LDID byte."""
    directory.mkdir(parents=True, exist_ok=True)
    shp = directory / f"{name}.shp"
    gdf.to_file(shp, driver="ESRI Shapefile", encoding=encoding)
    if not keep_cpg:
        (directory / f"{name}.cpg").unlink()
    if ldid is not None:
        dbf = directory / f"{name}.dbf"
        raw = bytearray(dbf.read_bytes())
        raw[29] = ldid
        dbf.write_bytes(bytes(raw))
    return shp


def _zip_dir(directory: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(directory.iterdir()):
            zf.write(f, f.name)
    return zip_path


# ---------------------------------------------------------------------------
# field_length_limits
# ---------------------------------------------------------------------------

class TestFieldLengthLimits:
    def test_text_over_254_bytes(self):
        g = _gdf({
            'ascii': ['a' * 254, 'a' * 255, None],
            # 128 two-byte chars = 256 bytes but only 128 characters
            'multi': ['é' * 127, 'é' * 128, 'ok'],
        })
        r = check_field_length_limits(g)
        assert r['text_too_long'] == {'ascii': 1, 'multi': 1}
        assert r['violation_count'] == 2
        assert r['sample_indices'] == [1]

    def test_numeric_overflow(self):
        g = _gdf({
            'i': np.array([10 ** 18 - 1, 10 ** 18, -(10 ** 18), 5], dtype=np.int64),
            'f': [1e17, 1e18, np.nan, np.inf],
            'b': [True, False, True, False],
            'u': np.array([1, 2, 10 ** 19, 3], dtype=np.uint64),
        })
        r = check_field_length_limits(g)
        assert r['numeric_overflow'] == {'i': 2, 'f': 1, 'u': 1}
        assert r['sample_indices'] == [1, 2]

    def test_nullable_integer(self):
        g = _gdf({'n': pd.array([1, None, 10 ** 18], dtype='Int64')})
        assert check_field_length_limits(g)['numeric_overflow'] == {'n': 1}

    def test_clean_and_empty(self, sample_point_gdf):
        assert check_field_length_limits(sample_point_gdf)['violation_count'] == 0
        empty = gpd.GeoDataFrame({'a': []}, geometry=[], crs="EPSG:4326")
        assert check_field_length_limits(empty)['violation_count'] == 0

    def test_mixed_object_column(self):
        g = _gdf({'o': pd.Series(['x' * 300, 5, None], dtype=object)})
        assert check_field_length_limits(g)['text_too_long'] == {'o': 1}

    def test_in_run_checks_and_findings(self):
        g = _gdf({'t': ['x' * 400, 'y']})
        checks = run_checks(g)
        assert checks['attributes']['field_length_limits']['violation_count'] == 1
        findings = collect_findings({'checks': checks})
        f = [x for x in findings if x['check_id'] == 'field_length_limits']
        assert len(f) == 1 and f[0]['severity'] == 'warning' and f[0]['locations'] == [0]
        assert "t: 1 text" in f[0]['message']


# ---------------------------------------------------------------------------
# text_encoding
# ---------------------------------------------------------------------------

class TestMojibake:
    @pytest.mark.parametrize("text", [
        "cafÃ©", "itâ€™s", "Â°C", "ZÃ¼rich", "naÃ¯ve", "â€œquotedâ€\x9d", "SÃ£o Paulo",
    ])
    def test_detects(self, text):
        assert is_mojibake(text)

    @pytest.mark.parametrize("text", [
        "café", "Zürich", "São Paulo", "Ãgua", "plain ascii", "東京", "Ærøskøbing",
        "Â", "naïve", "", None, 5,
    ])
    def test_ignores_clean_text(self, text):
        assert not is_mojibake(text)

    def test_check_counts_and_samples(self):
        g = _gdf({
            'name': ['café', 'cafÃ©', 'bad�', None, 'ok'],
            'n': [1, 2, 3, 4, 5],
            'other': ['x', 'y', 'z', 'w', 'itâ€™s'],
        })
        r = check_text_encoding(g)
        assert r['mojibake_count'] == 2
        assert r['replacement_char_count'] == 1
        assert r['affected_count'] == 3
        assert r['sample_indices'] == [1, 2, 4]
        assert r['columns']['name']['mojibake_count'] == 1
        assert r['columns']['name']['replacement_char_count'] == 1
        assert 'n' not in r['columns']
        assert r['non_ascii_value_count'] == 4

    def test_object_column_with_non_strings(self):
        g = _gdf({'o': pd.Series(['cafÃ©', 3, None, b'bytes'], dtype=object)})
        r = check_text_encoding(g)
        assert r['mojibake_count'] == 1 and r['sample_indices'] == [0]

    def test_clean_and_empty(self, sample_point_gdf):
        assert check_text_encoding(sample_point_gdf)['affected_count'] == 0
        empty = gpd.GeoDataFrame({'a': []}, geometry=[], crs="EPSG:4326")
        assert check_text_encoding(empty)['affected_count'] == 0

    def test_finding(self):
        checks = run_checks(_gdf({'s': ['cafÃ©', 'x']}))
        f = [x for x in collect_findings({'checks': checks}) if x['check_id'] == 'text_encoding']
        assert len(f) == 1 and f[0]['severity'] == 'warning' and f[0]['count'] == 1
        assert f[0]['locations'] == [0]

    def test_severity_off(self):
        checks = run_checks(_gdf({'s': ['cafÃ©', 'x' * 300]}))
        cfg = Config(severities={**DEFAULT_SEVERITIES, 'text_encoding': 'off',
                                 'field_length_limits': 'error'})
        ids = {f['check_id']: f['severity'] for f in collect_findings({'checks': checks}, cfg)}
        assert 'text_encoding' not in ids
        assert ids['field_length_limits'] == 'error'

    def test_errored_check_is_ignored_by_findings(self):
        added = []
        add_attribute_findings({'text_encoding': {'error': 'boom'},
                                'field_length_limits': {'error': 'boom'}},
                               lambda *a, **k: added.append(a))
        assert added == []


def test_default_severities_registered():
    assert DEFAULT_SEVERITIES['field_length_limits'] == 'warning'
    assert DEFAULT_SEVERITIES['text_encoding'] == 'warning'
    assert default_config().severity('text_encoding') == 'warning'


# ---------------------------------------------------------------------------
# Shapefile encoding inspection and the encoding override
# ---------------------------------------------------------------------------

@pytest.fixture
def utf8_text_gdf():
    return _gdf({'name': ['café', 'Zürich', 'plain'], 'id': [1, 2, 3]})


class TestShapefileEncoding:
    def test_cpg_present(self, tmp_path, utf8_text_gdf):
        shp = _write_shp(utf8_text_gdf, tmp_path / "a")
        info = shapefile_encoding_info(shp)
        assert info['cpg_present'] and info['cpg_encoding'] == 'UTF-8'
        assert info['effective_encoding'] == 'UTF-8' and info['encoding_source'] == 'cpg'
        assert info['dbf_language_driver'] == 0

    def test_ldid_without_cpg(self, tmp_path, utf8_text_gdf):
        shp = _write_shp(utf8_text_gdf, tmp_path / "b", encoding="cp1252", keep_cpg=False, ldid=0x57)
        info = shapefile_encoding_info(shp)
        assert not info['cpg_present']
        assert info['dbf_language_driver'] == 0x57
        assert info['dbf_language_driver_hex'] == '0x57'
        assert info['ldid_encoding'] == 'ISO-8859-1'
        assert info['encoding_source'] == 'ldid'

    def test_no_declaration_falls_back_to_gdal_default(self, tmp_path, utf8_text_gdf):
        shp = _write_shp(utf8_text_gdf, tmp_path / "c", keep_cpg=False)
        zp = _zip_dir(tmp_path / "c", tmp_path / "c.zip")
        for target in (shp, zp):
            info = shapefile_encoding_info(target)
            assert info['encoding_source'] == 'gdal_default'
            assert info['effective_encoding'] == 'ISO-8859-1'

    def test_override_wins(self, tmp_path, utf8_text_gdf):
        shp = _write_shp(utf8_text_gdf, tmp_path / "d")
        info = shapefile_encoding_info(shp, override='CP1252')
        assert info['effective_encoding'] == 'CP1252' and info['encoding_source'] == 'override'

    def test_zip_without_shp(self, tmp_path):
        zp = tmp_path / "x.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("readme.txt", "hi")
        with pytest.raises(ValueError):
            shapefile_encoding_info(zp)
        assert 'error' in detect_encoding(zp)

    def test_detect_encoding_other_formats(self, tmp_path, utf8_text_gdf):
        gj = tmp_path / "a.geojson"
        utf8_text_gdf.to_file(gj, driver="GeoJSON")
        assert detect_encoding(gj)['effective_encoding'] == 'UTF-8'
        assert detect_encoding("s3://bucket/x.shp")['effective_encoding'] is None
        assert detect_encoding(tmp_path / "a.csv")['encoding_source'] == 'assumed'

    def test_missing_cpg_reads_mojibake_and_override_fixes_it(self, tmp_path, utf8_text_gdf):
        _write_shp(utf8_text_gdf, tmp_path / "e", keep_cpg=False)
        zp = _zip_dir(tmp_path / "e", tmp_path / "e.zip")

        report, gdf = run_validation(zp, config=default_config())
        assert gdf['name'].iloc[0] == 'cafÃ©'
        te = report['checks']['attributes']['text_encoding']
        assert te['mojibake_count'] == 2
        assert te['source_encoding']['cpg_present'] is False
        assert 'UTF-8' in te['suggestion']
        fps = {f['fingerprint'] for f in report['findings'] if f['check_id'] == 'text_encoding'}
        assert fps == {'text_encoding', 'text_encoding.cpg_missing'}

        report2, gdf2 = run_validation(zp, config=default_config(), encoding='UTF-8')
        assert gdf2['name'].iloc[0] == 'café'
        te2 = report2['checks']['attributes']['text_encoding']
        assert te2['mojibake_count'] == 0
        assert te2['source_encoding']['encoding_source'] == 'override'
        assert not [f for f in report2['findings'] if f['check_id'] == 'text_encoding']

    def test_load_dataset_encoding_for_plain_shp(self, tmp_path, utf8_text_gdf):
        shp = _write_shp(utf8_text_gdf, tmp_path / "f", keep_cpg=False)
        assert load_dataset(shp)['name'].iloc[0] == 'cafÃ©'
        assert load_dataset(shp, encoding='UTF-8')['name'].iloc[0] == 'café'
        zp = _zip_dir(tmp_path / "f", tmp_path / "f.zip")
        assert load_dataset(zp, encoding='UTF-8')['name'].iloc[0] == 'café'

    def test_encoding_ignored_for_geojson(self, tmp_path, utf8_text_gdf):
        gj = tmp_path / "a.geojson"
        utf8_text_gdf.to_file(gj, driver="GeoJSON")
        assert load_dataset(gj, encoding='latin1')['name'].iloc[0] == 'café'

    def test_ascii_only_shapefile_without_cpg_has_no_finding(self, tmp_path):
        _write_shp(_gdf({'name': ['a', 'b']}), tmp_path / "g", keep_cpg=False)
        zp = _zip_dir(tmp_path / "g", tmp_path / "g.zip")
        report, _ = run_validation(zp, config=default_config())
        assert not [f for f in report['findings'] if f['check_id'] == 'text_encoding']


# ---------------------------------------------------------------------------
# Shapefile export fidelity
# ---------------------------------------------------------------------------

class TestFieldMap:
    def test_short_names_kept(self):
        assert shapefile_field_map(['id', 'name']) == {'id': 'id', 'name': 'name'}

    def test_truncation_and_dedup(self):
        m = shapefile_field_map(['population_2020', 'population_2021', 'population', 'x'])
        assert m == {
            'population_2020': 'populati_1',
            'population_2021': 'populati_2',
            'population': 'population',
            'x': 'x',
        }
        assert all(len(v) <= 10 for v in m.values())

    def test_first_long_name_takes_plain_truncation(self):
        m = shapefile_field_map(['a_very_long_name', 'a_very_long_name2'])
        assert m == {'a_very_long_name': 'a_very_lon', 'a_very_long_name2': 'a_very_l_1'}

    def test_case_insensitive_collisions(self):
        m = shapefile_field_map(['Name', 'name'])
        assert m['Name'] == 'Name' and m['name'] == 'name_1'

    def test_deterministic_and_unique(self):
        cols = [f"measurement_{i:03d}" for i in range(30)]
        m1 = shapefile_field_map(cols)
        assert m1 == shapefile_field_map(cols)
        assert len({v.lower() for v in m1.values()}) == 30
        assert all(len(v.encode('utf-8')) <= 10 for v in m1.values())

    def test_non_ascii_truncated_by_bytes(self):
        m = shapefile_field_map(['nämé_lóng_x'])
        assert len(m['nämé_lóng_x'].encode('utf-8')) <= 10
        assert m['nämé_lóng_x'] == 'nämé_ló'

    def test_empty_and_non_string_names(self):
        m = shapefile_field_map(['', 5])
        assert m == {'': 'field', '5': '5'}


class TestShapefileExport:
    def test_cpg_and_field_map_written(self, tmp_path):
        g = _gdf({'a_very_long_name': [1, 2], 'a_very_long_name2': ['é', 'x'], 'id': [1, 2]})
        info = {}
        out = save_dataset(g, tmp_path / "out.zip", export_info=info)
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
            assert 'data.cpg' in names
            assert zf.read('data.cpg').decode() == 'UTF-8'
            assert 'data_fieldmap.json' in names
            fm = json.loads(zf.read('data_fieldmap.json'))
        assert fm['renamed_fields'] == {'a_very_long_name': 'a_very_lon',
                                        'a_very_long_name2': 'a_very_l_1'}
        assert info['format'] == 'shp' and info['encoding'] == 'UTF-8'
        assert info['renamed_fields'] == fm['renamed_fields']
        assert info['field_map']['id'] == 'id'
        back = load_dataset(out)
        assert list(back.columns[:3]) == ['a_very_lon', 'a_very_l_1', 'id']
        assert back['a_very_l_1'].iloc[0] == 'é'

    def test_no_fieldmap_file_when_nothing_renamed(self, tmp_path):
        info = {}
        out = save_dataset(_gdf({'id': [1]}), tmp_path / "o.shp", export_info=info)
        assert out.suffix == '.zip'
        with zipfile.ZipFile(out) as zf:
            assert 'data_fieldmap.json' not in zf.namelist()
            assert 'data.cpg' in zf.namelist()
        assert info['renamed_fields'] == {} and info['fieldmap_file'] is None

    def test_non_ascii_field_name_roundtrip(self, tmp_path):
        g = _gdf({'nämé_lóng_x': [1], 'straße': ['ß']})
        info = {}
        out = save_dataset(g, tmp_path / "u.zip", export_info=info)
        back = load_dataset(out)
        assert info['field_map']['nämé_lóng_x'] in back.columns
        assert back['straße'].iloc[0] == 'ß'

    def test_other_formats_record_format_only(self, tmp_path):
        info = {}
        save_dataset(_gdf({'a_very_long_name': [1]}), tmp_path / "o.gpkg", export_info=info)
        assert info == {'format': 'gpkg'}

    def test_signature_backwards_compatible(self, tmp_path):
        out = save_dataset(_gdf({'id': [1]}), tmp_path / "o.zip", "shp")
        assert isinstance(out, Path) and out.exists()

    def test_exported_zip_validates_cleanly(self, tmp_path):
        g = _gdf({'description_text': ['café', 'Zürich']})
        out = save_dataset(g, tmp_path / "v.zip")
        report, gdf = run_validation(out, config=default_config())
        assert gdf['descriptio'].iloc[0] == 'café'
        te = report['checks']['attributes']['text_encoding']
        assert te['mojibake_count'] == 0
        assert te['source_encoding']['cpg_encoding'] == 'UTF-8'

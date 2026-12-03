"""Tests for per-feature exceptions (geolint.core.exceptions)."""

import json
from datetime import date

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from geolint.core.config import Config, default_config, load_config
from geolint.core.exceptions import (
    DEFAULT_EXCEPTIONS_FILE,
    add_entry,
    apply_exceptions,
    apply_exceptions_to_report,
    build_key_index,
    empty_exceptions,
    exceptions_settings,
    feature_keys,
    geometry_keys,
    id_keys,
    is_expired,
    load_exceptions,
    new_entry,
    remove_entries,
    resolve_exceptions_path,
    resolve_feature,
    save_exceptions,
)
from geolint.core.findings import collect_findings
from geolint.core.validation import _populate_report

TODAY = date(2026, 12, 3)
BOWTIE = Polygon([(5, 5), (6, 6), (6, 5), (5, 6)])


def _report(gdf, config=None):
    config = config or default_config()
    report = {'validation': {'crs_present': gdf.crs is not None}, 'warnings': [], 'errors': []}
    _populate_report(report, gdf, config)
    report['findings'] = collect_findings(report, config)
    return report


def _entry(check, feature, **kw):
    return new_entry(check, feature, kw.pop('reason', 'accepted'), created=TODAY, **kw)


def _by_id(findings):
    return {f['check_id']: f for f in findings}


@pytest.fixture
def polys():
    return gpd.GeoDataFrame(
        {'pid': [10, 11, 12, 13, 14]},
        geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3), BOWTIE, box(20, 20, 21, 21), BOWTIE],
        crs='EPSG:3857',
    )


class TestFileIO:
    def test_missing_file_is_empty(self, tmp_path):
        assert load_exceptions(tmp_path / 'nope.json') == empty_exceptions()

    def test_round_trip(self, tmp_path):
        doc = empty_exceptions()
        add_entry(doc, _entry('slivers', 'row:1', author='me', expires='2027-01-01'))
        path = save_exceptions(tmp_path / 'sub' / 'x.json', doc)
        loaded = load_exceptions(path)
        assert loaded['exceptions'][0]['author'] == 'me'
        assert loaded['exceptions'][0]['expires'] == '2027-01-01'
        assert loaded['exceptions'][0]['created'] == TODAY.isoformat()

    def test_bare_list_accepted(self, tmp_path):
        p = tmp_path / 'x.json'
        p.write_text(json.dumps([{'check_id': 'slivers', 'feature': 'row:0', 'reason': 'r'}]))
        assert len(load_exceptions(p)['exceptions']) == 1

    @pytest.mark.parametrize('payload', [
        '{not json',
        json.dumps({'exceptions': 'nope'}),
        json.dumps({'exceptions': [{'check_id': 'slivers', 'feature': 'row:0'}]}),
        json.dumps({'exceptions': [{'check_id': 'slivers', 'feature': 'row:0',
                                    'reason': 'r', 'expires': '31/12/2026'}]}),
    ])
    def test_invalid_files_raise(self, tmp_path, payload):
        p = tmp_path / 'x.json'
        p.write_text(payload)
        with pytest.raises(ValueError):
            load_exceptions(p)

    def test_reason_required(self):
        with pytest.raises(ValueError):
            new_entry('slivers', 'row:0', '   ')

    def test_add_replaces_same_check_and_feature(self):
        doc = empty_exceptions()
        assert add_entry(doc, _entry('slivers', 'row:0'))[0] == 'added'
        assert add_entry(doc, _entry('slivers', 'row:0', reason='new'))[0] == 'updated'
        assert add_entry(doc, _entry('winding_order', 'row:0'))[0] == 'added'
        assert len(doc['exceptions']) == 2
        assert doc['exceptions'][0]['reason'] == 'new'

    def test_remove(self):
        doc = empty_exceptions()
        for c in ('slivers', 'winding_order', 'slivers'):
            doc['exceptions'].append(_entry(c, f'row:{len(doc["exceptions"])}'))
        assert len(remove_entries(doc, check_id='slivers')) == 2
        assert len(doc['exceptions']) == 1
        with pytest.raises(IndexError):
            remove_entries(doc, index=5)
        with pytest.raises(ValueError):
            remove_entries(doc)
        assert remove_entries(doc, index=0)[0]['check_id'] == 'winding_order'

    def test_expiry_is_inclusive(self):
        e = _entry('slivers', 'row:0', expires='2026-12-03')
        assert not is_expired(e, TODAY)
        assert is_expired(e, date(2026, 12, 4))
        assert not is_expired(_entry('slivers', 'row:0'), TODAY)


class TestKeys:
    def test_geometry_key_survives_reordering(self, polys):
        keys = geometry_keys(polys)
        reordered = polys.iloc[[3, 0, 1, 2, 4]].reset_index(drop=True)
        assert geometry_keys(reordered)[1] == keys[0]
        assert geometry_keys(reordered)[0] == keys[3]

    def test_geometry_key_ignores_vertex_order(self):
        a = gpd.GeoDataFrame(geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])])
        b = gpd.GeoDataFrame(geometry=[Polygon([(1, 1), (0, 1), (0, 0), (1, 0)])])
        assert geometry_keys(a) == geometry_keys(b)

    def test_identical_geometries_get_occurrence_suffix(self, polys):
        keys = geometry_keys(polys)
        assert keys[4] == keys[2] + '#2'
        assert len(set(keys)) == len(keys)

    def test_null_and_empty_fall_back_to_row(self):
        gdf = gpd.GeoDataFrame(geometry=[None, Polygon(), Point(1, 1)])
        keys = feature_keys(gdf)
        assert keys[0] == 'row:0' and keys[1] == 'row:1'
        assert keys[2].startswith('geom:')

    def test_id_keys_normalize_values(self):
        gdf = gpd.GeoDataFrame({'fid': [1.0, 2.0, None, 1.0]}, geometry=[Point(i, i) for i in range(4)])
        keys = id_keys(gdf, 'fid')
        assert keys[:3] == ['id:fid=1', 'id:fid=2', None]
        assert keys[3] == 'id:fid=1#2'
        # null id falls back to geometry key
        assert feature_keys(gdf, 'fid')[2].startswith('geom:')

    def test_resolve_feature(self, polys):
        assert resolve_feature(polys, '1').startswith('geom:')
        assert resolve_feature(polys, '1', 'pid') == 'id:pid=11'
        assert resolve_feature(polys, '13', 'pid') == 'id:pid=13'
        assert resolve_feature(polys, '3', 'pid') == 'id:pid=13'  # not an id -> row
        assert resolve_feature(polys, 'row:2') == 'row:2'
        key = geometry_keys(polys)[0]
        assert resolve_feature(polys, key) == key

    @pytest.mark.parametrize('value,col', [
        ('99', None), ('geom:deadbeef', None), ('row:99', None), ('abc', None),
        ('id:nope=1', None), ('id:', None), ('1', 'missing_col'),
    ])
    def test_resolve_feature_errors(self, polys, value, col):
        with pytest.raises(ValueError):
            resolve_feature(polys, value, col)

    def test_key_index_covers_all_forms(self, polys):
        idx = build_key_index(polys, ['pid'])
        assert idx['row:3'] == 3 and idx['id:pid=13'] == 3
        assert idx[geometry_keys(polys)[3]] == 3


class TestApply:
    def test_no_entries_is_noop(self, polys):
        report = _report(polys)
        out, summary = apply_exceptions(report['findings'], [], polys, report=report)
        assert out == report['findings']
        assert summary['total'] == 0

    def test_single_location_finding_dropped(self, polys):
        report = _report(polys)
        before = _by_id(report['findings'])['invalid_geometries']
        assert before['count'] == 2
        entries = [_entry('invalid_geometries', geometry_keys(polys)[2]),
                   _entry('invalid_geometries', geometry_keys(polys)[4])]
        out, summary = apply_exceptions(report['findings'], entries, polys,
                                        report=report, today=TODAY)
        assert 'invalid_geometries' not in _by_id(out)
        assert summary['applied'] == 2 and summary['suppressed_findings'] == 1
        assert summary['stale'] == []

    def test_partial_exception_adjusts_count_and_locations(self, polys):
        report = _report(polys)
        entries = [_entry('invalid_geometries', 'row:2')]
        out, _ = apply_exceptions(report['findings'], entries, polys, report=report, today=TODAY)
        f = _by_id(out)['invalid_geometries']
        assert f['count'] == 1
        assert f['locations'] == [4]
        assert f['message'].startswith('1 invalid geometries') and '(1 excepted)' in f['message']
        assert f['fingerprint'] == 'invalid_geometries'

    def test_input_findings_not_mutated(self, polys):
        report = _report(polys)
        snapshot = json.dumps(report['findings'], sort_keys=True)
        apply_exceptions(report['findings'], [_entry('invalid_geometries', 'row:2')], polys,
                         report=report, today=TODAY)
        assert json.dumps(report['findings'], sort_keys=True) == snapshot

    def test_overlap_pairs_excepted_by_feature(self):
        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3), box(1.5, 0, 4, 1.5),
                                         box(10, 10, 11, 11)])
        report = _report(gdf)
        assert _by_id(report['findings'])['overlapping_polygons']['count'] == 3
        out, _ = apply_exceptions(report['findings'], [_entry('overlapping_polygons', 'row:2')],
                                  gdf, report=report, today=TODAY)
        assert _by_id(out)['overlapping_polygons']['count'] == 1
        # Rows 1 and 2 share pair (1, 2): it is counted once, so 3 units, not 4.
        out, summary = apply_exceptions(report['findings'],
                                        [_entry('overlapping_polygons', 'row:1'),
                                         _entry('overlapping_polygons', 'row:2')],
                                        gdf, report=report, today=TODAY)
        assert 'overlapping_polygons' not in _by_id(out)
        assert summary['excepted_units'] == 3
        # Row 3 overlaps nothing: stale.
        out, summary = apply_exceptions(report['findings'], [_entry('overlapping_polygons', 'row:3')],
                                        gdf, report=report, today=TODAY)
        assert _by_id(out)['overlapping_polygons']['count'] == 3
        assert len(summary['stale']) == 1

    def test_exception_beyond_capped_sample(self):
        # 30 zero-area polygons: the sample list caps at 20, row 25 is outside it.
        flat = [Polygon([(i, 0), (i + 1, 0), (i + 2, 0)]) for i in range(30)]
        gdf = gpd.GeoDataFrame(geometry=flat)
        report = _report(gdf)
        f = _by_id(report['findings'])['slivers']
        assert f['count'] == 30 and 25 not in f['locations']
        out, summary = apply_exceptions(report['findings'], [_entry('slivers', 'row:25')], gdf,
                                        report=report, today=TODAY)
        assert _by_id(out)['slivers']['count'] == 29
        assert summary['applied'] == 1

    def test_line_dangles_and_pseudo_nodes(self):
        gdf = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)]),
                                         LineString([(5, 5), (6, 6)])])
        report = _report(gdf)
        found = _by_id(report['findings'])
        assert found['line_dangles']['count'] == 4
        assert found['pseudo_nodes']['count'] == 1
        entries = [_entry('line_dangles', 'row:2'), _entry('pseudo_nodes', 'row:0')]
        out, _ = apply_exceptions(report['findings'], entries, gdf, report=report, today=TODAY)
        assert _by_id(out)['line_dangles']['count'] == 2
        assert 'pseudo_nodes' not in _by_id(out)

    def test_other_per_feature_checks(self):
        cw = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])
        dup_v = LineString([(10, 10), (10, 10), (11, 11)])
        selfx = LineString([(20, 20), (22, 22), (22, 20), (20, 22)])
        gdf = gpd.GeoDataFrame({'id': [1, 1, 2, 3, 4]},
                               geometry=[cw, cw, dup_v, selfx, Point(500, 0)], crs='EPSG:4326')
        report = _report(gdf)
        found = _by_id(report['findings'])
        for cid in ('winding_order', 'duplicate_geometries', 'duplicate_vertices',
                    'self_intersections', 'id_uniqueness', 'coordinate_range'):
            assert cid in found, cid
        entries = [
            _entry('winding_order', 'row:0'), _entry('winding_order', 'row:1'),
            _entry('duplicate_geometries', 'row:1'),
            _entry('duplicate_vertices', 'row:2'),
            _entry('self_intersections', 'row:3'),
            _entry('id_uniqueness', 'row:0'), _entry('id_uniqueness', 'row:1'),
            _entry('coordinate_range', 'row:4'),
        ]
        out, summary = apply_exceptions(report['findings'], entries, gdf, report=report, today=TODAY)
        remaining = _by_id(out)
        for cid in ('winding_order', 'duplicate_geometries', 'duplicate_vertices',
                    'self_intersections', 'id_uniqueness', 'coordinate_range'):
            assert cid not in remaining, cid
        assert summary['stale'] == []

    def test_duplicate_geometry_first_occurrence_is_stale(self):
        gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), box(0, 0, 1, 1)])
        report = _report(gdf)
        out, summary = apply_exceptions(report['findings'], [_entry('duplicate_geometries', 'row:0')],
                                        gdf, report=report, today=TODAY)
        assert _by_id(out)['duplicate_geometries']['count'] == 1
        assert summary['stale'][0]['stale_reason'] == 'feature is no longer flagged by this check'

    def test_expired_and_stale_housekeeping(self, polys):
        report = _report(polys)
        entries = [
            _entry('invalid_geometries', 'row:2', expires='2026-01-01'),
            _entry('invalid_geometries', 'row:0'),               # not flagged
            _entry('winding_order', 'row:0'),                    # no finding at all
            _entry('slivers', 'geom:0000000000000000'),          # not in data
        ]
        out, summary = apply_exceptions(report['findings'], entries, polys, report=report, today=TODAY)
        found = _by_id(out)
        assert found['invalid_geometries']['count'] == 2  # expired entry ignored
        assert found['exception_expired']['severity'] == 'warning'
        assert found['exception_expired']['count'] == 1
        assert found['exception_stale']['severity'] == 'info'
        assert found['exception_stale']['count'] == 3
        reasons = sorted(s['stale_reason'] for s in summary['stale'])
        assert reasons == ['check reported no finding', 'feature is no longer flagged by this check',
                           'feature not found in data']
        assert [s['index'] for s in summary['expired']] == [0]

    def test_housekeeping_severity_configurable(self, polys):
        config = default_config()
        config.severities['exception_stale'] = 'off'
        config.severities['exception_expired'] = 'error'
        report = _report(polys, config)
        entries = [_entry('winding_order', 'row:0'),
                   _entry('slivers', 'row:2', expires='2020-01-01')]
        out, _ = apply_exceptions(report['findings'], entries, polys, report=report,
                                  config=config, today=TODAY)
        found = _by_id(out)
        assert 'exception_stale' not in found
        assert found['exception_expired']['severity'] == 'error'

    def test_location_fallback_for_contract_findings(self, polys):
        findings = [{'check_id': 'contract.required.name', 'severity': 'error',
                     'message': '2 rows missing', 'count': 2, 'fingerprint': 'c', 'locations': [1, 3]}]
        out, summary = apply_exceptions(findings, [_entry('contract.required.name', 'row:3')],
                                        polys, today=TODAY)
        assert out[0]['count'] == 1 and out[0]['locations'] == [1]
        out, summary = apply_exceptions(findings, [_entry('contract.required.name', 'row:0')],
                                        polys, today=TODAY)
        assert out[0]['count'] == 2 and len(summary['stale']) == 1

    def test_reordered_data_still_matches(self, polys):
        entries = [_entry('invalid_geometries', geometry_keys(polys)[2])]
        shuffled = polys.iloc[[4, 3, 2, 1, 0]].reset_index(drop=True)
        report = _report(shuffled)
        out, summary = apply_exceptions(report['findings'], entries, shuffled,
                                        report=report, today=TODAY)
        f = _by_id(out)['invalid_geometries']
        assert f['count'] == 1 and summary['applied'] == 1

    def test_empty_gdf(self):
        gdf = gpd.GeoDataFrame(geometry=[])
        out, summary = apply_exceptions([], [_entry('slivers', 'row:0')], gdf, today=TODAY)
        assert len(summary['stale']) == 1
        assert _by_id(out)['exception_stale']['count'] == 1

    def test_sampled_data_does_not_report_missing_as_stale(self, polys):
        sample = polys.iloc[[0, 1]].copy()
        sample.attrs['geolint_original_rows'] = [0, 1]
        report = _report(sample)
        out, summary = apply_exceptions(report['findings'], [_entry('invalid_geometries', 'row:2')],
                                        sample, report=report, today=TODAY)
        assert summary['stale'] == [] and summary['not_in_sample'] == 1

    def test_apply_to_report(self, polys, tmp_path):
        report = _report(polys)
        doc = empty_exceptions()
        add_entry(doc, _entry('invalid_geometries', 'row:2'))
        path = save_exceptions(tmp_path / 'e.json', doc)
        summary = apply_exceptions_to_report(report, polys, path, default_config(), today=TODAY)
        assert summary['file'] == str(path)
        assert report['exceptions'] is summary
        assert report['findings_summary']['total'] == len(report['findings'])


class TestPaths:
    def test_explicit_path_wins(self, tmp_path):
        assert resolve_exceptions_path(tmp_path / 'x.json') == tmp_path / 'x.json'

    def test_default_in_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert resolve_exceptions_path() is None
        assert resolve_exceptions_path(for_write=True) == tmp_path / DEFAULT_EXCEPTIONS_FILE
        (tmp_path / DEFAULT_EXCEPTIONS_FILE).write_text('{"exceptions": []}')
        assert resolve_exceptions_path() == tmp_path / DEFAULT_EXCEPTIONS_FILE

    def test_config_table(self, tmp_path):
        cfg = tmp_path / 'geolint.toml'
        cfg.write_text('[exceptions]\nfile = "qa/exc.json"\nid_column = "pid"\n')
        config = load_config(cfg)
        settings = exceptions_settings(config)
        assert settings['id_column'] == 'pid'
        assert settings['file'] == tmp_path / 'qa' / 'exc.json'
        assert resolve_exceptions_path(None, config, for_write=True) == tmp_path / 'qa' / 'exc.json'

    def test_no_config_source(self):
        assert exceptions_settings(Config()) == {'file': None, 'id_column': None}
        assert exceptions_settings(None) == {'file': None, 'id_column': None}

"""
CLI tests for geometry quality checks (validate) and repairs (fix flags).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

REPO_ROOT = Path(__file__).resolve().parents[2]

SPIKE_POLY = Polygon([(0, 0), (10, 0), (10, 10), (5.2, 10), (5.1, 40), (5, 10), (0, 10)])
HOLEY = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)],
                [[(10, 10), (10.5, 10), (10.5, 10.5), (10, 10.5)]])
MULTI = MultiPolygon([box(200, 0, 300, 100), box(400, 400, 400.5, 400.5)])


def _env():
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    return env


def _run(*args, cwd=None):
    return subprocess.run([sys.executable, '-m', 'geolint.cli.main', *map(str, args)],
                          capture_output=True, text=True, env=_env(), cwd=cwd)


def _write(path, geoms, crs='EPSG:3857'):
    gpd.GeoDataFrame({'id': range(len(geoms))}, geometry=geoms, crs=crs).to_file(path)
    return path


def _json(proc):
    return json.loads(proc.stdout[proc.stdout.index('{'):])


class TestValidate:
    def test_clean_file_has_no_quality_findings(self, tmp_path):
        path = _write(tmp_path / 'clean.gpkg',
                      [box(0, 0, 1, 1), box(0, 0, 4, 2), LineString([(0, 0), (1, 1), (2, 2)])])
        proc = _run('validate', path, '--json', '--strict')
        report = _json(proc)
        gq = report['checks']['geometry_quality']
        assert all(v['count'] == 0 for v in gq.values())
        assert not [f for f in report['findings'] if f['check_id'] in gq]

    def test_spike_is_reported_and_gates_strict(self, tmp_path):
        path = _write(tmp_path / 'spike.gpkg', [box(0, 0, 1, 1), SPIKE_POLY])
        proc = _run('validate', path, '--json')
        assert proc.returncode == 0  # no config and no --strict: report only
        report = _json(proc)
        assert report['checks']['geometry_quality']['spikes']['sample_indices'] == [1]

        strict = _run('validate', path, '--json', '--strict')
        assert strict.returncode == 1

    def test_config_severity_and_thresholds(self, tmp_path):
        path = _write(tmp_path / 'spike.gpkg', [SPIKE_POLY])
        cfg = tmp_path / 'geolint.toml'
        cfg.write_text('[severity]\nspikes = "error"\n')
        proc = _run('validate', path, '--json', '--config', cfg)
        assert proc.returncode == 1
        findings = _json(proc)['findings']
        spike = [f for f in findings if f['check_id'] == 'spikes'][0]
        assert spike['severity'] == 'error'
        assert spike['locations'] == [0]

        cfg.write_text('[severity]\nspikes = "error"\n[thresholds]\nspike_angle_deg = 0.1\n')
        proc = _run('validate', path, '--json', '--config', cfg)
        assert proc.returncode == 0, proc.stdout
        assert not [f for f in _json(proc)['findings'] if f['check_id'] == 'spikes']

    def test_sarif_and_error_layer_include_quality_findings(self, tmp_path):
        path = _write(tmp_path / 'spike.gpkg', [box(100, 100, 101, 101), SPIKE_POLY])
        sarif = tmp_path / 'out.sarif'
        layer = tmp_path / 'errors.geojson'
        proc = _run('validate', path, '--sarif', sarif, '--error-layer', layer)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        rules = {r['ruleId'] for r in json.loads(sarif.read_text())['runs'][0]['results']}
        assert 'spikes' in rules
        errs = gpd.read_file(layer)
        assert len(errs) == 1
        assert 'spikes' in errs.iloc[0]['geolint_checks']


class TestFix:
    def test_help_lists_flags(self):
        proc = _run('fix', '--help')
        for flag in ('--precision', '--force-2d', '--remove-spikes',
                     '--remove-small-holes', '--remove-tiny-parts'):
            assert flag in proc.stdout

    def test_all_quality_fixes(self, tmp_path):
        src = _write(tmp_path / 'in.gpkg',
                     [SPIKE_POLY, HOLEY, MULTI, Point(1.23456, 2.34567, 9.0)])
        out = tmp_path / 'out.gpkg'
        proc = _run('fix', src, '-o', out, '--json', '--remove-spikes',
                    '--remove-small-holes', '1', '--remove-tiny-parts', '1',
                    '--force-2d', '--precision', '0.01')
        assert proc.returncode == 0, proc.stdout + proc.stderr
        ops = {o['operation']: o for o in _json(proc)['geometry_processing']['operations']}
        assert ops['remove_spikes']['geometries_changed'] == 1
        assert ops['remove_small_holes']['holes_removed'] == 1
        assert ops['remove_tiny_parts']['parts_removed'] == 1
        assert ops['force_2d']['geometries_changed'] == 1
        assert ops['precision']['grid_size'] == 0.01
        assert ops['precision']['geometries_changed'] >= 1

        result = gpd.read_file(out)
        assert len(result) == 4
        assert not result.geometry.has_z.any()
        assert len(result.geometry.iloc[1].interiors) == 0
        assert len(result.geometry.iloc[2].geoms) == 1
        assert result.geometry.iloc[3].x == pytest.approx(1.23)

        check = _run('validate', out, '--json')
        gq = _json(check)['checks']['geometry_quality']
        for cid in ('spikes', 'small_holes', 'tiny_parts', 'z_values'):
            assert gq[cid]['count'] == 0, cid

    def test_precision_collapse_respects_remove_empty(self, tmp_path):
        src = _write(tmp_path / 'in.gpkg', [box(0, 0, 10, 0.001), box(0, 0, 1, 1)])
        out = tmp_path / 'out.gpkg'
        proc = _run('fix', src, '-o', out, '--json', '--precision', '0.1')
        assert proc.returncode == 0, proc.stdout + proc.stderr
        report = _json(proc)['geometry_processing']
        assert report['final_count'] == 1
        assert any(o['operation'] == 'remove_collapsed' for o in report['operations'])

    def test_invalid_precision_fails(self, tmp_path):
        src = _write(tmp_path / 'in.gpkg', [box(0, 0, 1, 1)])
        proc = _run('fix', src, '-o', tmp_path / 'out.gpkg', '--precision', '0')
        assert proc.returncode == 1
        assert 'Fix failed' in proc.stdout

    def test_without_quality_flags_operations_unchanged(self, tmp_path):
        src = _write(tmp_path / 'in.gpkg', [SPIKE_POLY])
        proc = _run('fix', src, '-o', tmp_path / 'out.gpkg', '--json')
        assert proc.returncode == 0
        names = [o['operation'] for o in _json(proc)['geometry_processing']['operations']]
        assert names == ['fix_invalid', 'remove_empty']

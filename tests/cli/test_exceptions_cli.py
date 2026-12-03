"""CLI tests for `geolint exceptions ...` and validate --exceptions/--workers/--sample."""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

REPO_ROOT = Path(__file__).resolve().parents[2]
BOWTIE = Polygon([(5, 5), (6, 6), (6, 5), (5, 6)])


def _env():
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    return env


def run(cwd, *args):
    return subprocess.run(
        [sys.executable, '-m', 'geolint.cli.main', *map(str, args)],
        capture_output=True, text=True, cwd=str(cwd), env=_env(), timeout=300,
    )


def _findings(proc):
    data = json.loads(proc.stdout)
    return {f['check_id']: f for f in data['findings']}, data


@pytest.fixture
def workdir(tmp_path):
    gdf = gpd.GeoDataFrame(
        {'pid': [10, 11, 12, 13]},
        geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3), BOWTIE, box(20, 20, 21, 21)],
        crs='EPSG:3857',
    )
    gdf.to_file(tmp_path / 'd.gpkg')
    (tmp_path / 'geolint.toml').write_text('[severity]\nslivers = "info"\n')
    return tmp_path


def _exc_file(workdir):
    return json.loads((workdir / '.geolint-exceptions.json').read_text())


class TestAddListRemove:
    def test_add_by_row_uses_geometry_hash(self, workdir):
        p = run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
                '--feature', '2', '--reason', 'known bowtie', '--author', 'dana',
                '--expires', '2099-01-01')
        assert p.returncode == 0, p.stdout + p.stderr
        e = _exc_file(workdir)['exceptions'][0]
        assert e['feature'].startswith('geom:')
        assert e['author'] == 'dana' and e['expires'] == '2099-01-01' and e['created']

    def test_add_by_id_column_is_remembered(self, workdir):
        assert run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '12',
                   '--id-column', 'pid', '--reason', 'r').returncode == 0
        doc = _exc_file(workdir)
        assert doc['id_column'] == 'pid'
        assert doc['exceptions'][0]['feature'] == 'id:pid=12'
        # Later adds pick the id column up from the file; row 0 -> id 10.
        assert run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'overlapping_polygons',
                   '--feature', '0', '--reason', 'r').returncode == 0
        assert _exc_file(workdir)['exceptions'][1]['feature'] == 'id:pid=10'

    def test_add_id_column_from_config(self, workdir):
        (workdir / 'geolint.toml').write_text(
            '[exceptions]\nid_column = "pid"\nfile = "qa/exc.json"\n')
        p = run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '2',
                '--reason', 'r')
        assert p.returncode == 0, p.stdout
        doc = json.loads((workdir / 'qa' / 'exc.json').read_text())
        assert doc['exceptions'][0]['feature'] == 'id:pid=12'

    def test_add_updates_existing(self, workdir):
        for reason in ('first', 'second'):
            run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '2',
                '--reason', reason)
        doc = _exc_file(workdir)
        assert len(doc['exceptions']) == 1 and doc['exceptions'][0]['reason'] == 'second'

    @pytest.mark.parametrize('args,msg', [
        (['--check', 'nope', '--feature', '1', '--reason', 'r'], 'unknown check id'),
        (['--check', 'coverage_gaps', '--feature', '1', '--reason', 'r'], 'per dataset'),
        (['--check', 'slivers', '--feature', '99', '--reason', 'r'], 'out of range'),
        (['--check', 'slivers', '--feature', '1', '--reason', '  '], 'must not be empty'),
        (['--check', 'slivers', '--feature', '1', '--reason', 'r', '--expires', 'soon'],
         'invalid date'),
        (['--check', 'slivers', '--feature', 'x', '--reason', 'r'], 'cannot resolve'),
    ])
    def test_add_errors(self, workdir, args, msg):
        p = run(workdir, 'exceptions', 'add', 'd.gpkg', *args)
        assert p.returncode == 1
        assert msg in p.stdout
        assert not (workdir / '.geolint-exceptions.json').exists()

    def test_add_past_expiry_warns(self, workdir):
        p = run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '2',
                '--reason', 'r', '--expires', '2000-01-01')
        assert p.returncode == 0 and 'already in the past' in p.stdout

    def test_add_contract_check_allowed(self, workdir):
        p = run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'contract.required.name',
                '--feature', '1', '--reason', 'r')
        assert p.returncode == 0, p.stdout

    def test_list_and_json(self, workdir):
        assert 'No exceptions' in run(workdir, 'exceptions', 'list').stdout
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '2',
            '--reason', 'flat', '--expires', '2000-01-01')
        out = run(workdir, 'exceptions', 'list').stdout
        assert 'slivers' in out and 'expired' in out and 'flat' in out
        data = json.loads(run(workdir, 'exceptions', 'list', '--json').stdout)
        assert data['exceptions'][0]['status'] == 'expired'
        assert data['exceptions'][0]['index'] == 0

    def test_custom_file(self, workdir):
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '2',
            '--reason', 'r', '--file', 'other.json')
        assert (workdir / 'other.json').exists()
        assert 'slivers' in run(workdir, 'exceptions', 'list', '--file', 'other.json').stdout

    def test_remove_variants(self, workdir):
        for f in ('0', '1', '2'):
            run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
                '--feature', f, '--reason', 'r')
        key0 = _exc_file(workdir)['exceptions'][0]['feature']
        assert run(workdir, 'exceptions', 'remove', '--check', 'invalid_geometries',
                   '--feature', key0).returncode == 0
        assert run(workdir, 'exceptions', 'remove', '--feature', '1').returncode == 1  # needs --data
        assert run(workdir, 'exceptions', 'remove', '--feature', '1',
                   '--data', 'd.gpkg').returncode == 0
        assert run(workdir, 'exceptions', 'remove', '--index', '5').returncode == 1
        assert run(workdir, 'exceptions', 'remove', '--index', '0').returncode == 0
        assert _exc_file(workdir)['exceptions'] == []
        assert run(workdir, 'exceptions', 'remove', '--check', 'slivers').returncode == 1
        assert run(workdir, 'exceptions', 'remove').returncode == 1

    def test_remove_missing_file(self, workdir):
        assert run(workdir, 'exceptions', 'remove', '--index', '0').returncode == 1

    def test_group_without_subcommand(self, workdir):
        assert run(workdir, 'exceptions').returncode == 1


class TestValidateWithExceptions:
    def test_exception_clears_error_and_exit_code(self, workdir):
        before = run(workdir, 'validate', 'd.gpkg', '--json')
        assert before.returncode == 1  # invalid geometry is an error under the config
        assert 'invalid_geometries' in _findings(before)[0]
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
            '--feature', '2', '--reason', 'r')
        after = run(workdir, 'validate', 'd.gpkg', '--json')
        assert after.returncode == 0, after.stdout
        found, data = _findings(after)
        assert 'invalid_geometries' not in found
        assert data['exceptions']['applied'] == 1
        assert data['findings_summary']['error'] == 0

    def test_text_output_and_housekeeping(self, workdir):
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'winding_order', '--feature', '3',
            '--reason', 'r')
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
            '--feature', '2', '--reason', 'r', '--expires', '2000-01-01')
        p = run(workdir, 'validate', 'd.gpkg')
        assert 'Exceptions (' in p.stdout
        assert 'exception_expired' in p.stdout and 'exception_stale' in p.stdout
        assert p.returncode == 1  # expired exception no longer hides the error
        strict = run(workdir, 'validate', 'd.gpkg', '--strict')
        assert strict.returncode == 1

    def test_explicit_missing_file_fails(self, workdir):
        p = run(workdir, 'validate', 'd.gpkg', '--exceptions', 'missing.json')
        assert p.returncode == 1 and 'exceptions file not found' in p.stdout

    def test_corrupt_file_fails(self, workdir):
        (workdir / '.geolint-exceptions.json').write_text('{broken')
        p = run(workdir, 'validate', 'd.gpkg')
        assert p.returncode == 1 and 'not valid JSON' in p.stdout

    def test_exceptions_then_baseline(self, workdir):
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
            '--feature', '2', '--reason', 'r')
        assert run(workdir, 'validate', 'd.gpkg', '--write-baseline', 'b.json').returncode == 0
        fps = json.loads((workdir / 'b.json').read_text())['fingerprints']
        assert 'invalid_geometries' not in fps and 'overlapping_polygons' in fps
        assert run(workdir, 'validate', 'd.gpkg', '--baseline', 'b.json',
                   '--strict').returncode == 0

    def test_sarif_reflects_exceptions(self, workdir):
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
            '--feature', '2', '--reason', 'r')
        run(workdir, 'validate', 'd.gpkg', '--sarif', 'out.sarif')
        sarif = json.loads((workdir / 'out.sarif').read_text())
        rules = {r['ruleId'] for r in sarif['runs'][0]['results']}
        assert 'invalid_geometries' not in rules

    def test_no_exceptions_file_output_unchanged(self, workdir):
        found, data = _findings(run(workdir, 'validate', 'd.gpkg', '--json'))
        assert 'exceptions' not in data


class TestPrune:
    def test_prune_stale_and_expired(self, workdir):
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'invalid_geometries',
            '--feature', '2', '--reason', 'keep')
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'winding_order',
            '--feature', '3', '--reason', 'stale')
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers',
            '--feature', '2', '--reason', 'old', '--expires', '2000-01-01')
        dry = run(workdir, 'exceptions', 'prune', 'd.gpkg', '--dry-run')
        assert dry.returncode == 0 and 'Would remove' in dry.stdout
        assert len(_exc_file(workdir)['exceptions']) == 3
        p = run(workdir, 'exceptions', 'prune', 'd.gpkg')
        assert p.returncode == 0
        reasons = [e['reason'] for e in _exc_file(workdir)['exceptions']]
        assert reasons == ['keep', 'old']
        p = run(workdir, 'exceptions', 'prune', 'd.gpkg', '--expired')
        assert [e['reason'] for e in _exc_file(workdir)['exceptions']] == ['keep']
        assert 'No stale' in run(workdir, 'exceptions', 'prune', 'd.gpkg').stdout

    def test_prune_errors(self, workdir):
        assert run(workdir, 'exceptions', 'prune', 'd.gpkg').returncode == 1  # no file
        run(workdir, 'exceptions', 'add', 'd.gpkg', '--check', 'slivers', '--feature', '2',
            '--reason', 'r')
        assert run(workdir, 'exceptions', 'prune', 'missing.gpkg').returncode == 1


class TestWorkersAndSample:
    def test_validate_workers_same_output(self, workdir):
        a = json.loads(run(workdir, 'validate', 'd.gpkg', '--json').stdout)
        b = json.loads(run(workdir, 'validate', 'd.gpkg', '--json', '--workers', '2').stdout)
        assert a['checks'] == b['checks'] and a['findings'] == b['findings']
        assert b['validation']['workers'] == 2

    @pytest.mark.parametrize('flag', [['--workers', '0'], ['--sample', '0']])
    def test_invalid_values(self, workdir, flag):
        p = run(workdir, 'validate', 'd.gpkg', *flag)
        assert p.returncode == 1 and 'must be >= 1' in p.stdout

    def test_sample_reported(self, workdir):
        p = run(workdir, 'validate', 'd.gpkg', '--sample', '2')
        assert 'SAMPLED RESULTS: checks ran on 2 of 4 features' in p.stdout
        data = json.loads(run(workdir, 'validate', 'd.gpkg', '--sample', '2', '--json').stdout)
        assert data['validation']['sample']['sampled'] is True
        assert data['validation']['sampled_feature_count'] == 2
        assert data['file_info']['feature_count'] == 4
        assert any('SAMPLED' in w for w in data['warnings'])

    def test_batch_workers(self, tmp_path):
        inputs = []
        for i in range(3):
            p = tmp_path / f'in{i}.geojson'
            gpd.GeoDataFrame({'i': [i]}, geometry=[box(i, 0, i + 1, 1)],
                             crs='EPSG:4326').to_file(p)
            inputs.append(p.name)
        serial = run(tmp_path, 'batch', *inputs, '-o', 'out1', '--report', 'r1.json')
        par = run(tmp_path, 'batch', *inputs, '-o', 'out2', '--report', 'r2.json',
                  '--workers', '3')
        assert serial.returncode == 0 and par.returncode == 0, par.stdout
        assert sorted(x.name for x in (tmp_path / 'out1').iterdir()) == \
            sorted(x.name for x in (tmp_path / 'out2').iterdir())
        r1 = json.loads((tmp_path / 'r1.json').read_text())
        r2 = json.loads((tmp_path / 'r2.json').read_text())
        names1 = [r['file_info']['file_name'] for r in r1['individual_reports']]
        names2 = [r['file_info']['file_name'] for r in r2['individual_reports']]
        assert names1 == names2 == ['in0.geojson', 'in1.geojson', 'in2.geojson']

    def test_batch_missing_input(self, tmp_path):
        p = run(tmp_path, 'batch', 'nope.geojson', '-o', 'out', '--workers', '2')
        assert p.returncode == 1 and 'input not found' in p.stdout
        assert run(tmp_path, 'batch', 'nope.geojson', '-o', 'out',
                   '--workers', '0').returncode == 1

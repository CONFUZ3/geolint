"""CLI tests for `geolint metadata check|generate` and `geolint tiles`."""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

REPO_ROOT = Path(__file__).resolve().parents[2]


def run(*args, cwd=None):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run([sys.executable, '-m', 'geolint.cli.main', *map(str, args)],
                          capture_output=True, text=True, env=env, cwd=cwd)


@pytest.fixture
def dataset(tmp_path):
    gdf = gpd.GeoDataFrame({'id': [1, 2], 'name': ['a', 'b']},
                           geometry=[box(10, 40, 11, 41), Point(12, 42)], crs='EPSG:4326')
    path = tmp_path / 'data.gpkg'
    gdf.to_file(path)
    return path


@pytest.fixture
def tile_files(tmp_path):
    gdf = gpd.GeoDataFrame({'v': [1]}, geometry=[box(11, 41, 14, 44)], crs='EPSG:4326')
    pm, mb = tmp_path / 't.pmtiles', tmp_path / 't.mbtiles'
    gdf.to_file(pm, driver='PMTiles', MINZOOM=0, MAXZOOM=4)
    gdf.to_file(mb, driver='MBTiles', MINZOOM=0, MAXZOOM=4)
    return pm, mb


class TestMetadataGenerateAndCheck:
    @pytest.mark.parametrize('standard', ['iso19139', 'fgdc'])
    def test_generate_then_check(self, tmp_path, dataset, standard):
        out = tmp_path / f'{standard}.xml'
        res = run('metadata', 'generate', dataset, '-o', out, '--standard', standard,
                  '--title', 'My data', '--abstract', 'About it', '--contact-email', 'me@example.org')
        assert res.returncode == 0, res.stdout + res.stderr
        assert out.exists() and 'My data' in out.read_text()

        res = run('metadata', 'check', out, '--dataset', dataset, '--json')
        assert res.returncode == 0, res.stdout
        report = json.loads(res.stdout)
        assert report['standard'] == standard
        assert report['valid'] is True
        assert report['findings'] and all(f['severity'] == 'warning' for f in report['findings'])
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'

        # Placeholders are warnings: --strict turns them into a failing exit code.
        assert run('metadata', 'check', out, '--strict').returncode == 1

    def test_generate_to_stdout(self, dataset):
        res = run('metadata', 'generate', dataset)
        assert res.returncode == 0
        assert res.stdout.startswith('<?xml')

    def test_check_text_output_and_sarif(self, tmp_path, dataset):
        out = tmp_path / 'm.xml'
        run('metadata', 'generate', dataset, '-o', out)
        text = out.read_text()
        out.write_text(text.replace('<gco:Date>', '<gco:Date>99', 1))  # break the metadata date
        sarif = tmp_path / 'out' / 'm.sarif'
        res = run('metadata', 'check', out, '--sarif', sarif)
        assert res.returncode == 1
        assert 'FAIL iso19115.metadata_date (error)' in res.stdout
        assert 'INVALID' in res.stdout
        log = json.loads(sarif.read_text())
        levels = {r['ruleId']: r['level'] for r in log['runs'][0]['results']}
        assert levels['metadata.iso19115.metadata_date'] == 'error'
        assert levels['metadata.iso19115.abstract'] == 'warning'

    def test_dataset_mismatch_fails(self, tmp_path, dataset):
        out = tmp_path / 'm.xml'
        run('metadata', 'generate', dataset, '-o', out)
        far = tmp_path / 'far.gpkg'
        gpd.GeoDataFrame({'id': [1]}, geometry=[Point(100, -30)], crs='EPSG:4326').to_file(far)
        res = run('metadata', 'check', out, '--dataset', far, '--json')
        assert res.returncode == 1
        report = json.loads(res.stdout)
        assert report['checks']['consistency.bbox_extent']['status'] == 'fail'

    def test_config_can_silence_check(self, tmp_path, dataset):
        out = tmp_path / 'm.xml'
        run('metadata', 'generate', dataset, '-o', out)
        far = tmp_path / 'far.gpkg'
        gpd.GeoDataFrame({'id': [1, 2]}, geometry=[Point(100, -30), Point(101, -31)],
                         crs='EPSG:4326').to_file(far)
        cfg = tmp_path / 'geolint.toml'
        cfg.write_text('[severity]\n"metadata.consistency.bbox_extent" = "off"\n')
        res = run('metadata', 'check', out, '--dataset', far, '--config', cfg)
        assert res.returncode == 0, res.stdout

    def test_stac_item(self, tmp_path):
        item = {
            'type': 'Feature', 'stac_version': '1.0.0', 'id': 'x',
            'geometry': {'type': 'Point', 'coordinates': [1, 2]}, 'bbox': [1, 2, 1, 2],
            'properties': {'datetime': '2024-01-01T00:00:00Z'},
            'links': [], 'assets': {'a': {'href': 'a.tif'}},
        }
        p = tmp_path / 'item.json'
        p.write_text(json.dumps(item))
        res = run('metadata', 'check', p, '--json')
        assert res.returncode == 0, res.stdout
        assert json.loads(res.stdout)['standard'] == 'stac-item'
        item['bbox'] = [0, 0, 5, 5]
        p.write_text(json.dumps(item))
        assert run('metadata', 'check', p).returncode == 1

    def test_missing_inputs(self, tmp_path, dataset):
        assert run('metadata', 'check', tmp_path / 'nope.xml').returncode == 1
        meta = tmp_path / 'm.xml'
        meta.write_text('<metadata/>')
        assert run('metadata', 'check', meta, '--dataset', tmp_path / 'nope.gpkg').returncode == 1
        assert run('metadata', 'generate', tmp_path / 'nope.gpkg').returncode == 1

    def test_unrecognized_metadata(self, tmp_path):
        p = tmp_path / 'x.xml'
        p.write_text('<root/>')
        res = run('metadata', 'check', p)
        assert res.returncode == 1
        assert 'metadata.parse' in res.stdout

    def test_subcommand_required(self):
        assert run('metadata').returncode != 0


class TestTilesCli:
    def test_valid_archives(self, tile_files):
        for path in tile_files:
            res = run('tiles', path, '--json')
            assert res.returncode == 0, res.stdout
            report = json.loads(res.stdout)
            assert report['valid'] is True
            assert report['findings'] == []

    def test_text_output(self, tile_files):
        res = run('tiles', tile_files[0])
        assert res.returncode == 0
        assert 'PASS pmtiles.header' in res.stdout and 'Result: valid' in res.stdout

    def test_corrupt_pmtiles(self, tmp_path, tile_files):
        raw = bytearray(tile_files[0].read_bytes())
        raw[99] = 42  # tile type
        struct.pack_into('<Q', raw, 64, 10 ** 9)  # data length beyond file
        bad = tmp_path / 'bad.pmtiles'
        bad.write_bytes(bytes(raw))
        sarif = tmp_path / 'tiles.sarif'
        res = run('tiles', bad, '--json', '--sarif', sarif)
        assert res.returncode == 1
        report = json.loads(res.stdout)
        failed = {f['check_id'] for f in report['findings']}
        assert {'tiles.pmtiles.tile_type', 'tiles.pmtiles.sections'} <= failed
        assert json.loads(sarif.read_text())['runs'][0]['results']

    def test_mbtiles_warning_only_and_strict(self, tmp_path, tile_files):
        import shutil
        import sqlite3
        p = tmp_path / 'w.mbtiles'
        shutil.copy(tile_files[1], p)
        con = sqlite3.connect(str(p))
        con.execute("UPDATE metadata SET value = '0,0,9' WHERE name = 'center'")
        con.commit()
        con.close()
        assert run('tiles', p).returncode == 0
        assert run('tiles', p, '--strict').returncode == 1

    def test_not_a_tile_file(self, tmp_path):
        p = tmp_path / 'x.pmtiles'
        p.write_bytes(b'garbage')
        assert run('tiles', p).returncode == 1
        assert run('tiles', tmp_path / 'missing.mbtiles').returncode == 1

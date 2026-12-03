"""
CLI tests for the topology repair flags on `geolint fix`
(--snap, --snap-to/--snap-to-tolerance, --fix-dangles, --clean-coverage,
--max-gap-area, --coverage-simplify).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import pytest

from geolint.core.checks import (
    check_coverage_gaps,
    check_line_dangles,
    check_overlapping_polygons,
)
from tests.core.test_repair import (
    jittered_grid,
    line_network,
    overlap_gap_coverage,
    t_layout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_fix(*args):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run(
        [sys.executable, '-m', 'geolint.cli.main', 'fix', *map(str, args)],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=env,
    )


def write(gdf, path):
    gdf.to_file(path, driver='GPKG')
    return path


def ops_of(result):
    payload = json.loads(result.stdout)
    return payload['geometry_processing']['operations']


def find_op(ops, name):
    matches = [op for op in ops if op['operation'] == name]
    assert len(matches) == 1, ops
    return matches[0]


def assert_clean(path):
    out = gpd.read_file(path)
    assert check_overlapping_polygons(out)['overlap_pair_count'] == 0
    assert check_coverage_gaps(out)['gap_count'] == 0
    return out


class TestRepairFlags:
    def test_clean_coverage_json(self, tmp_path):
        src = write(overlap_gap_coverage(), tmp_path / 'cov.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--clean-coverage', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        ops = ops_of(r)
        op = find_op(ops, 'clean_coverage')
        assert op['overlaps_found'] == 2
        assert op['gaps_filled'] == 1
        assert op['features_removed'] == 0
        out = assert_clean(dst)
        assert list(out['name']) == list('ABCD')
        payload = json.loads(r.stdout)
        assert payload['geometry_processing']['final_count'] == 4

    def test_max_gap_area(self, tmp_path):
        src = write(overlap_gap_coverage(), tmp_path / 'cov.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--clean-coverage', '--max-gap-area', '0.01', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        op = find_op(ops_of(r), 'clean_coverage')
        assert op['gaps_skipped_too_large'] == 1
        assert op['max_gap_area'] == 0.01
        out = gpd.read_file(dst)
        assert check_coverage_gaps(out)['gap_count'] == 1
        assert check_overlapping_polygons(out)['overlap_pair_count'] == 0

    def test_snap(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--snap', '0.01', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        op = find_op(ops_of(r), 'snap_vertices')
        assert op['features_changed'] == 3
        assert_clean(dst)

    def test_snap_to(self, tmp_path):
        ref = gpd.GeoDataFrame(
            {'rid': [1]}, geometry=[gpd.GeoSeries.from_wkt(['POLYGON ((-1 0, 0 0, 0 2, -1 2, -1 0))'])[0]],
            crs='EPSG:3857',
        )
        grid = jittered_grid()
        grid.loc[0, 'geometry'] = gpd.GeoSeries.from_wkt(
            ['POLYGON ((0.004 0, 1 0, 1.003 0.997, 0.002 1, 0.004 0))']
        )[0]
        src = write(grid, tmp_path / 'grid.gpkg')
        ref_path = write(ref, tmp_path / 'ref.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--snap-to', ref_path, '--snap-to-tolerance', '0.01', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        op = find_op(ops_of(r), 'snap_to_layer')
        assert op['vertices_snapped_to_vertices'] == 1
        assert op['vertices_snapped_to_edges'] == 1
        out = gpd.read_file(dst)
        assert out.geometry.iloc[0].bounds[0] == 0.0

    def test_snap_to_requires_tolerance(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--snap-to', src)
        assert r.returncode == 1
        assert '--snap-to requires --snap-to-tolerance' in r.stdout
        assert not (tmp_path / 'out.gpkg').exists()

    def test_tolerance_requires_snap_to(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--snap-to-tolerance', '1')
        assert r.returncode == 1
        assert '--snap-to-tolerance requires --snap-to' in r.stdout

    def test_max_gap_area_requires_clean(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--max-gap-area', '1')
        assert r.returncode == 1
        assert '--max-gap-area requires --clean-coverage' in r.stdout

    def test_snap_to_missing_reference(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--snap-to', tmp_path / 'nope.gpkg',
                    '--snap-to-tolerance', '1')
        assert r.returncode == 1
        assert 'reference not found' in r.stdout

    def test_snap_to_crs_mismatch(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        ref = write(jittered_grid().set_crs('EPSG:32631', allow_override=True), tmp_path / 'ref.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--snap-to', ref, '--snap-to-tolerance', '0.01')
        assert r.returncode == 1
        assert 'does not match the input CRS' in r.stdout

    def test_bad_tolerance(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--snap', '-1')
        assert r.returncode == 1
        assert 'positive' in r.stdout

    def test_fix_dangles(self, tmp_path):
        src = write(line_network(), tmp_path / 'roads.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--fix-dangles', '1.0', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        op = find_op(ops_of(r), 'fix_dangles')
        assert op['extended'] == 2
        assert op['trimmed'] == 1
        out = gpd.read_file(dst)
        assert check_line_dangles(out)['dangle_count'] == 6

    def test_coverage_simplify_vs_simplify(self, tmp_path):
        src = write(t_layout(), tmp_path / 't.gpkg')
        plain = tmp_path / 'plain.gpkg'
        r = run_fix(src, '-o', plain, '--simplify', '0.1')
        assert r.returncode == 0, r.stdout + r.stderr
        assert check_overlapping_polygons(gpd.read_file(plain))['overlap_pair_count'] > 0

        dst = tmp_path / 'cov.gpkg'
        r = run_fix(src, '-o', dst, '--coverage-simplify', '0.1', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        op = find_op(ops_of(r), 'coverage_simplify')
        assert op['vertices_reduced'] > 0
        assert op['input_coverage_valid'] is True
        assert_clean(dst)

    def test_operation_order(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--coverage-simplify', '0.001', '--clean-coverage',
                    '--fix-dangles', '0.5', '--snap', '0.01', '--snap-to', src,
                    '--snap-to-tolerance', '0.0001', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        names = [op['operation'] for op in ops_of(r)]
        repair_names = names[names.index('snap_to_layer'):]
        assert repair_names == [
            'snap_to_layer', 'snap_vertices', 'fix_dangles', 'clean_coverage', 'coverage_simplify',
        ]
        # Repairs run after the standard geometry pipeline.
        assert names.index('fix_invalid') < names.index('snap_to_layer')
        assert_clean(dst)

    def test_human_output_lists_repairs(self, tmp_path):
        src = write(overlap_gap_coverage(), tmp_path / 'cov.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--clean-coverage')
        assert r.returncode == 0, r.stdout + r.stderr
        assert "'operation': 'clean_coverage'" in r.stdout
        assert 'Features written: 4' in r.stdout

    def test_removed_feature_reported(self, tmp_path):
        g = overlap_gap_coverage()
        g = gpd.GeoDataFrame(
            {'id': [1, 2, 3, 4, 5], 'name': list('ABCD') + ['dup']},
            geometry=list(g.geometry) + [g.geometry.iloc[2]], crs=g.crs,
        )
        src = write(g, tmp_path / 'dup.gpkg')
        dst = tmp_path / 'out.gpkg'
        r = run_fix(src, '-o', dst, '--clean-coverage', '--json')
        assert r.returncode == 0, r.stdout + r.stderr
        payload = json.loads(r.stdout)
        op = find_op(payload['geometry_processing']['operations'], 'clean_coverage')
        assert op['features_removed'] == 1
        assert op['removed_indices'] == [4]
        assert payload['geometry_processing']['final_count'] == 4
        assert len(gpd.read_file(dst)) == 4

    def test_no_repair_flags_unchanged_report(self, tmp_path):
        src = write(jittered_grid(), tmp_path / 'grid.gpkg')
        r = run_fix(src, '-o', tmp_path / 'out.gpkg', '--json')
        assert r.returncode == 0
        names = [op['operation'] for op in ops_of(r)]
        assert names == ['fix_invalid', 'remove_empty']

    @pytest.mark.parametrize('flag', ['--snap', '--snap-to', '--fix-dangles', '--clean-coverage',
                                      '--max-gap-area', '--coverage-simplify', '--snap-to-tolerance'])
    def test_help_lists_flag(self, flag):
        env = dict(os.environ)
        env['PYTHONPATH'] = str(REPO_ROOT)
        r = subprocess.run([sys.executable, '-m', 'geolint.cli.main', 'fix', '--help'],
                           capture_output=True, text=True, env=env)
        assert flag in r.stdout

"""Tests for parallel topology checks, batch validation and stratified sampling."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from geolint.core import checks, parallel
from geolint.core.checks import run_checks
from geolint.core.parallel import (
    effective_cap,
    parallel_line_dangles,
    parallel_overlapping_polygons,
    parallel_pseudo_nodes,
    validate_files,
)
from geolint.core.sampling import ORIGINAL_ROWS_ATTR, stratified_sample
from geolint.core.validation import run_validation


def _random_polys(seed, n=400, extent=100.0, clustered=False):
    rng = np.random.default_rng(seed)
    if clustered:
        xs = np.concatenate([rng.normal(20, 3, n // 2), rng.uniform(0, extent, n - n // 2)])
        ys = np.concatenate([rng.normal(70, 3, n // 2), rng.uniform(0, extent, n - n // 2)])
    else:
        xs, ys = rng.uniform(0, extent, n), rng.uniform(0, extent, n)
    geoms = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        w, h = rng.uniform(0.5, 8), rng.uniform(0.5, 8)
        g = box(x, y, x + w, y + h)
        if i % 17 == 0:
            g = g.buffer(rng.uniform(0.1, 2.0), quad_segs=4)
        if i % 23 == 0:
            g = MultiPolygon([g, box(x + 10, y, x + 11, y + 1)])
        geoms.append(g)
    # Touching-only neighbours (zero-area intersections) and exact duplicates.
    geoms += [box(200, 200, 201, 201), box(201, 200, 202, 201), box(200, 200, 201, 201)]
    # Non-polygon rows and null/empty rows must be ignored identically.
    geoms += [Point(5, 5), LineString([(0, 0), (50, 50)]), None, Polygon()]
    return gpd.GeoDataFrame({'v': range(len(geoms))}, geometry=geoms)


def _random_lines(seed, n=500):
    rng = np.random.default_rng(seed)
    xs, ys = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    geoms = []
    for x, y in zip(xs, ys):
        geoms.append(LineString([(x, y), (x + rng.uniform(-4, 4), y + rng.uniform(-4, 4))]))
    geoms.append(LineString([(0, 0), (1, 0), (1, 1), (0, 0)]))  # closed ring
    geoms.append(None)
    return gpd.GeoDataFrame(geometry=geoms)


class TestOverlapEquality:
    @pytest.mark.parametrize('seed', [0, 1, 2])
    @pytest.mark.parametrize('workers', [2, 3])
    def test_identical_to_serial_random(self, seed, workers):
        gdf = _random_polys(seed, clustered=bool(seed % 2))
        serial = checks.check_overlapping_polygons(gdf, force=True)
        par = parallel_overlapping_polygons(gdf, force=True, workers=workers, min_features=0)
        assert serial['overlap_pair_count'] > 0
        assert par == serial

    def test_non_range_index(self):
        gdf = _random_polys(5)
        gdf.index = gdf.index * 7 + 3
        serial = checks.check_overlapping_polygons(gdf, force=True)
        assert parallel_overlapping_polygons(gdf, workers=2, min_features=0) == serial

    def test_degenerate_extent(self):
        # All boxes share one x range: zero-width tile columns must still work.
        gdf = gpd.GeoDataFrame(geometry=[box(0, i, 1, i + 1.5) for i in range(30)])
        serial = checks.check_overlapping_polygons(gdf, force=True)
        assert parallel_overlapping_polygons(gdf, workers=4, min_features=0) == serial

    def test_empty_and_no_polygons(self):
        empty = gpd.GeoDataFrame(geometry=[])
        pts = gpd.GeoDataFrame(geometry=[Point(0, 0), None])
        for gdf in (empty, pts):
            assert (parallel_overlapping_polygons(gdf, workers=2, min_features=0)
                    == checks.check_overlapping_polygons(gdf))

    def test_invalid_geometry_falls_back_to_serial(self):
        bowtie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        gdf = gpd.GeoDataFrame(geometry=[bowtie, box(0, 0, 1, 1), box(0.5, 0.5, 3, 3)])
        with pytest.raises(Exception) as serial_exc:
            checks.check_overlapping_polygons(gdf, force=True)
        with pytest.raises(type(serial_exc.value)) as par_exc:
            parallel_overlapping_polygons(gdf, workers=2, min_features=0)
        assert str(par_exc.value) == str(serial_exc.value)

    def test_invalid_geometry_run_checks_error_dict_identical(self, monkeypatch):
        monkeypatch.setattr(parallel, 'PARALLEL_MIN_FEATURES', 0)
        bowtie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        gdf = gpd.GeoDataFrame(geometry=[bowtie, box(0, 0, 1, 1), box(0.5, 0.5, 3, 3)])
        serial = run_checks(gdf)
        assert 'error' in serial['topology']['overlapping_polygons']
        assert run_checks(gdf, workers=2) == serial

    def test_small_input_uses_serial(self, monkeypatch):
        gdf = _random_polys(0, n=50)
        called = []
        monkeypatch.setattr(parallel, '_run_pool', lambda *a, **k: called.append(1) or [])
        res = parallel_overlapping_polygons(gdf, workers=2)  # default min_features
        assert not called
        assert res == checks.check_overlapping_polygons(gdf, force=True)


class TestCaps:
    def test_effective_cap(self):
        assert effective_cap(20000, 1) == 20000
        assert effective_cap(20000, 4) == 80000
        assert effective_cap(20000, 64) == 200000
        assert effective_cap(20000, 0) == 20000

    def test_overlap_cap_raised_with_workers(self, monkeypatch):
        gdf = _random_polys(0, n=60)
        monkeypatch.setattr(checks, '_OVERLAP_FEATURE_CAP', 30)
        assert checks.check_overlapping_polygons(gdf)['skipped'] is True
        res = parallel_overlapping_polygons(gdf, workers=3, min_features=0)
        assert res['skipped'] is False
        assert res == checks.check_overlapping_polygons(gdf, force=True)
        # Beyond the raised cap it skips unless forced.
        monkeypatch.setattr(checks, '_OVERLAP_FEATURE_CAP', 10)
        assert parallel_overlapping_polygons(gdf, workers=3, min_features=0)['skipped'] is True
        assert parallel_overlapping_polygons(gdf, workers=3, force=True,
                                             min_features=0)['skipped'] is False

    def test_line_caps_raised_with_workers(self, monkeypatch):
        gdf = _random_lines(0, n=40)  # 41 line features (incl. a closed ring)
        monkeypatch.setattr(checks, '_LINE_FEATURE_CAP', 20)
        assert checks.check_pseudo_nodes(gdf)['skipped'] is True
        assert parallel_pseudo_nodes(gdf, workers=3)['skipped'] is False
        assert parallel_line_dangles(gdf, workers=3, min_features=0)['skipped'] is False
        monkeypatch.setattr(checks, '_LINE_FEATURE_CAP', 5)
        assert parallel_pseudo_nodes(gdf, workers=3)['skipped'] is True
        assert parallel_line_dangles(gdf, workers=3, min_features=0)['skipped'] is True
        assert parallel_line_dangles(gdf, workers=3, force=True,
                                     min_features=0)['skipped'] is False


class TestDangleEquality:
    @pytest.mark.parametrize('seed', [0, 1])
    @pytest.mark.parametrize('tolerance', [0.0, 0.5, 2.0])
    def test_identical_to_serial_random(self, seed, tolerance):
        gdf = _random_lines(seed)
        serial = checks.check_line_dangles(gdf, tolerance=tolerance, force=True)
        par = parallel_line_dangles(gdf, tolerance=tolerance, force=True, workers=3,
                                    min_features=0)
        assert par == serial

    def test_pseudo_nodes_unchanged(self):
        gdf = _random_lines(3)
        assert parallel_pseudo_nodes(gdf, workers=2) == checks.check_pseudo_nodes(gdf, force=True)


class TestRunChecksWorkers:
    def test_run_checks_identical(self, monkeypatch):
        monkeypatch.setattr(parallel, 'PARALLEL_MIN_FEATURES', 0)
        polys = _random_polys(7)
        lines = _random_lines(7)
        for gdf, kw in ((polys, {}), (lines, {'dangle_tolerance': 0.7})):
            assert run_checks(gdf, workers=2, **kw) == run_checks(gdf, **kw)

    def test_workers_is_keyword_only_default_1(self):
        import inspect
        p = inspect.signature(run_checks).parameters['workers']
        assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default == 1

    def test_run_validation_workers(self, tmp_path, monkeypatch):
        monkeypatch.setattr(parallel, 'PARALLEL_MIN_FEATURES', 0)
        path = tmp_path / 'p.gpkg'
        _random_polys(2).iloc[:-2].set_crs('EPSG:3857').to_file(path)
        r1, _ = run_validation(path)
        r2, _ = run_validation(path, workers=2)
        assert r1['checks'] == r2['checks']
        assert r2['validation']['workers'] == 2
        assert 'workers' not in r1['validation']


class TestValidateFiles:
    def test_order_and_equality(self, tmp_path):
        paths = []
        for i in range(3):
            p = tmp_path / f'f{i}.geojson'
            gpd.GeoDataFrame({'i': [i]}, geometry=[box(i, i, i + 1, i + 1)],
                             crs='EPSG:4326').to_file(p)
            paths.append(p)
        serial = validate_files(paths)
        par = validate_files(paths, workers=2)
        assert [r['file_name'] for r, _ in par] == ['f0.geojson', 'f1.geojson', 'f2.geojson']
        for (rs, gs), (rp, gp) in zip(serial, par):
            assert rs['checks'] == rp['checks']
            assert gs.equals(gp)

    def test_empty(self):
        assert validate_files([], workers=4) == []


class TestSampling:
    def test_sample_size_and_order(self):
        gdf = _random_polys(0, n=1000)
        sample, info = stratified_sample(gdf, 100)
        assert len(sample) == 100
        assert info['sampled'] is True and info['population'] == len(gdf)
        rows = sample.attrs[ORIGINAL_ROWS_ATTR]
        assert rows == sorted(rows) and len(set(rows)) == 100
        assert list(sample['v']) == [int(gdf['v'].iloc[r]) for r in rows]

    def test_reproducible_and_seeded(self):
        gdf = _random_polys(0, n=500)
        a, _ = stratified_sample(gdf, 50)
        b, _ = stratified_sample(gdf, 50)
        c, _ = stratified_sample(gdf, 50, seed=99)
        assert a.attrs[ORIGINAL_ROWS_ATTR] == b.attrs[ORIGINAL_ROWS_ATTR]
        assert a.attrs[ORIGINAL_ROWS_ATTR] != c.attrs[ORIGINAL_ROWS_ATTR]

    def test_spatially_stratified(self):
        # 90% of features in the left half; a stratified sample keeps that share.
        rng = np.random.default_rng(0)
        left = [Point(x, y) for x, y in zip(rng.uniform(0, 50, 900), rng.uniform(0, 100, 900))]
        right = [Point(x, y) for x, y in zip(rng.uniform(50, 100, 100), rng.uniform(0, 100, 100))]
        gdf = gpd.GeoDataFrame(geometry=left + right)
        sample, info = stratified_sample(gdf, 200)
        xs = sample.geometry.x
        assert 170 <= int((xs < 50).sum()) <= 190
        assert info['strata'] > 1

    def test_nulls_form_their_own_stratum(self):
        gdf = gpd.GeoDataFrame(geometry=[Point(i, i) for i in range(90)] + [None] * 10)
        sample, _ = stratified_sample(gdf, 50)
        assert int(sample.geometry.isna().sum()) == 5

    def test_sample_larger_than_population(self):
        gdf = _random_polys(0, n=20)
        out, info = stratified_sample(gdf, 10_000)
        assert out is gdf and info['sampled'] is False

    def test_all_null(self):
        gdf = gpd.GeoDataFrame(geometry=[None] * 10)
        sample, info = stratified_sample(gdf, 3)
        assert len(sample) == 3 and info['sampled']

    @pytest.mark.parametrize('n', [0, -1, None])
    def test_invalid_size(self, n):
        with pytest.raises(ValueError):
            stratified_sample(_random_polys(0, n=10), n)

    def test_run_validation_sample(self, tmp_path):
        path = tmp_path / 'p.gpkg'
        full = _random_polys(1, n=300).iloc[:-2].set_crs('EPSG:3857')
        full.to_file(path)
        report, gdf = run_validation(path, sample=50)
        assert len(gdf) == 50
        assert report['validation']['feature_count'] == len(full)
        assert report['validation']['sampled_feature_count'] == 50
        assert report['validation']['sample']['sampled'] is True
        assert report['geometry_validation']['total_features'] == 50
        assert any('SAMPLED' in w for w in report['warnings'])

    def test_run_validation_sample_noop_when_large(self, tmp_path):
        path = tmp_path / 'p.geojson'
        gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs='EPSG:4326').to_file(path)
        report, gdf = run_validation(path, sample=10)
        assert report['validation']['sample']['sampled'] is False
        assert not any('SAMPLED' in w for w in report['warnings'])

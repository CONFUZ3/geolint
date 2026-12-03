"""
Tests for geolint.core.geom_quality (per-feature geometry quality, precision, Z/M).
"""

import time
import warnings
import zipfile

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from geolint.core import geom_quality as gq
from geolint.core.checks import run_checks
from geolint.core.config import DEFAULT_SEVERITIES, Config, default_config, load_config
from geolint.core.error_layer import flagged_index_map
from geolint.core.findings import collect_findings
from geolint.core.validation import run_validation

# A square with a narrow needle (about 0.38 degrees) on its top edge.
SPIKE_POLY = Polygon([(0, 0), (10, 0), (10, 10), (5.2, 10), (5.1, 40), (5, 10), (0, 10)])
# Inward crack (notch) of the same shape.
NOTCH_POLY = Polygon([(0, 0), (10, 0), (10, 10), (5.05, 10), (5, 1), (4.95, 10), (0, 10)])
# A line that goes out to a far point and comes straight back next to itself.
SPIKE_LINE = LineString([(0, 0), (10, 0), (20, 0.05), (10, 0.1), (0, 0.1)])
# An overshoot / backtrack: sharp but the return arm is much shorter.
BACKTRACK_LINE = LineString([(0, 0), (10, 0), (8, 0.02)])
# A clear 5 degree turn.
SHARP_LINE = LineString([(0, 0), (10, 0), (0, 0.875)])

CLEAN = [box(0, 0, 1, 1), box(0, 0, 40, 2), LineString([(0, 0), (1, 1), (2, 2)])]


def _gdf(geoms, crs='EPSG:3857'):
    return gpd.GeoDataFrame({'id': range(len(geoms))}, geometry=list(geoms), crs=crs)


# ---------------------------------------------------------------------------
# Negatives
# ---------------------------------------------------------------------------

class TestCleanData:
    @pytest.mark.parametrize('crs', ['EPSG:3857', 'EPSG:4326', None])
    def test_clean_square_rectangle_line_have_no_findings(self, crs):
        res = gq.run_geometry_quality_checks(_gdf(CLEAN, crs=crs))
        assert set(res) == set(gq.CHECK_IDS)
        for cid, r in res.items():
            assert 'error' not in r, (cid, r)
            assert r['count'] == 0, (cid, r)
            assert r['sample_indices'] == []

    def test_clean_layer_produces_no_geometry_quality_findings(self):
        report = {'checks': run_checks(_gdf(CLEAN))}
        findings = collect_findings(report, default_config())
        assert not [f for f in findings if f['check_id'] in gq.CHECK_IDS]

    def test_polygon_with_normal_hole_is_clean(self):
        poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)],
                       [[(20, 20), (40, 20), (40, 40), (20, 40)]])
        res = gq.run_geometry_quality_checks(_gdf([poly]))
        assert all(r['count'] == 0 for r in res.values()), res

    def test_dense_circle_is_clean(self):
        res = gq.run_geometry_quality_checks(_gdf([Point(0, 0).buffer(1000, 64)]))
        for cid in ('spikes', 'sharp_angles', 'short_segments', 'self_touching_rings'):
            assert res[cid]['count'] == 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_gdf(self):
        res = gq.run_geometry_quality_checks(gpd.GeoDataFrame(geometry=[], crs='EPSG:4326'))
        for cid, r in res.items():
            assert 'error' not in r, (cid, r)
            assert r['count'] == 0

    def test_null_and_empty_geometries(self):
        gdf = _gdf([None, Polygon(), LineString(), SPIKE_POLY, Point()])
        res = gq.run_geometry_quality_checks(gdf)
        for cid, r in res.items():
            assert 'error' not in r, (cid, r)
        assert res['spikes']['sample_indices'] == [3]

    def test_points_only(self):
        res = gq.run_geometry_quality_checks(_gdf([Point(1, 2), Point(3, 4)]))
        assert all(r['count'] == 0 for r in res.values())

    def test_non_range_index_reports_positions(self):
        gdf = _gdf([CLEAN[0], SPIKE_POLY])
        gdf.index = [100, 7]
        res = gq.run_geometry_quality_checks(gdf)
        assert res['spikes']['sample_indices'] == [1]

    def test_geometry_collection_is_traversed(self):
        gc = GeometryCollection([Point(0, 0), SPIKE_POLY])
        res = gq.check_spikes(_gdf([gc]))
        assert res['count'] == 1

    def test_crs_kind(self):
        assert gq.crs_kind(_gdf(CLEAN, 'EPSG:4326')) == 'geographic'
        assert gq.crs_kind(_gdf(CLEAN, 'EPSG:3857')) == 'projected'
        assert gq.crs_kind(_gdf(CLEAN, None)) == 'assumed_geographic'
        assert gq.crs_kind(_gdf([box(0, 0, 5000, 5000)], None)) == 'assumed_projected'

    def test_sample_cap(self):
        res = gq.check_spikes(_gdf([SPIKE_POLY] * 120))
        assert res['count'] == 120
        assert len(res['sample_indices']) == 50
        assert len(res['samples']) <= 20

    def test_failing_check_is_isolated(self, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError('boom')
        monkeypatch.setattr(gq, 'check_spikes', boom)
        res = gq.run_geometry_quality_checks(_gdf(CLEAN))
        assert res['spikes'] == {'error': 'boom'}
        assert res['sharp_angles']['count'] == 0


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------

class TestSpikes:
    def test_polygon_spike(self):
        res = gq.check_spikes(_gdf([CLEAN[0], SPIKE_POLY]))
        assert res['count'] == 1
        assert res['sample_indices'] == [1]
        assert res['vertex_count'] == 1
        s = res['samples'][0]
        assert (s['x'], s['y']) == (5.1, 40.0)
        assert s['angle_deg'] < 1.0

    def test_inward_notch(self):
        assert gq.check_spikes(_gdf([NOTCH_POLY]))['count'] == 1

    def test_line_spike(self):
        res = gq.check_spikes(_gdf([SPIKE_LINE]))
        assert res['count'] == 1
        assert res['samples'][0]['x'] == 20.0

    def test_spike_in_hole_and_multipolygon(self):
        hole = [(20, 20), (30, 20), (30, 30), (25.2, 30), (25.1, 60.0), (25, 30), (20, 30)]
        poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)], [hole])
        mp = MultiPolygon([box(200, 200, 210, 210), SPIKE_POLY])
        res = gq.check_spikes(_gdf([poly, mp]))
        assert res['sample_indices'] == [0, 1]

    def test_backtrack_is_not_a_spike_but_is_sharp(self):
        gdf = _gdf([BACKTRACK_LINE])
        assert gq.check_spikes(gdf)['count'] == 0
        assert gq.check_sharp_angles(gdf)['count'] == 1

    def test_zero_width_spike(self):
        line = LineString([(0, 0), (5, 0), (5, 10), (5, 0), (10, 0)])
        assert gq.check_spikes(_gdf([line]))['count'] == 1

    def test_threshold_changes_result(self):
        assert gq.check_spikes(_gdf([SPIKE_POLY]), spike_angle_deg=0.1)['count'] == 0

    def test_duplicate_vertices_do_not_create_false_spikes(self):
        poly = Polygon([(0, 0), (1, 0), (1, 0), (1, 1), (0, 1), (0, 1)])
        res = gq.run_geometry_quality_checks(_gdf([poly]))
        assert res['spikes']['count'] == 0
        assert res['sharp_angles']['count'] == 0


class TestSharpAngles:
    def test_sharp_turn(self):
        res = gq.check_sharp_angles(_gdf([SHARP_LINE]))
        assert res['count'] == 1
        assert res['vertex_count'] == 1
        assert res['samples'][0]['angle_deg'] == pytest.approx(5.0, abs=0.01)

    def test_spikes_are_excluded(self):
        res = gq.check_sharp_angles(_gdf([SPIKE_POLY]))
        assert res['count'] == 0

    def test_threshold(self):
        assert gq.check_sharp_angles(_gdf([SHARP_LINE]), sharp_angle_deg=4.0)['count'] == 0

    def test_thin_triangle_polygon(self):
        tri = Polygon([(0, 0), (100, 0), (100, 5)])  # about 2.9 deg at the origin
        res = gq.check_sharp_angles(_gdf([tri]))
        assert res['count'] == 1

    def test_line_endpoints_have_no_angle(self):
        assert gq.check_sharp_angles(_gdf([LineString([(0, 0), (1, 0)])]))['count'] == 0


# ---------------------------------------------------------------------------
# Segments, parts, holes, rings
# ---------------------------------------------------------------------------

class TestShortSegments:
    def test_projected_auto_threshold(self):
        line = LineString([(0, 0), (1, 0), (1.0005, 0), (2, 0)])
        res = gq.check_short_segments(_gdf([line, CLEAN[2]]))
        assert res['count'] == 1
        assert res['sample_indices'] == [0]
        assert res['segment_count'] == 1
        assert res['min_segment_length'] == 1e-3
        assert res['min_observed_length'] == pytest.approx(0.0005)

    def test_geographic_auto_threshold(self):
        line = LineString([(10, 50), (10.00000005, 50), (11, 50)])
        ok = LineString([(10, 50), (10.000001, 50), (11, 50)])
        res = gq.check_short_segments(_gdf([line, ok], 'EPSG:4326'))
        assert res['min_segment_length'] == 1e-7
        assert res['sample_indices'] == [0]

    def test_zero_length_segments_are_ignored(self):
        line = LineString([(0, 0), (1, 0), (1, 0), (2, 0)])
        assert gq.check_short_segments(_gdf([line]))['count'] == 0

    def test_explicit_threshold_and_rings(self):
        poly = Polygon([(0, 0), (1, 0), (1, 0.5), (1, 1), (0, 1)])
        assert gq.check_short_segments(_gdf([poly]), min_segment_length=0.6)['count'] == 1
        assert gq.check_short_segments(_gdf([poly]), min_segment_length=0.4)['count'] == 0


class TestTinyParts:
    def test_ratio(self):
        mp = MultiPolygon([box(0, 0, 100, 100), box(200, 200, 200.5, 200.5)])
        res = gq.check_tiny_parts(_gdf([mp, box(0, 0, 1, 1)]))
        assert res['count'] == 1
        assert res['sample_indices'] == [0]
        assert res['part_count'] == 1

    def test_absolute_area(self):
        mp = MultiPolygon([box(0, 0, 10, 10), box(20, 20, 25, 25)])
        assert gq.check_tiny_parts(_gdf([mp]))['count'] == 0
        assert gq.check_tiny_parts(_gdf([mp]), min_part_area=30)['count'] == 1

    def test_lines(self):
        ml = MultiLineString([[(0, 0), (1000, 0)], [(0, 5), (0.5, 5)]])
        assert gq.check_tiny_parts(_gdf([ml]))['count'] == 1
        ml2 = MultiLineString([[(0, 0), (10, 0)], [(0, 5), (5, 5)]])
        assert gq.check_tiny_parts(_gdf([ml2]))['count'] == 0
        assert gq.check_tiny_parts(_gdf([ml2]), min_part_length=6)['count'] == 1

    def test_single_part_never_flagged(self):
        assert gq.check_tiny_parts(_gdf([box(0, 0, 1e-9, 1e-9)]), min_part_area=1)['count'] == 0


class TestSmallHoles:
    def test_auto_projected(self):
        poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)],
                       [[(10, 10), (10.5, 10), (10.5, 10.5), (10, 10.5)],
                        [(50, 50), (60, 50), (60, 60), (50, 60)]])
        res = gq.check_small_holes(_gdf([poly]))
        assert res['count'] == 1
        assert res['hole_count'] == 1
        assert res['min_hole_area'] == 1.0

    def test_explicit_threshold(self):
        poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)],
                       [[(50, 50), (60, 50), (60, 60), (50, 60)]])
        assert gq.check_small_holes(_gdf([poly]), min_hole_area=101)['count'] == 1
        assert gq.check_small_holes(_gdf([poly]), min_hole_area=99)['count'] == 0


class TestSelfTouchingRings:
    def test_esri_inverted_ring(self):
        esri = Polygon([(0, 0), (10, 0), (10, 10), (5, 10), (7, 5), (3, 5), (5, 10), (0, 10)])
        res = gq.check_self_touching_rings(_gdf([CLEAN[0], esri]))
        assert res['sample_indices'] == [1]
        assert res['ring_self_touch'] == 1
        assert res['ring_self_intersection_invalid'] == 1

    def test_hole_touching_shell(self):
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(0, 5), (5, 4), (5, 6)]])
        assert poly.is_valid
        res = gq.check_self_touching_rings(_gdf([poly]))
        assert res['count'] == 1
        assert res['hole_touches_shell'] == 1

    def test_hole_not_touching(self):
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(1, 5), (5, 4), (5, 6)]])
        assert gq.check_self_touching_rings(_gdf([poly]))['count'] == 0

    def test_lines_ignored(self):
        loop = LineString([(0, 0), (1, 0), (1, 1), (0, 0), (-1, 0)])
        assert gq.check_self_touching_rings(_gdf([loop]))['count'] == 0


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------

class TestPrecision:
    def test_decimal_places(self):
        vals = np.array([1.0, 0.1, 12.25, 1.1234567, 500000.1234, -3.5, np.nan, 1 / 3])
        out = gq.decimal_places(vals)
        assert out[:7].tolist() == [0, 1, 2, 7, 4, 1, 0]
        assert out[7] >= 15

    def test_geographic(self):
        gdf = _gdf([Point(10.1234567, 50.1), Point(10.12345678, 50.1)], 'EPSG:4326')
        res = gq.check_excess_precision(gdf)
        assert res['sample_indices'] == [1]
        assert res['max_observed_decimals'] == 8
        assert res['max_decimals'] == 7

    def test_projected(self):
        gdf = _gdf([Point(500000.1234, 1.5), Point(500000.12345, 1.5)])
        res = gq.check_excess_precision(gdf)
        assert res['sample_indices'] == [1]
        assert res['max_decimals'] == 4

    def test_reprojected_data_is_flagged(self):
        gdf = _gdf([box(10, 50, 10.1, 50.1)], 'EPSG:4326').to_crs('EPSG:3857')
        assert gq.check_excess_precision(gdf)['count'] == 1

    def test_custom_thresholds(self):
        gdf = _gdf([Point(500000.12345, 1.5)])
        assert gq.check_excess_precision(gdf, max_decimals_projected=5)['count'] == 0


# ---------------------------------------------------------------------------
# Z / M
# ---------------------------------------------------------------------------

class TestZValues:
    def test_all_2d_clean(self):
        res = gq.check_z_values(_gdf(CLEAN))
        assert res['count'] == 0
        assert res['features_3d'] == 0
        assert res['m_present'] is False

    def test_mixed_dimensions_flags_minority(self):
        gdf = _gdf([Point(0, 0, 1), Point(1, 1, 2), Point(2, 2)])
        res = gq.check_z_values(gdf)
        assert res['mixed_dimensions'] is True
        assert res['sample_indices'] == [2]

    def test_nan_z(self):
        gdf = _gdf([Point(0, 0, 1), Point(1, 1, float('nan'))])
        res = gq.check_z_values(gdf)
        assert res['nan_z_count'] == 1
        assert res['sample_indices'] == [1]

    def test_z_range(self):
        gdf = _gdf([LineString([(0, 0, 10), (1, 1, 20)]), LineString([(0, 0, 10), (1, 1, 9000)])])
        assert gq.check_z_values(gdf)['count'] == 0
        res = gq.check_z_values(gdf, z_min=-100, z_max=8848)
        assert res['sample_indices'] == [1]
        assert res['z_max_observed'] == 9000

    def test_all_zero_z_is_info(self):
        gdf = _gdf([Point(0, 0, 0), Point(1, 1, 0)])
        res = gq.check_z_values(gdf)
        assert res['count'] == 0
        assert res['all_zero_z'] is True
        findings = collect_findings({'checks': {'geometry_quality': {'z_values': res}}})
        assert [(f['severity'], f['fingerprint']) for f in findings] == [('info', 'z_values.all_zero')]

    def test_m_on_geometry(self):
        gdf = _gdf([shapely.from_wkt('LINESTRING M (0 0 1, 1 1 2)')])
        res = gq.check_z_values(gdf)
        assert res['m_present'] is True
        assert res['m_source'] == 'geometry'

    def test_m_from_source_metadata(self, tmp_path):
        from pyogrio.raw import write
        wkb = shapely.to_wkb(shapely.from_wkt('LINESTRING M (0 0 1, 1 1 2)'), flavor='iso')
        path = tmp_path / 'm.gpkg'
        write(str(path), np.array([wkb], dtype=object), geometry_type='Measured LineString',
              crs='EPSG:4326', fields=['a'], field_data=[np.array([1])], driver='GPKG')
        assert gq.detect_source_geometry_type(path) == 'Measured LineString'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            report, gdf = run_validation(path, config=default_config())
        zv = report['checks']['geometry_quality']['z_values']
        assert zv['m_present'] is True
        assert zv['m_source'] == 'source_metadata'
        fps = [f['fingerprint'] for f in report['findings']]
        assert 'z_values.m_present' in fps

    def test_m_from_zipped_shapefile(self, tmp_path):
        from pyogrio.raw import write
        wkb = shapely.to_wkb(shapely.from_wkt('LINESTRING M (0 0 1, 1 1 2)'), flavor='iso')
        shp = tmp_path / 'm.shp'
        write(str(shp), np.array([wkb], dtype=object), geometry_type='Measured LineString',
              crs='EPSG:4326', fields=['a'], field_data=[np.array([1])], driver='ESRI Shapefile')
        zpath = tmp_path / 'm.zip'
        with zipfile.ZipFile(zpath, 'w') as zf:
            for ext in ('shp', 'shx', 'dbf', 'prj'):
                zf.write(tmp_path / f'm.{ext}', f'm.{ext}')
        assert gq.detect_source_geometry_type(zpath) == 'Measured LineString'

    def test_detect_source_type_plain_and_missing(self, tmp_path):
        path = tmp_path / 'p.geojson'
        _gdf(CLEAN[:1], 'EPSG:4326').to_file(path)
        assert gq.detect_source_geometry_type(path) == 'Polygon'
        assert gq.detect_source_geometry_type(tmp_path / 'nope.gpkg') is None
        assert gq._is_measured_type('LineString M')
        assert gq._is_measured_type('Measured 3D Polygon')
        assert not gq._is_measured_type('Polygon')


# ---------------------------------------------------------------------------
# Integration: run_checks / config / findings / error layer
# ---------------------------------------------------------------------------

BAD = [
    SPIKE_POLY,                                                     # 0 spikes
    SHARP_LINE,                                                     # 1 sharp
    LineString([(0, 0), (1, 0), (1.0005, 0), (2, 0)]),              # 2 short segment
    MultiPolygon([box(0, 0, 100, 100), box(200, 200, 200.5, 200.5)]),  # 3 tiny part
    Polygon([(0, 0), (100, 0), (100, 100), (0, 100)],
            [[(10, 10), (10.5, 10), (10.5, 10.5), (10, 10.5)]]),    # 4 small hole
    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [[(0, 5), (5, 4), (5, 6)]]),  # 5 touching
    Point(1.123456, 2.0),                                           # 6 precision
]


class TestIntegration:
    def test_run_checks_has_group(self):
        res = run_checks(_gdf(BAD))
        assert set(res['geometry_quality']) == set(gq.CHECK_IDS)
        expected = {'spikes': [0], 'sharp_angles': [1], 'short_segments': [2],
                    'tiny_parts': [3], 'small_holes': [4], 'self_touching_rings': [5],
                    'excess_precision': [6]}
        for cid, idx in expected.items():
            assert res['geometry_quality'][cid]['sample_indices'] == idx, cid

    def test_run_checks_threshold_override(self):
        res = run_checks(_gdf(BAD), geometry_quality={'sharp_angle_deg': 1.0,
                                                      'unknown_key': 3})
        assert res['geometry_quality']['sharp_angles']['count'] == 0

    def test_default_severities(self):
        assert DEFAULT_SEVERITIES['spikes'] == 'warning'
        assert DEFAULT_SEVERITIES['sharp_angles'] == 'info'
        assert DEFAULT_SEVERITIES['short_segments'] == 'info'
        assert DEFAULT_SEVERITIES['tiny_parts'] == 'warning'
        assert DEFAULT_SEVERITIES['small_holes'] == 'info'
        assert DEFAULT_SEVERITIES['self_touching_rings'] == 'warning'
        assert DEFAULT_SEVERITIES['excess_precision'] == 'info'
        assert DEFAULT_SEVERITIES['z_values'] == 'warning'

    def test_findings_with_locations(self):
        report = {'checks': run_checks(_gdf(BAD))}
        findings = {f['check_id']: f for f in collect_findings(report, default_config())}
        assert findings['spikes']['severity'] == 'warning'
        assert findings['spikes']['locations'] == [0]
        assert findings['tiny_parts']['locations'] == [3]
        assert findings['self_touching_rings']['locations'] == [5]
        assert findings['excess_precision']['severity'] == 'info'
        assert findings['excess_precision']['locations'] == [6]

    def test_severity_off_and_override(self):
        cfg = Config(severities={**DEFAULT_SEVERITIES, 'spikes': 'off', 'small_holes': 'error'})
        findings = {f['check_id']: f for f in collect_findings({'checks': run_checks(_gdf(BAD))}, cfg)}
        assert 'spikes' not in findings
        assert findings['small_holes']['severity'] == 'error'

    def test_config_thresholds_threaded_through_run_validation(self, tmp_path):
        data = tmp_path / 'd.geojson'
        _gdf([SHARP_LINE, box(0, 0, 1, 1)], 'EPSG:4326').to_file(data)
        report, _ = run_validation(data, config=default_config())
        assert report['checks']['geometry_quality']['sharp_angles']['count'] == 1
        cfg_path = tmp_path / 'geolint.toml'
        cfg_path.write_text('[thresholds]\nsharp_angle_deg = 2.0\nmax_decimals_geographic = 3\n')
        report, _ = run_validation(data, config=load_config(cfg_path))
        gqr = report['checks']['geometry_quality']
        assert gqr['sharp_angles']['count'] == 0
        assert gqr['excess_precision']['max_decimals'] == 3

    def test_quality_options_from_config(self):
        cfg = Config(thresholds={'spike_angle_deg': 2.5, 'z_max': 100})
        opts = gq.quality_options_from_config(cfg)
        assert opts['spike_angle_deg'] == 2.5
        assert opts['z_max'] == 100
        assert opts['sharp_angle_deg'] == 10.0
        assert set(opts) == set(gq.DEFAULT_THRESHOLDS)

    def test_error_layer_marks_quality_checks(self):
        gdf = _gdf(BAD)
        flagged = flagged_index_map(gdf, {'checks': run_checks(gdf)})
        assert 'spikes' in flagged[0]
        assert 'tiny_parts' in flagged[3]

    def test_large_layer_is_fast(self):
        rng = np.random.default_rng(1)
        xs, ys = rng.uniform(0, 1e5, 20000), rng.uniform(0, 1e5, 20000)
        polys = shapely.buffer(shapely.points(xs, ys), 10, quad_segs=4)
        gdf = gpd.GeoDataFrame(geometry=polys, crs='EPSG:3857')
        start = time.time()
        res = gq.run_geometry_quality_checks(gdf)
        assert time.time() - start < 20
        assert res['spikes']['count'] == 0


# ---------------------------------------------------------------------------
# Repairs
# ---------------------------------------------------------------------------

class TestFixes:
    def test_remove_spikes_polygon_and_line(self):
        gdf = _gdf([SPIKE_POLY, SPIKE_LINE, CLEAN[0]])
        out, rep = gq.remove_spikes(gdf)
        assert rep['geometries_changed'] == 2
        assert rep['vertices_removed'] >= 2
        assert gq.check_spikes(out)['count'] == 0
        assert out.geometry.iloc[2].equals(CLEAN[0])
        assert out.geometry.iloc[0].is_valid
        assert out.geometry.iloc[0].area == pytest.approx(100.0)

    def test_remove_spikes_keeps_z(self):
        poly = Polygon([(x, y, 7.0) for x, y in SPIKE_POLY.exterior.coords])
        out, rep = gq.remove_spikes(_gdf([poly]))
        assert rep['geometries_changed'] == 1
        assert out.geometry.iloc[0].has_z

    def test_remove_spikes_noop(self):
        gdf = _gdf(CLEAN)
        out, rep = gq.remove_spikes(gdf)
        assert rep == {'geometries_changed': 0, 'vertices_removed': 0}

    def test_remove_small_holes(self):
        poly = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)],
                       [[(10, 10), (10.5, 10), (10.5, 10.5), (10, 10.5)],
                        [(50, 50), (60, 50), (60, 60), (50, 60)]])
        out, rep = gq.remove_small_holes(_gdf([poly, CLEAN[0]]), 1.0)
        assert rep == {'geometries_changed': 1, 'holes_removed': 1}
        assert len(out.geometry.iloc[0].interiors) == 1

    def test_remove_tiny_parts_keeps_largest(self):
        mp = MultiPolygon([box(0, 0, 100, 100), box(200, 200, 200.5, 200.5)])
        tiny_only = MultiPolygon([box(0, 0, 0.1, 0.1), box(5, 5, 5.2, 5.2)])
        out, rep = gq.remove_tiny_parts(_gdf([mp, tiny_only, CLEAN[0]]), 1.0)
        assert rep == {'geometries_changed': 2, 'parts_removed': 2}
        assert out.geometry.iloc[0].area == pytest.approx(10000)
        assert not out.geometry.iloc[1].is_empty
        assert out.geometry.iloc[1].area == pytest.approx(0.04)

    def test_force_2d(self):
        gdf = _gdf([Point(0, 0, 5), Point(1, 1), shapely.from_wkt('LINESTRING M (0 0 1, 1 1 2)'), None])
        out, rep = gq.force_2d(gdf)
        assert rep['geometries_changed'] == 2
        assert not shapely.has_z(np.asarray(out.geometry.values[:3])).any()
        assert not shapely.has_m(np.asarray(out.geometry.values[:3])).any()
        assert out.geometry.iloc[3] is None

    def test_snap_precision(self):
        gdf = _gdf([Point(1.23456, 2.34567), Point(1.0, 2.0)])
        out, rep = gq.snap_precision(gdf, 0.01)
        assert rep['geometries_changed'] == 1
        assert out.geometry.iloc[0].x == pytest.approx(1.23)
        assert gq.check_excess_precision(out, max_decimals_projected=2)['count'] == 0

    def test_snap_precision_collapse_and_validity(self):
        sliver = box(0, 0, 10, 0.001)
        out, rep = gq.snap_precision(_gdf([sliver, box(0, 0, 1, 1)]), 0.1)
        assert rep['geometries_collapsed'] == 1
        assert out.geometry.is_valid.all()

    def test_snap_precision_rejects_bad_grid(self):
        with pytest.raises(ValueError):
            gq.snap_precision(_gdf(CLEAN), 0)

    def test_apply_quality_fixes_pipeline(self):
        gdf = _gdf([SPIKE_POLY, box(0, 0, 10, 0.001), Point(1.23456, 2.0, 3.0)])
        out, ops = gq.apply_quality_fixes(gdf, precision=0.1, force_2d_values=True,
                                          remove_spike_vertices=True)
        names = [o['operation'] for o in ops]
        assert names == ['remove_spikes', 'force_2d', 'precision', 'remove_collapsed']
        assert len(out) == 2
        out2, ops2 = gq.apply_quality_fixes(gdf, precision=0.1, drop_empty=False)
        assert len(out2) == 3

    def test_apply_quality_fixes_noop(self):
        gdf = _gdf(CLEAN)
        out, ops = gq.apply_quality_fixes(gdf)
        assert ops == []
        assert out is gdf

    def test_fixes_on_empty_gdf(self):
        empty = gpd.GeoDataFrame(geometry=[], crs='EPSG:3857')
        for fn, args in ((gq.remove_spikes, ()), (gq.remove_small_holes, (1.0,)),
                         (gq.remove_tiny_parts, (1.0,)), (gq.force_2d, ()),
                         (gq.snap_precision, (0.1,))):
            out, rep = fn(empty, *args)
            assert len(out) == 0

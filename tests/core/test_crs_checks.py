"""
Tests for geolint.core.crs_checks: axis order, unit and extent diagnostics,
axis swapping, datum transformation selection and CRS details.
"""

import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from geolint.core.checks import run_checks
from geolint.core.config import DEFAULT_SEVERITIES, Config, default_config
from geolint.core.crs import get_crs_info
from geolint.core.crs_checks import (
    CRS_THRESHOLD_DEFAULTS,
    apply_transformer,
    area_of_use_bounds,
    check_axis_order_swapped,
    check_crs_extent_mismatch,
    check_crs_unit_mismatch,
    crs_details,
    horizontal_crs,
    inside_area_of_use,
    list_transformations,
    read_coordinate_epoch,
    resolve_transformation,
    run_crs_checks,
    swap_axes,
)
from geolint.core._landmask import is_land
from geolint.core.findings import collect_findings
from geolint.core.transform import reproject_dataset

CRS_IDS = ('axis_order_swapped', 'crs_unit_mismatch', 'crs_extent_mismatch')

# Real-world lon/lat points.
EUROPE = [(2.35, 48.85), (13.4, 52.5), (-3.7, 40.4), (12.5, 41.9), (4.9, 52.37),
          (16.37, 48.2), (21.0, 52.2), (18.07, 59.33), (10.75, 59.9), (-9.14, 38.7)]
US = [(-74.0, 40.7), (-118.2, 34.05), (-87.6, 41.9), (-95.4, 29.8), (-122.4, 37.8)]
# Interior Brazil: swapped, these land in the South Atlantic.
BRAZIL = [(-47.9, -15.8), (-43.9, -19.9), (-49.3, -16.7), (-51.2, -12.0),
          (-48.5, -10.2), (-44.3, -12.6), (-54.6, -20.4), (-56.1, -15.6),
          (-46.6, -14.0), (-50.0, -18.0), (-45.0, -17.0), (-52.0, -14.5)]
# Inside UTM zone 32N / EPSG:25832 (6E-12E).
GERMANY_W = [(6.5 + (i % 6), 47.6 + (i % 7) * 0.9) for i in range(20)]


def _points(pts, crs):
    return gpd.GeoDataFrame({'id': range(len(pts))}, geometry=[Point(p) for p in pts], crs=crs)


def _swapped(pts, crs):
    return _points([(y, x) for x, y in pts], crs)


def _crs_findings(gdf, config=None):
    report = {'checks': run_checks(gdf)}
    return [f for f in collect_findings(report, config) if f['check_id'] in CRS_IDS]


def _assert_clean(gdf):
    group = run_crs_checks(gdf)
    for key in CRS_IDS:
        assert 'error' not in group[key], group[key]
    assert not group['axis_order_swapped'].get('swapped')
    assert not group['crs_unit_mismatch'].get('mismatch')
    assert not group['crs_extent_mismatch'].get('outside_count')
    assert _crs_findings(gdf) == []


# ---------------------------------------------------------------------------
# Negatives: ordinary data must never trigger anything
# ---------------------------------------------------------------------------

class TestNoFalsePositives:

    def test_europe_lonlat(self):
        _assert_clean(_points(EUROPE, 4326))

    def test_europe_polygons_lonlat(self):
        gdf = gpd.GeoDataFrame(geometry=[box(x, y, x + 0.2, y + 0.1) for x, y in EUROPE], crs=4326)
        _assert_clean(gdf)

    def test_utm_dataset(self):
        gdf = _points([(500000 + i * 1000, 5300000 + i * 500) for i in range(20)], 32632)
        _assert_clean(gdf)

    def test_utm_reprojected_real_data(self):
        _assert_clean(_points(GERMANY_W, 4326).to_crs(25832))

    def test_eastern_germany_in_25832_within_margin(self):
        # EPSG:25832 is officially 6E-12E but is routinely used for all of Germany.
        _assert_clean(_points([(14.9, 51.0), (14.4, 53.4), (13.4, 52.5)], 4326).to_crs(25832))

    def test_small_dataset_near_null_island(self):
        _assert_clean(_points([(i, i) for i in range(5)], 4326))
        _assert_clean(gpd.GeoDataFrame(geometry=[box(0, 0, 0.01, 0.01)], crs=4326))
        _assert_clean(_points([(0.0, 0.0)], 4326))

    def test_small_projected_dataset_near_origin(self):
        _assert_clean(_points([(i, i) for i in range(5)], 3857))
        _assert_clean(_points([(1, 1)], 3857))

    def test_conftest_fixtures(self, sample_point_gdf, sample_polygon_gdf,
                               sample_line_gdf, sample_mixed_gdf):
        for gdf in (sample_point_gdf, sample_polygon_gdf, sample_line_gdf, sample_mixed_gdf):
            _assert_clean(gdf)

    def test_us_in_nad83_antimeridian_area(self):
        # NAD83's area of use crosses the antimeridian (west 167.65, east -40.73).
        _assert_clean(_points(US + [(-150, 61), (-170, 60), (172.5, 52.9)], 4269))

    def test_new_zealand_tm(self):
        _assert_clean(_points([(174.7, -36.8), (172.6, -43.5)], 4326).to_crs(2193))

    def test_state_plane_feet(self):
        ca = _points([(-122.3 + i * 0.05, 37.5 + i * 0.02) for i in range(10)], 4326)
        _assert_clean(ca.to_crs(2227))

    def test_compound_crs(self):
        gdf = _points([(10.75, 59.9), (10.4, 63.4)], 4326).to_crs(25832)
        _assert_clean(gdf.set_crs(5972, allow_override=True))

    def test_ocean_points_both_orientations(self):
        # Mid-Atlantic points that stay at sea when swapped.
        _assert_clean(_points([(-30 - i * 0.5, 40 + i * 0.3) for i in range(12)], 4326))


# ---------------------------------------------------------------------------
# Not-applicable handling
# ---------------------------------------------------------------------------

class TestNotApplicable:

    @pytest.mark.parametrize('func', [check_axis_order_swapped, check_crs_unit_mismatch,
                                      check_crs_extent_mismatch])
    def test_missing_crs(self, func):
        res = func(_points(EUROPE, None))
        assert res['applicable'] is False
        assert res['reason'] == 'no CRS'

    @pytest.mark.parametrize('func', [check_axis_order_swapped, check_crs_unit_mismatch,
                                      check_crs_extent_mismatch])
    def test_empty(self, func):
        res = func(gpd.GeoDataFrame(geometry=[], crs=4326))
        assert res['applicable'] is False

    @pytest.mark.parametrize('func', [check_axis_order_swapped, check_crs_unit_mismatch,
                                      check_crs_extent_mismatch])
    def test_only_null_and_empty_geometries(self, func):
        gdf = gpd.GeoDataFrame(geometry=[None, Point()], crs=4326)
        res = func(gdf)
        assert res['applicable'] is False

    def test_axis_check_skips_projected(self):
        res = check_axis_order_swapped(_points([(500000, 5300000)], 32632))
        assert res['applicable'] is False
        assert 'geographic' in res['reason']

    def test_run_crs_checks_missing_crs_no_findings(self):
        gdf = _points(EUROPE, None)
        group = run_crs_checks(gdf)
        assert all(group[k]['applicable'] is False for k in CRS_IDS)
        assert _crs_findings(gdf) == []


# ---------------------------------------------------------------------------
# Axis order
# ---------------------------------------------------------------------------

class TestAxisOrder:

    def test_impossible_latitudes(self):
        res = check_axis_order_swapped(_swapped(US, 4326))
        assert res['swapped'] is True
        assert res['confidence'] >= 0.95
        assert any('impossible' in e for e in res['evidence'])
        assert res['suggested_fix'] == 'geolint fix --swap-axes'
        assert res['sample_indices'] == list(range(5))

    def test_land_mask_evidence(self):
        res = check_axis_order_swapped(_swapped(BRAZIL, 4326))
        assert res['swapped'] is True
        assert res['land_fraction']['as_stored'] <= 0.1
        assert res['land_fraction']['swapped'] >= 0.9
        assert 0.7 <= res['confidence'] < 0.95

    def test_land_mask_needs_enough_points(self):
        # Five points carry less weight than the default threshold.
        res = check_axis_order_swapped(_swapped(BRAZIL[:5], 4326))
        assert res['swapped'] is False
        assert res['confidence'] > 0

    def test_area_of_use_evidence_regional_crs(self):
        res = check_axis_order_swapped(_swapped(EUROPE, 4258))  # ETRS89
        assert res['swapped'] is True
        assert res['area_of_use_fraction'] == {'as_stored': 0.0, 'swapped': 1.0}

    def test_min_confidence_threshold(self):
        res = check_axis_order_swapped(_swapped(BRAZIL, 4326), min_confidence=0.99)
        assert res['swapped'] is False
        assert res['sample_indices'] == []

    def test_lines_and_polygons(self):
        line = LineString([(-15.8, -47.9), (-19.9, -43.9), (-16.7, -49.3)])
        polys = [box(y, x, y + 0.1, x + 0.1) for x, y in BRAZIL]
        gdf = gpd.GeoDataFrame(geometry=[line] + polys, crs=4326)
        assert check_axis_order_swapped(gdf)['swapped'] is True

    def test_null_geometries_are_skipped(self):
        gdf = _swapped(US, 4326)
        gdf = gpd.GeoDataFrame(geometry=list(gdf.geometry) + [None, Point()], crs=4326)
        res = check_axis_order_swapped(gdf)
        assert res['swapped'] is True
        assert res['feature_count'] == 5

    def test_finding_is_error(self):
        findings = _crs_findings(_swapped(US, 4326))
        ax = [f for f in findings if f['check_id'] == 'axis_order_swapped']
        assert len(ax) == 1
        assert ax[0]['severity'] == 'error'
        assert '--swap-axes' in ax[0]['message']

    def test_extent_finding_names_cause(self):
        findings = _crs_findings(_swapped(US, 4326))
        em = [f for f in findings if f['check_id'] == 'crs_extent_mismatch']
        assert em and 'axis_order_swapped' in em[0]['message']

    def test_threshold_from_config(self):
        gdf = _swapped(BRAZIL, 4326)
        checks = run_checks(gdf, crs_thresholds={'axis_swap_min_confidence': 0.99})
        assert checks['crs']['axis_order_swapped']['swapped'] is False


# ---------------------------------------------------------------------------
# Unit mismatch
# ---------------------------------------------------------------------------

class TestUnitMismatch:

    def test_degrees_in_metre_crs(self):
        res = check_crs_unit_mismatch(_points(GERMANY_W, 25832))
        assert res['mismatch'] is True
        assert res['suspected_unit'] == 'degree'
        assert res['crs_unit'] == 'metre'
        assert res['confidence'] >= 0.85

    def test_degrees_in_world_mercator_via_land(self):
        res = check_crs_unit_mismatch(_points(EUROPE, 3857))
        assert res['mismatch'] is True
        assert res['suspected_unit'] == 'degree'

    def test_feet_in_metre_crs(self):
        gdf = _points(GERMANY_W, 4326).to_crs(25832)
        gdf.geometry = gdf.geometry.scale(1 / 0.3048, 1 / 0.3048, origin=(0, 0))
        res = check_crs_unit_mismatch(gdf)
        assert res['mismatch'] is True
        assert res['suspected_unit'] == 'foot'

    def test_metres_in_us_foot_crs(self):
        ca = _points([(-122.3 + i * 0.05, 37.5 + i * 0.02) for i in range(10)], 4326)
        wrong = ca.to_crs(26943).set_crs(2227, allow_override=True)  # metres labelled ftUS
        res = check_crs_unit_mismatch(wrong)
        assert res['mismatch'] is True
        assert res['suspected_unit'] == 'metre'
        assert res['crs_unit'] == 'US survey foot'

    def test_projected_coordinates_in_geographic_crs(self):
        res = check_crs_unit_mismatch(_points([(500000 + i, 5300000) for i in range(5)], 4326))
        assert res['mismatch'] is True
        assert 'projected' in res['suspected_unit']

    def test_finding_is_warning(self):
        findings = _crs_findings(_points(GERMANY_W, 25832))
        um = [f for f in findings if f['check_id'] == 'crs_unit_mismatch']
        assert len(um) == 1 and um[0]['severity'] == 'warning'


# ---------------------------------------------------------------------------
# Extent mismatch
# ---------------------------------------------------------------------------

class TestExtentMismatch:

    def test_wrong_prj_detected_with_suggestions(self):
        gdf = _points([(2600000 + i * 10, 1200000) for i in range(5)], 25832)  # LV95 values
        res = check_crs_extent_mismatch(gdf)
        assert res['outside_count'] == 5
        assert res['outside_fraction'] == 1.0
        assert res['area_of_use']['west'] == pytest.approx(6.0)
        assert all(s['epsg'] != 25832 for s in res['suggested_crs'])
        assert res['sample_indices'] == [0, 1, 2, 3, 4]

    def test_only_outliers_reported(self):
        pts = [(9.0, 50.0), (10.0, 51.0), (11.0, 52.0)]
        gdf = _points(pts, 4326).to_crs(25832)
        far = gpd.GeoDataFrame(geometry=[Point(-74.0, 40.7)], crs=4326).to_crs(25832)
        gdf = gpd.GeoDataFrame(geometry=list(gdf.geometry) + list(far.geometry), crs=25832)
        res = check_crs_extent_mismatch(gdf)
        assert res['outside_count'] == 1
        assert res['sample_indices'] == [3]

    def test_margin_threshold(self):
        gdf = _points([(14.9, 51.0)], 4326).to_crs(25832)
        assert check_crs_extent_mismatch(gdf)['outside_count'] == 0
        assert check_crs_extent_mismatch(gdf, margin_deg=0.5)['outside_count'] == 1
        checks = run_checks(gdf, crs_thresholds={'crs_extent_margin_deg': 0.5})
        assert checks['crs']['crs_extent_mismatch']['outside_count'] == 1

    def test_geographic_out_of_range(self):
        res = check_crs_extent_mismatch(_points([(10, 50), (500000, 5300000)], 4326))
        assert res['outside_count'] == 1
        assert res['sample_indices'] == [1]

    def test_findings_count_and_locations(self):
        gdf = _points([(2600000 + i * 10, 1200000) for i in range(3)], 25832)
        findings = _crs_findings(gdf)
        em = [f for f in findings if f['check_id'] == 'crs_extent_mismatch'][0]
        assert em['count'] == 3
        assert em['locations'] == [0, 1, 2]
        assert em['severity'] == 'warning'

    def test_severity_off(self):
        cfg = Config(severities={**DEFAULT_SEVERITIES, 'crs_extent_mismatch': 'off'})
        gdf = _points([(2600000, 1200000)], 25832)
        assert not [f for f in _crs_findings(gdf, cfg) if f['check_id'] == 'crs_extent_mismatch']


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------

class TestWiring:

    def test_default_severities(self):
        assert DEFAULT_SEVERITIES['axis_order_swapped'] == 'error'
        assert DEFAULT_SEVERITIES['crs_unit_mismatch'] == 'warning'
        assert DEFAULT_SEVERITIES['crs_extent_mismatch'] == 'warning'
        assert default_config().severity('axis_order_swapped') == 'error'

    def test_run_checks_has_crs_group(self, sample_point_gdf):
        checks = run_checks(sample_point_gdf)
        assert set(checks['crs']) == set(CRS_IDS)

    def test_safe_wrapper_isolates_errors(self, monkeypatch):
        import geolint.core.crs_checks as mod

        def boom(*a, **k):
            raise RuntimeError('boom')

        monkeypatch.setattr(mod, 'check_axis_order_swapped', boom)
        group = run_crs_checks(_points(EUROPE, 4326))
        assert group['axis_order_swapped'] == {'error': 'boom'}
        assert group['crs_extent_mismatch']['applicable'] is True

    def test_validation_threads_thresholds(self, tmp_path):
        from geolint.core.validation import run_validation

        path = tmp_path / 'b.gpkg'
        _swapped(BRAZIL, 4326).to_file(path)
        report, _ = run_validation(path, config=default_config())
        ids = [f['check_id'] for f in report['findings']]
        assert 'axis_order_swapped' in ids
        cfg = Config(severities=dict(DEFAULT_SEVERITIES),
                     thresholds={'axis_swap_min_confidence': 0.99})
        report, _ = run_validation(path, config=cfg)
        assert 'axis_order_swapped' not in [f['check_id'] for f in report['findings']]

    def test_threshold_defaults(self):
        assert set(CRS_THRESHOLD_DEFAULTS) == {
            'crs_extent_margin_deg', 'axis_swap_min_confidence', 'crs_unit_min_confidence'}

    def test_large_dataset_is_sampled(self):
        rng = np.random.default_rng(0)
        gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(rng.uniform(5, 15, 200_000), rng.uniform(45, 55, 200_000)),
            crs=4326)
        group = run_crs_checks(gdf)
        assert group['axis_order_swapped']['sampled_coordinates'] <= 20000
        assert not group['axis_order_swapped']['swapped']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TestHelpers:

    def test_land_mask(self):
        assert is_land([2.35, -47.9], [48.85, -15.8]).all()
        assert not is_land([-30.0, 0.0], [40.0, 0.0]).any()
        assert not is_land([np.nan, 10.0], [10.0, 95.0]).any()

    def test_inside_area_of_use_antimeridian(self):
        aou = (167.65, 14.92, -40.73, 86.45)
        res = inside_area_of_use([170, -100, 0], [50, 50, 50], aou)
        assert res.tolist() == [True, True, False]

    def test_horizontal_crs_of_compound(self):
        from pyproj import CRS
        assert horizontal_crs(CRS(5972)).is_projected
        assert area_of_use_bounds(CRS(5972)) is not None
        assert horizontal_crs(None) is None


# ---------------------------------------------------------------------------
# swap_axes
# ---------------------------------------------------------------------------

class TestSwapAxes:

    def test_swaps_and_preserves_z(self):
        gdf = gpd.GeoDataFrame(geometry=[Point(1, 2, 3), LineString([(1, 2, 5), (3, 4, 6)]), None,
                                         Polygon(), Point(7, 8)], crs=4326)
        out, rep = swap_axes(gdf)
        assert rep['swapped_features'] == 3
        assert out.geometry.iloc[0].coords[0] == (2.0, 1.0, 3.0)
        assert list(out.geometry.iloc[1].coords) == [(2.0, 1.0, 5.0), (4.0, 3.0, 6.0)]
        assert out.geometry.iloc[2] is None
        assert out.geometry.iloc[3].is_empty
        assert not out.geometry.iloc[4].has_z
        assert out.geometry.iloc[4].coords[0] == (8.0, 7.0)
        assert out.crs == gdf.crs
        # Original untouched.
        assert gdf.geometry.iloc[0].coords[0] == (1.0, 2.0, 3.0)

    def test_double_swap_is_identity(self):
        gdf = gpd.GeoDataFrame(geometry=[box(1, 2, 3, 5)], crs=4326)
        out, _ = swap_axes(swap_axes(gdf)[0])
        assert out.geometry.iloc[0].equals(gdf.geometry.iloc[0])

    def test_swap_clears_finding(self):
        gdf = _swapped(US, 4326)
        fixed, _ = swap_axes(gdf)
        _assert_clean(fixed)

    def test_empty(self):
        out, rep = swap_axes(gpd.GeoDataFrame(geometry=[], crs=4326))
        assert rep['swapped_features'] == 0 and out.empty


# ---------------------------------------------------------------------------
# Datum transformations
# ---------------------------------------------------------------------------

NAD27 = _points([(-100.0, 35.0), (-99.5, 35.5)], 4267)
BALLPARK_ONLY_CRS = '+proj=longlat +ellps=intl +no_defs'


class TestTransformations:

    def test_listing_structure(self):
        listing = list_transformations(NAD27.crs, 'EPSG:4326', gdf=NAD27)
        assert listing['source_crs'] == 'EPSG:4267'
        assert listing['area_of_interest'] == pytest.approx([-100.0, 35.0, -99.5, 35.5])
        entries = listing['transformations']
        assert entries
        assert [e['index'] for e in entries] == list(range(len(entries)))
        first = entries[0]
        for key in ('name', 'description', 'definition', 'accuracy_m', 'grids_available',
                    'is_ballpark', 'kind', 'selectable'):
            assert key in first
        assert first['selectable'] is True
        # Selectable entries come before unavailable ones.
        flags = [e['selectable'] for e in entries]
        assert flags == sorted(flags, reverse=True)
        json.dumps(listing)  # JSON-serialisable

    def test_conversion_is_exact(self):
        entries = list_transformations('EPSG:4326', 'EPSG:3857')['transformations']
        assert entries[0]['kind'] == 'conversion'
        assert entries[0]['accuracy_m'] == 0.0

    def test_ballpark_flagged(self):
        entries = list_transformations(BALLPARK_ONLY_CRS, 'EPSG:4326')['transformations']
        assert entries and all(e['is_ballpark'] for e in entries)

    def test_resolve_by_index_matches_listing(self):
        listing = list_transformations(NAD27.crs, 'EPSG:4326', gdf=NAD27)
        selectable = [e for e in listing['transformations'] if e['selectable']]
        idx = selectable[-1]['index']
        transformer, info = resolve_transformation(NAD27.crs, 'EPSG:4326',
                                                   transformation=str(idx), gdf=NAD27)
        assert info['description'] == selectable[-1]['description']
        assert info['selection'] == f'index {idx}'

    def test_resolve_out_of_range(self):
        with pytest.raises(ValueError, match='out of range'):
            resolve_transformation(NAD27.crs, 'EPSG:4326', transformation=999, gdf=NAD27)

    def test_resolve_unavailable_grid(self):
        listing = list_transformations(NAD27.crs, 'EPSG:4326', gdf=NAD27)
        missing = [e for e in listing['transformations'] if not e['selectable']]
        if not missing:
            pytest.skip('all grids installed in this environment')
        with pytest.raises(ValueError, match='grids'):
            resolve_transformation(NAD27.crs, 'EPSG:4326',
                                   transformation=missing[0]['index'], gdf=NAD27)

    def test_no_ballpark_refuses(self):
        with pytest.raises(ValueError, match='non-ballpark'):
            resolve_transformation(BALLPARK_ONLY_CRS, 'EPSG:4326', allow_ballpark=False)
        with pytest.raises(ValueError, match='ballpark'):
            resolve_transformation(BALLPARK_ONLY_CRS, 'EPSG:4326', transformation=0,
                                   allow_ballpark=False)

    def test_no_ballpark_picks_real_transformation(self):
        _, info = resolve_transformation(NAD27.crs, 'EPSG:4326', allow_ballpark=False, gdf=NAD27)
        assert info['is_ballpark'] is False
        assert info['accuracy_m'] is not None

    def test_pipeline_string(self):
        gdf = _points([(10.0, 50.0)], 4326)
        out, rep = reproject_dataset(
            gdf, 'EPSG:4326',
            transformation='+proj=pipeline +step +proj=affine +xoff=1 +yoff=2')
        assert rep['transformed'] is True
        assert rep['transformation_used']['selection'] == 'pipeline'
        assert out.geometry.iloc[0].coords[0] == pytest.approx((11.0, 52.0))

    def test_pipeline_from_listing_keeps_accuracy(self):
        listing = list_transformations(NAD27.crs, 'EPSG:4326', gdf=NAD27)
        entry = listing['transformations'][0]
        _, info = resolve_transformation(NAD27.crs, 'EPSG:4326',
                                         transformation=entry['definition'], gdf=NAD27)
        assert info['selection'] == 'pipeline'
        assert info['matched_index'] == 0
        assert info['accuracy_m'] == entry['accuracy_m']

    def test_invalid_pipeline(self):
        with pytest.raises(ValueError, match='invalid PROJ pipeline'):
            resolve_transformation('EPSG:4326', 'EPSG:3857', transformation='+proj=nonsense')

    def test_apply_transformer_with_z(self):
        gdf = gpd.GeoDataFrame(geometry=[Point(10, 50, 100), Point(11, 51), None], crs=4326)
        transformer, _ = resolve_transformation('EPSG:4326', 'EPSG:3857', transformation=0)
        out = apply_transformer(gdf, transformer, 'EPSG:3857')
        assert out.crs.to_epsg() == 3857
        assert out.geometry.iloc[0].has_z and out.geometry.iloc[0].z == pytest.approx(100)
        expected = gdf.to_crs(3857)
        assert out.geometry.iloc[1].distance(expected.geometry.iloc[1]) < 1e-6
        assert out.geometry.iloc[2] is None

    def test_apply_transformer_non_finite(self):
        gdf = _points([(10.0, 95.0)], 4326)
        transformer, _ = resolve_transformation('EPSG:4326', 'EPSG:3857', transformation=0)
        with pytest.raises(ValueError, match='non-finite'):
            apply_transformer(gdf, transformer, 'EPSG:3857')


class TestReprojectDataset:

    def test_backward_compatible_call(self, sample_point_gdf):
        out, rep = reproject_dataset(sample_point_gdf, 'EPSG:3857')
        assert rep['transformed'] is True
        assert out.crs.to_epsg() == 3857
        assert rep['transformation_used']['selection'] == 'PROJ default'
        assert rep['transformation_used']['kind'] == 'conversion'
        assert rep['transformation_accuracy_m'] == 0.0

    def test_default_reports_datum_shift(self):
        _, rep = reproject_dataset(NAD27, 'EPSG:4326')
        assert rep['transformed'] is True
        assert 'NAD27' in rep['transformation_used']['description']

    def test_by_index(self):
        out, rep = reproject_dataset(NAD27, 'EPSG:4326', transformation=0)
        assert rep['transformed'] is True
        assert rep['transformation_used']['selection'] == 'index 0'
        assert rep['transformation_accuracy_m'] == rep['transformation_used']['accuracy_m']
        assert out.crs.to_epsg() == 4326

    def test_no_ballpark_failure_is_reported(self):
        gdf = _points([(10.0, 50.0)], BALLPARK_ONLY_CRS)
        out, rep = reproject_dataset(gdf, 'EPSG:4326', allow_ballpark=False)
        assert rep['transformed'] is False
        assert 'ballpark' in rep['error']
        assert out is gdf


# ---------------------------------------------------------------------------
# CRS details
# ---------------------------------------------------------------------------

class TestCrsDetails:

    def test_wgs84_ensemble(self, sample_point_gdf):
        info = get_crs_info(sample_point_gdf)
        assert info['epsg'] == 4326  # existing keys unchanged
        assert info['is_compound'] is False
        assert info['vertical_crs'] is None
        assert info['datum_ensemble'] == 'World Geodetic System 1984 ensemble'
        assert info['datum_ensemble_accuracy_m'] == 2.0
        assert info['is_dynamic'] is False
        assert info['crs_warnings'] == []

    def test_dynamic_without_epoch_warns(self):
        info = get_crs_info(_points([(10, 50)], 9000))  # ITRF2014
        assert info['is_dynamic'] is True
        assert info['frame_reference_epoch'] == 2010
        assert info['coordinate_epoch'] is None
        assert info['crs_warnings'] and 'epoch' in info['crs_warnings'][0]

    def test_wgs84_realization_is_dynamic(self):
        details = crs_details('EPSG:9057')  # WGS 84 (G1762)
        assert details['is_dynamic'] is True

    def test_epoch_from_attrs_silences_warning(self):
        gdf = _points([(10, 50)], 9000)
        gdf.attrs['coordinate_epoch'] = 2021.5
        info = get_crs_info(gdf)
        assert info['coordinate_epoch'] == 2021.5
        assert info['crs_warnings'] == []

    def test_compound_vertical(self):
        info = get_crs_info(_points([(500000, 6600000)], 5972))
        assert info['is_compound'] is True
        assert info['horizontal_crs']['name'].endswith('UTM zone 32N')
        assert info['vertical_crs']['name'] == 'NN2000 height'
        assert info['vertical_crs']['epsg'] == 5941
        assert info['vertical_crs']['unit'] == 'metre'

    def test_no_crs_has_new_keys(self, sample_no_crs_gdf):
        info = get_crs_info(sample_no_crs_gdf)
        assert info['crs'] is None
        for key in ('is_compound', 'horizontal_crs', 'vertical_crs', 'is_dynamic',
                    'coordinate_epoch', 'crs_warnings'):
            assert key in info

    def test_read_coordinate_epoch_geoparquet(self, tmp_path):
        pq = pytest.importorskip('pyarrow.parquet')
        path = tmp_path / 'e.parquet'
        _points([(10, 50)], 9000).to_parquet(path)
        assert read_coordinate_epoch(path) is None
        table = pq.read_table(path)
        meta = dict(table.schema.metadata)
        geo = json.loads(meta[b'geo'])
        geo['columns'][geo['primary_column']]['epoch'] = 2019.5
        meta[b'geo'] = json.dumps(geo).encode()
        pq.write_table(table.replace_schema_metadata(meta), path)
        assert read_coordinate_epoch(path) == 2019.5
        assert read_coordinate_epoch(tmp_path / 'x.geojson') is None

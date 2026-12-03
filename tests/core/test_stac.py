"""Tests for structural STAC validation (geolint.core.stac)."""

import copy
import json
import sys
import types

import geopandas as gpd
from shapely.geometry import Point

from geolint.core.findings import collect_findings, exit_code
from geolint.core.metadata import check_metadata, detect_standard
from geolint.core.stac import (
    check_stac,
    check_stac_dict,
    declared_bbox,
    declared_epsg,
    detect_stac_type,
    parse_rfc3339,
)

ITEM = {
    'type': 'Feature',
    'stac_version': '1.0.0',
    'stac_extensions': ['https://stac-extensions.github.io/projection/v1.1.0/schema.json'],
    'id': 'scene-1',
    'geometry': {'type': 'Polygon', 'coordinates': [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
    'bbox': [0, 0, 10, 10],
    'properties': {'datetime': '2024-05-01T10:00:00Z', 'proj:epsg': 4326},
    'links': [{'rel': 'self', 'href': './item.json'},
              {'rel': 'collection', 'href': './collection.json'}],
    'assets': {'data': {'href': './data.gpkg', 'type': 'application/geopackage+sqlite3'}},
    'collection': 'my-collection',
}

COLLECTION = {
    'type': 'Collection',
    'stac_version': '1.0.0',
    'id': 'my-collection',
    'description': 'A collection',
    'license': 'CC-BY-4.0',
    'extent': {
        'spatial': {'bbox': [[-10, -10, 10, 10]]},
        'temporal': {'interval': [['2020-01-01T00:00:00Z', None]]},
    },
    'links': [{'rel': 'root', 'href': './catalog.json'}],
}

CATALOG = {
    'type': 'Catalog',
    'stac_version': '1.0.0',
    'id': 'root',
    'description': 'Root catalog',
    'links': [{'rel': 'child', 'href': './collection.json'}],
}


def item(**changes):
    d = copy.deepcopy(ITEM)
    for k, v in changes.items():
        if v is _DELETE:
            d.pop(k, None)
        else:
            d[k] = v
    return d


_DELETE = object()


def failing(report):
    return {cid for cid, r in report['checks'].items() if r['status'] in ('fail', 'error')}


class TestDetection:
    def test_detect_types(self):
        assert detect_stac_type(ITEM) == 'item'
        assert detect_stac_type(COLLECTION) == 'collection'
        assert detect_stac_type(CATALOG) == 'catalog'
        assert detect_stac_type({'type': 'Feature', 'geometry': None, 'properties': {}}) is None
        assert detect_stac_type({'type': 'FeatureCollection', 'stac_version': '1.0.0'}) is None
        assert detect_stac_type([1, 2]) is None
        legacy = {k: v for k, v in COLLECTION.items() if k != 'type'}
        assert detect_stac_type(legacy) == 'collection'

    def test_detect_from_file(self, tmp_path):
        for name, obj, expected in (('i.json', ITEM, 'stac-item'),
                                    ('c.json', COLLECTION, 'stac-collection'),
                                    ('cat.json', CATALOG, 'stac-catalog')):
            p = tmp_path / name
            p.write_text(json.dumps(obj))
            assert detect_standard(p) == expected

    def test_rfc3339(self):
        assert parse_rfc3339('2024-05-01T10:00:00Z')
        assert parse_rfc3339('2024-05-01T10:00:00.123456789+02:00')
        assert parse_rfc3339('2024-05-01') is None  # date only is not a date-time
        assert parse_rfc3339('2024-05-01T10:00:00') is None  # no timezone
        assert parse_rfc3339('2024-02-30T00:00:00Z') is None


class TestItem:
    def test_valid_item(self):
        report = check_stac_dict(ITEM)
        assert report['standard'] == 'stac-item'
        assert failing(report) == set(), report['checks']
        assert report['valid'] is True

    def test_missing_required_fields(self):
        report = check_stac_dict(item(id='', stac_version=_DELETE, links=_DELETE, assets=_DELETE),
                                 kind='item')
        assert {'stac.id', 'stac.stac_version', 'stac.links', 'stac.assets'} <= failing(report)
        assert report['valid'] is False

    def test_bad_stac_version(self):
        report = check_stac_dict(item(stac_version='1.0'))
        assert 'stac.stac_version' in failing(report)

    def test_invalid_geometry(self):
        report = check_stac_dict(item(geometry={'type': 'Polygon', 'coordinates': 'nope'}))
        assert 'stac.geometry' in failing(report)
        report = check_stac_dict(item(geometry={'type': 'Circle', 'coordinates': [0, 0]}))
        assert 'stac.geometry' in failing(report)
        bowtie = {'type': 'Polygon', 'coordinates': [[[0, 0], [10, 10], [10, 0], [0, 10], [0, 0]]]}
        report = check_stac_dict(item(geometry=bowtie))
        assert 'invalid' in report['checks']['stac.geometry']['message']

    def test_null_geometry_without_bbox(self):
        report = check_stac_dict(item(geometry=None, bbox=_DELETE))
        assert report['checks']['stac.geometry']['status'] == 'pass'
        assert report['checks']['stac.bbox']['status'] == 'pass'

    def test_geometry_requires_bbox(self):
        report = check_stac_dict(item(bbox=_DELETE))
        assert 'stac.bbox' in failing(report)

    def test_bbox_mismatch(self):
        report = check_stac_dict(item(bbox=[0, 0, 20, 10]))
        res = report['checks']['stac.bbox']
        assert res['status'] == 'fail' and res['sample'] == ['east']

    def test_bbox_tolerance(self):
        report = check_stac_dict(item(bbox=[0, 0, 10.001, 10]), tolerance=0.01)
        assert report['checks']['stac.bbox']['status'] == 'pass'

    def test_bbox_shape_and_ranges(self):
        assert 'stac.bbox' in failing(check_stac_dict(item(bbox=[0, 0, 10])))
        assert 'stac.bbox' in failing(check_stac_dict(item(bbox=[0, 10, 10, 0])))
        assert 'stac.bbox' in failing(check_stac_dict(item(bbox=[0, 0, 'a', 10])))
        three_d = check_stac_dict(item(bbox=[0, 0, 0, 10, 10, 100]))
        assert three_d['checks']['stac.bbox']['status'] == 'pass'
        bad_z = check_stac_dict(item(bbox=[0, 0, 100, 10, 10, 0]))
        assert 'stac.bbox' in failing(bad_z)

    def test_antimeridian_bbox(self):
        geom = {'type': 'MultiPolygon', 'coordinates': [
            [[[170, 0], [180, 0], [180, 10], [170, 10], [170, 0]]],
            [[[-180, 0], [-170, 0], [-170, 10], [-180, 10], [-180, 0]]]]}
        report = check_stac_dict(item(geometry=geom, bbox=[170, 0, -170, 10]))
        assert report['checks']['stac.bbox']['status'] == 'pass'

    def test_datetime_rules(self):
        props = {'datetime': None}
        assert 'stac.datetime' in failing(check_stac_dict(item(properties=props)))
        props = {'datetime': None, 'start_datetime': '2024-01-01T00:00:00Z',
                 'end_datetime': '2024-02-01T00:00:00Z'}
        assert check_stac_dict(item(properties=props))['checks']['stac.datetime']['status'] == 'pass'
        props = {'datetime': None, 'start_datetime': '2024-03-01T00:00:00Z',
                 'end_datetime': '2024-02-01T00:00:00Z'}
        assert 'stac.datetime' in failing(check_stac_dict(item(properties=props)))
        assert 'stac.datetime' in failing(check_stac_dict(item(properties={'datetime': '2024-05-01'})))
        assert 'stac.datetime' in failing(check_stac_dict(item(properties={})))
        props = {'datetime': '2024-05-01T00:00:00Z', 'created': 'yesterday'}
        assert 'stac.datetime' in failing(check_stac_dict(item(properties=props)))

    def test_properties_not_object(self):
        report = check_stac_dict(item(properties=[]))
        assert 'stac.properties' in failing(report)
        assert report['checks']['stac.datetime']['status'] == 'skip'

    def test_links_and_assets(self):
        report = check_stac_dict(item(links=[{'rel': 'self'}, 'x'], assets={'a': {'title': 'no href'}}))
        assert report['checks']['stac.links']['violation_count'] == 2
        assert report['checks']['stac.assets']['sample'] == ['a']
        assert 'stac.assets' in failing(check_stac_dict(item(assets=[])))

    def test_collection_link_requires_field(self):
        report = check_stac_dict(item(collection=_DELETE))
        assert report['checks']['stac.collection']['status'] == 'fail'
        assert report['checks']['stac.collection']['severity'] == 'warning'
        assert report['valid'] is True

    def test_extensions(self):
        report = check_stac_dict(item(stac_extensions=['projection']))
        assert report['checks']['stac.extensions']['status'] == 'fail'
        assert 'stac.extensions' in failing(check_stac_dict(item(stac_extensions='x')))

    def test_wrong_type(self):
        report = check_stac_dict(item(), kind='collection')
        assert 'stac.type' in failing(report)

    def test_not_stac(self):
        report = check_stac_dict({'foo': 1})
        assert report['valid'] is False
        assert 'metadata.parse' in report['checks']


class TestCollectionCatalog:
    def test_valid_collection(self):
        report = check_stac_dict(COLLECTION)
        assert failing(report) == set(), report['checks']
        assert report['checks']['stac.assets']['status'] == 'skip'

    def test_collection_extent_problems(self):
        bad = copy.deepcopy(COLLECTION)
        bad['extent'] = {'spatial': {'bbox': [[10, 0, 0]]},
                         'temporal': {'interval': [[None, None], ['2024-02-01T00:00:00Z', '2024-01-01T00:00:00Z'],
                                                   ['2024']]}}
        res = check_stac_dict(bad)['checks']['stac.extent']
        assert res['status'] == 'fail'
        assert res['violation_count'] == 4
        bad['extent'] = 'nope'
        assert 'stac.extent' in failing(check_stac_dict(bad))
        bad['extent'] = {'spatial': {'bbox': []}, 'temporal': {}}
        assert check_stac_dict(bad)['checks']['stac.extent']['violation_count'] == 2

    def test_collection_missing_license_description(self):
        bad = {k: v for k, v in COLLECTION.items() if k not in ('license', 'description')}
        assert {'stac.license', 'stac.description'} <= failing(check_stac_dict(bad))

    def test_collection_assets_checked(self):
        bad = copy.deepcopy(COLLECTION)
        bad['assets'] = {'thumb': {}}
        assert 'stac.assets' in failing(check_stac_dict(bad))

    def test_catalog(self):
        assert failing(check_stac_dict(CATALOG)) == set()
        bad = dict(CATALOG, description='')
        assert 'stac.description' in failing(check_stac_dict(bad))


class TestPystacOptional:
    def test_skip_without_pystac(self, monkeypatch):
        monkeypatch.setitem(sys.modules, 'pystac', None)
        report = check_stac_dict(ITEM)
        assert report['checks']['stac.pystac']['status'] == 'skip'

    def test_uses_pystac_when_available(self, monkeypatch):
        calls = []
        fake = types.ModuleType('pystac')

        def read_dict(d):
            calls.append(d)
            if d.get('id') == 'boom':
                raise ValueError('broken')
            return object()

        fake.read_dict = read_dict
        monkeypatch.setitem(sys.modules, 'pystac', fake)
        assert check_stac_dict(ITEM)['checks']['stac.pystac']['status'] == 'pass'
        assert '_kind' not in calls[0]
        res = check_stac_dict(item(id='boom'))['checks']['stac.pystac']
        assert res['status'] == 'fail' and res['severity'] == 'warning'


class TestDeclaredFacts:
    def test_declared_bbox_and_epsg(self):
        assert declared_bbox(ITEM) == (0, 0, 10, 10)
        assert declared_bbox(COLLECTION) == (-10, -10, 10, 10)
        assert declared_bbox(CATALOG) is None
        assert declared_epsg(ITEM) == 4326
        assert declared_epsg(item(properties={'datetime': None, 'proj:code': 'EPSG:32633'})) == 32633
        coll = dict(COLLECTION, summaries={'proj:epsg': [3857]})
        assert declared_epsg(coll) == 3857
        assert declared_epsg(CATALOG) is None


class TestStacFiles:
    def test_check_stac_file_and_consistency(self, tmp_path):
        p = tmp_path / 'item.json'
        p.write_text(json.dumps(ITEM))
        assert check_stac(p)['valid'] is True
        gdf = gpd.GeoDataFrame({'v': [1, 2]}, geometry=[Point(1, 1), Point(9, 9)], crs=4326)
        report = check_metadata(p, gdf=gdf)
        assert report['checks']['consistency.bbox_extent']['status'] == 'pass'
        assert report['checks']['consistency.crs']['status'] == 'pass'
        assert report['checks']['consistency.feature_count']['status'] == 'skip'
        far = gpd.GeoDataFrame({'v': [1]}, geometry=[Point(50, 50)], crs=3857)
        report = check_metadata(p, gdf=far)
        assert report['checks']['consistency.crs']['status'] == 'fail'

    def test_findings_exit(self, tmp_path):
        report = check_stac_dict(item(bbox=[0, 0, 20, 10]), path='x.json')
        findings = collect_findings({'metadata': report})
        assert 'metadata.stac.bbox' in {f['check_id'] for f in findings}
        assert exit_code(findings) == 1

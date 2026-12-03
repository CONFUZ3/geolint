"""Tests for MBTiles and PMTiles v3 validation (geolint.core.tiles)."""

import gzip
import json
import math
import shutil
import sqlite3
import struct

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from geolint.core.findings import collect_findings, exit_code
from geolint.core.tiles import (
    check_tiles,
    decode_directory,
    detect_tile_format,
    parse_pmtiles_header,
    read_varint,
    tile_id_zoom,
)

MVT = gzip.compress(b'\x1a\x02\x78\x02', mtime=0)  # gzip-wrapped stub MVT layer message


def failing(report):
    return {cid for cid, r in report['checks'].items() if r['status'] in ('fail', 'error')}


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #


def xyz_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


BOUNDS = (10.0, 40.0, 15.0, 45.0)


def tiles_for_bounds(zooms, bounds=BOUNDS, flip=True):
    """(z, x, row) tuples covering bounds; rows TMS-flipped unless flip=False."""
    out = []
    for z in zooms:
        x0, y0 = xyz_tile(bounds[0], bounds[3], z)
        x1, y1 = xyz_tile(bounds[2], bounds[1], z)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                out.append((z, x, (2 ** z - 1 - y) if flip else y))
    return out


VECTOR_JSON = json.dumps({'vector_layers': [{'id': 'roads', 'fields': {'name': 'String'}}]})


def make_mbtiles(path, *, meta=None, tiles=None, unique=True, drop=()):
    base = {
        'name': 'test', 'format': 'pbf', 'minzoom': '5', 'maxzoom': '6',
        'bounds': ','.join(str(v) for v in BOUNDS), 'center': '12.5,42.5,5',
        'json': VECTOR_JSON,
    }
    base.update(meta or {})
    for k in drop:
        base.pop(k, None)
    con = sqlite3.connect(str(path))
    con.execute('CREATE TABLE metadata (name text, value text)')
    constraint = ', UNIQUE (zoom_level, tile_column, tile_row)' if unique else ''
    con.execute('CREATE TABLE tiles (zoom_level integer, tile_column integer, tile_row integer, '
                f'tile_data blob{constraint})')
    con.executemany('INSERT INTO metadata VALUES (?, ?)', list(base.items()))
    if tiles is None:
        # Distinct gzip payload per tile so duplicate-content checks stay quiet.
        tiles = [(z, x, y, gzip.compress(b'\x1a\x02\x78' + bytes([i % 250]), mtime=0))
                 for i, (z, x, y) in enumerate(tiles_for_bounds([5, 6]))]
    con.executemany('INSERT INTO tiles VALUES (?, ?, ?, ?)', tiles)
    con.commit()
    con.close()
    return path


def varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def encode_directory(entries):
    """entries: (tile_id, offset, length, run_length); tile ids must be non-decreasing."""
    out = bytearray(varint(len(entries)))
    last = 0
    for tid, _, _, _ in entries:
        out += varint(tid - last)
        last = tid
    for _, _, _, run in entries:
        out += varint(run)
    for _, _, length, _ in entries:
        out += varint(length)
    for i, (_, off, length, _) in enumerate(entries):
        if i > 0 and off == entries[i - 1][1] + entries[i - 1][2]:
            out += varint(0)
        else:
            out += varint(off + 1)
    return bytes(out)


def build_pmtiles(path, *, tiles=None, leaves=None, header=None, metadata=None, root_raw=None,
                  swap_leaf_pointers=False):
    """
    Build a PMTiles v3 archive.

    tiles: [(tile_id, bytes)] stored in the root directory (ignored with leaves).
    leaves: [[(tile_id, bytes), ...], ...] one leaf directory per inner list.
    header: field overrides applied after the layout is computed.
    """
    gz = lambda b: gzip.compress(b, mtime=0)  # noqa: E731
    data = bytearray()
    leaf_bytes = bytearray()

    def add_tiles(items):
        entries = []
        for tid, payload in items:
            entries.append((tid, len(data), len(payload), 1))
            data.extend(payload)
        return entries

    all_entries = []
    if leaves:
        root_entries = []
        for items in leaves:
            entries = add_tiles(items)
            all_entries += entries
            enc = gz(encode_directory(entries))
            root_entries.append((entries[0][0], len(leaf_bytes), len(enc), 0))
            leaf_bytes.extend(enc)
        if swap_leaf_pointers:
            (a, b) = root_entries[:2]
            root_entries[0] = (a[0], b[1], b[2], 0)
            root_entries[1] = (b[0], a[1], a[2], 0)
    else:
        tiles = tiles if tiles is not None else [(i, MVT) for i in range(0, 21)]
        root_entries = add_tiles(tiles)
        all_entries = root_entries
    root = root_raw if root_raw is not None else gz(encode_directory(root_entries))
    meta = gz(json.dumps(metadata if metadata is not None else
                         {'vector_layers': [{'id': 'roads', 'fields': {}}]}).encode())
    h = {
        'magic': b'PMTiles', 'version': 3,
        'root_offset': 127, 'root_length': len(root),
        'metadata_offset': 127 + len(root), 'metadata_length': len(meta),
        'leaf_offset': 127 + len(root) + len(meta), 'leaf_length': len(leaf_bytes),
        'data_offset': 127 + len(root) + len(meta) + len(leaf_bytes), 'data_length': len(data),
        'addressed_tiles': sum(e[3] for e in all_entries), 'tile_entries': len(all_entries),
        'tile_contents': len({e[1] for e in all_entries}),
        'clustered': 1, 'internal_compression': 2, 'tile_compression': 2, 'tile_type': 1,
        'min_zoom': 0, 'max_zoom': 2,
        'min_lon_e7': -1800000000, 'min_lat_e7': -850000000,
        'max_lon_e7': 1800000000, 'max_lat_e7': 850000000,
        'center_zoom': 1, 'center_lon_e7': 0, 'center_lat_e7': 0,
    }
    h.update(header or {})
    order = ('magic', 'version', 'root_offset', 'root_length', 'metadata_offset', 'metadata_length',
             'leaf_offset', 'leaf_length', 'data_offset', 'data_length', 'addressed_tiles',
             'tile_entries', 'tile_contents', 'clustered', 'internal_compression',
             'tile_compression', 'tile_type', 'min_zoom', 'max_zoom', 'min_lon_e7', 'min_lat_e7',
             'max_lon_e7', 'max_lat_e7', 'center_zoom', 'center_lon_e7', 'center_lat_e7')
    head = struct.pack('<7sB' + 'Q' * 11 + 'BBBBBB' + 'iiii' + 'B' + 'ii', *(h[k] for k in order))
    assert len(head) == 127
    path.write_bytes(head + root + meta + bytes(leaf_bytes) + bytes(data))
    return path


@pytest.fixture
def gdal_tiles(tmp_path):
    gdf = gpd.GeoDataFrame({'name': ['a', 'b'], 'v': [1, 2]},
                           geometry=[Point(12, 42), box(11, 41, 14, 44)], crs='EPSG:4326')
    pm = tmp_path / 'gdal.pmtiles'
    mb = tmp_path / 'gdal.mbtiles'
    gdf.to_file(pm, driver='PMTiles', MINZOOM=0, MAXZOOM=6)
    gdf.to_file(mb, driver='MBTiles', MINZOOM=0, MAXZOOM=6)
    return pm, mb


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #


class TestPrimitives:
    def test_varint_roundtrip(self):
        for n in (0, 1, 127, 128, 300, 2 ** 40):
            assert read_varint(varint(n), 0) == (n, len(varint(n)))
        with pytest.raises(ValueError):
            read_varint(b'\x80', 0)

    def test_directory_roundtrip(self):
        entries = [(0, 0, 10, 1), (1, 10, 5, 1), (5, 100, 7, 3), (9, 107, 2, 1)]
        assert decode_directory(encode_directory(entries)) == entries
        with pytest.raises(ValueError):
            decode_directory(encode_directory(entries) + b'\x00')

    def test_tile_id_zoom(self):
        assert tile_id_zoom(0) == 0
        assert tile_id_zoom(1) == 1 and tile_id_zoom(4) == 1
        assert tile_id_zoom(5) == 2 and tile_id_zoom(20) == 2
        assert tile_id_zoom(21) == 3

    def test_detect_format(self, tmp_path, gdal_tiles):
        pm, mb = gdal_tiles
        assert detect_tile_format(pm) == 'pmtiles'
        assert detect_tile_format(mb) == 'mbtiles'
        other = tmp_path / 'x.bin'
        other.write_bytes(b'hello')
        assert detect_tile_format(other) is None


# --------------------------------------------------------------------------- #
# GDAL-produced archives
# --------------------------------------------------------------------------- #


class TestGdalArchives:
    def test_gdal_pmtiles_valid(self, gdal_tiles):
        report = check_tiles(gdal_tiles[0])
        assert report['standard'] == 'pmtiles'
        assert failing(report) == set(), report['checks']
        assert report['info']['tile_type_name'] == 'mvt'

    def test_gdal_mbtiles_valid(self, gdal_tiles):
        report = check_tiles(gdal_tiles[1])
        assert report['standard'] == 'mbtiles'
        assert failing(report) == set(), report['checks']
        assert report['info']['tile_count'] > 0

    def test_gdal_pmtiles_header_corruption(self, tmp_path, gdal_tiles):
        raw = bytearray(gdal_tiles[0].read_bytes())
        bad = tmp_path / 'magic.pmtiles'
        bad.write_bytes(b'XMTiles' + bytes(raw[7:]))
        assert check_tiles(bad)['checks']['pmtiles.header']['status'] == 'fail'
        v2 = bytearray(raw)
        v2[7] = 2
        p = tmp_path / 'v2.pmtiles'
        p.write_bytes(bytes(v2))
        report = check_tiles(p)
        assert report['checks']['pmtiles.header']['status'] == 'fail'
        assert report['checks']['pmtiles.root_directory']['status'] == 'skip'

    def test_gdal_pmtiles_truncated(self, tmp_path, gdal_tiles):
        raw = gdal_tiles[0].read_bytes()
        p = tmp_path / 'short.pmtiles'
        p.write_bytes(raw[:60])
        report = check_tiles(p)
        assert report['valid'] is False
        assert 'shorter' in report['checks']['pmtiles.header']['message']
        p.write_bytes(raw[:-20])  # tile data cut off
        report = check_tiles(p)
        assert report['checks']['pmtiles.sections']['status'] == 'fail'

    def test_gdal_pmtiles_bounds_corruption(self, tmp_path, gdal_tiles):
        raw = bytearray(gdal_tiles[0].read_bytes())
        h = parse_pmtiles_header(bytes(raw))
        struct.pack_into('<i', raw, 106, h['min_lat_e7'] + 900000000)  # min lat > max lat
        p = tmp_path / 'bounds.pmtiles'
        p.write_bytes(bytes(raw))
        report = check_tiles(p)
        assert report['checks']['pmtiles.bounds']['status'] == 'fail'

    def test_gdal_mbtiles_corruption(self, tmp_path, gdal_tiles):
        p = tmp_path / 'c.mbtiles'
        shutil.copy(gdal_tiles[1], p)
        con = sqlite3.connect(str(p))
        con.execute("DELETE FROM metadata WHERE name IN ('format', 'json')")
        con.execute("INSERT INTO metadata VALUES ('format', 'pbf')")
        con.execute("UPDATE tiles SET tile_data = x'00112233' WHERE zoom_level = 6")
        con.commit()
        con.close()
        report = check_tiles(p)
        assert {'mbtiles.vector_layers', 'mbtiles.tile_decode'} <= failing(report)


# --------------------------------------------------------------------------- #
# MBTiles (built with sqlite3)
# --------------------------------------------------------------------------- #


class TestMBTiles:
    def test_valid(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'ok.mbtiles'))
        assert failing(report) == set(), {k: v['message'] for k, v in report['checks'].items()
                                          if v['status'] != 'pass'}
        assert report['valid'] is True

    def test_not_sqlite(self, tmp_path):
        p = tmp_path / 'x.mbtiles'
        p.write_bytes(b'not a database at all, clearly' * 10)
        report = check_tiles(p)
        assert report['checks']['mbtiles.sqlite']['status'] == 'fail'
        assert report['valid'] is False

    def test_missing_tables(self, tmp_path):
        p = tmp_path / 'empty.mbtiles'
        sqlite3.connect(str(p)).execute('CREATE TABLE foo (a int)').connection.close()
        report = check_tiles(p)
        assert report['checks']['mbtiles.schema']['status'] == 'fail'
        assert report['checks']['mbtiles.tile_decode']['status'] == 'skip'

    def test_required_metadata(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'm.mbtiles', drop=('name', 'format')))
        res = report['checks']['mbtiles.metadata_required']
        assert res['status'] == 'fail' and set(res['sample']) == {'name', 'format'}

    def test_unknown_format(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'f.mbtiles', meta={'format': 'tiff'}))
        assert report['checks']['mbtiles.format']['status'] == 'fail'
        assert report['checks']['mbtiles.format']['severity'] == 'warning'

    @pytest.mark.parametrize('bounds', ['1,2,3', '10,50,15,45', '-190,0,0,10', 'a,b,c,d'])
    def test_bad_bounds(self, tmp_path, bounds):
        report = check_tiles(make_mbtiles(tmp_path / 'b.mbtiles', meta={'bounds': bounds}))
        assert report['checks']['mbtiles.bounds']['status'] == 'fail'

    def test_missing_bounds_is_warning(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'b.mbtiles', drop=('bounds',)))
        assert report['checks']['mbtiles.bounds']['severity'] == 'warning'
        assert report['checks']['mbtiles.tms_flip']['status'] == 'skip'

    def test_center(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'c.mbtiles', meta={'center': '0,0,9'}))
        res = report['checks']['mbtiles.center']
        assert res['status'] == 'fail' and res['violation_count'] == 2

    def test_zoom_range(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'z.mbtiles', meta={'minzoom': '7', 'maxzoom': '3'}))
        assert report['checks']['mbtiles.zoom_range']['status'] == 'fail'
        report = check_tiles(make_mbtiles(tmp_path / 'z2.mbtiles', meta={'minzoom': 'low'}))
        assert report['checks']['mbtiles.zoom_range']['status'] == 'fail'

    def test_zoom_levels_missing_and_extra(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'z.mbtiles', meta={'minzoom': '4', 'maxzoom': '5'}))
        res = report['checks']['mbtiles.zoom_levels']
        assert res['status'] == 'fail'
        assert 4 in res['sample'] and 6 in res['sample']

    def test_tile_rows_out_of_range(self, tmp_path):
        tiles = [(5, 17, 20, MVT), (5, 40, 1, MVT), (2, 1, -1, MVT)]
        report = check_tiles(make_mbtiles(tmp_path / 'r.mbtiles', tiles=tiles))
        assert report['checks']['mbtiles.tile_rows']['violation_count'] == 2

    def test_xyz_rows_detected(self, tmp_path):
        tiles = [(z, x, y, gzip.compress(bytes([0x1a, i % 200]), mtime=0))
                 for i, (z, x, y) in enumerate(tiles_for_bounds([5, 6], flip=False))]
        report = check_tiles(make_mbtiles(tmp_path / 'xyz.mbtiles', tiles=tiles))
        res = report['checks']['mbtiles.tms_flip']
        assert res['status'] == 'fail'
        assert 'y-flip' in res['message']

    def test_xyz_scheme_declared(self, tmp_path):
        tiles = [(z, x, y, gzip.compress(bytes([0x1a, i % 200]), mtime=0))
                 for i, (z, x, y) in enumerate(tiles_for_bounds([5, 6], flip=False))]
        report = check_tiles(make_mbtiles(tmp_path / 'xyz.mbtiles', tiles=tiles, meta={'scheme': 'xyz'}))
        assert report['checks']['mbtiles.tms_flip']['status'] == 'pass'

    def test_empty_and_undecodable_tiles(self, tmp_path):
        tiles = [(z, x, y, MVT) for z, x, y in tiles_for_bounds([5, 6])]
        tiles[0] = (*tiles[0][:3], b'')
        tiles[1] = (*tiles[1][:3], None)
        tiles[2] = (*tiles[2][:3], b'\x1f\x8b\x08garbage')
        tiles[3] = (*tiles[3][:3], b'PK\x03\x04')
        report = check_tiles(make_mbtiles(tmp_path / 'e.mbtiles', tiles=tiles))
        assert report['checks']['mbtiles.empty_tiles']['violation_count'] == 2
        assert report['checks']['mbtiles.tile_decode']['violation_count'] == 2
        assert report['checks']['mbtiles.duplicate_content']['status'] == 'fail'
        assert report['checks']['mbtiles.duplicate_content']['severity'] == 'info'

    def test_raw_and_zlib_pbf_accepted(self, tmp_path):
        import zlib
        tiles = [(5, 17, 19, b'\x1a\x00'), (6, 34, 39, zlib.compress(b'\x1a\x00'))]
        report = check_tiles(make_mbtiles(tmp_path / 'raw.mbtiles', tiles=tiles))
        assert report['checks']['mbtiles.tile_decode']['status'] == 'pass'

    def test_decode_cap_header_check(self, tmp_path):
        tiles = [(z, x, y, MVT) for z, x, y in tiles_for_bounds([5, 6])]
        tiles[-1] = (*tiles[-1][:3], b'\x00\x01')
        report = check_tiles(make_mbtiles(tmp_path / 'cap.mbtiles', tiles=tiles), max_decode=1)
        res = report['checks']['mbtiles.tile_decode']
        assert res['status'] == 'fail' and 'header-checked' in res['message']

    def test_png_tiles(self, tmp_path):
        tiles = [(5, 17, 19, b'\x89PNG\r\n\x1a\n...'), (5, 17, 20, b'GIF89a')]
        report = check_tiles(make_mbtiles(tmp_path / 'png.mbtiles', tiles=tiles, meta={'format': 'png'},
                                          drop=('json',)))
        assert report['checks']['mbtiles.tile_decode']['violation_count'] == 1
        assert report['checks']['mbtiles.vector_layers']['status'] == 'skip'

    def test_duplicate_coordinates(self, tmp_path):
        tiles = [(5, 17, 19, MVT), (5, 17, 19, gzip.compress(b'\x1a\x01', mtime=0))]
        report = check_tiles(make_mbtiles(tmp_path / 'd.mbtiles', tiles=tiles, unique=False))
        assert report['checks']['mbtiles.duplicate_coords']['violation_count'] == 1

    def test_vector_layers_json(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'j1.mbtiles', meta={'json': '{bad'}))
        assert report['checks']['mbtiles.vector_layers']['status'] == 'fail'
        report = check_tiles(make_mbtiles(tmp_path / 'j2.mbtiles', meta={'json': '{"vector_layers": []}'}))
        assert report['checks']['mbtiles.vector_layers']['status'] == 'fail'
        report = check_tiles(make_mbtiles(tmp_path / 'j3.mbtiles',
                                          meta={'json': '{"vector_layers": [{"id": "a"}]}'}))
        assert report['checks']['mbtiles.vector_layers']['status'] == 'fail'

    def test_empty_tiles_table(self, tmp_path):
        report = check_tiles(make_mbtiles(tmp_path / 'none.mbtiles', tiles=[]))
        assert report['checks']['mbtiles.zoom_levels']['status'] == 'fail'


# --------------------------------------------------------------------------- #
# PMTiles (hand-built)
# --------------------------------------------------------------------------- #


class TestPMTiles:
    def test_valid(self, tmp_path):
        report = check_tiles(build_pmtiles(tmp_path / 'ok.pmtiles'))
        assert failing(report) == set(), report['checks']
        assert report['checks']['pmtiles.counts']['message'].startswith('addressed_tiles=21')

    def test_leaf_directories(self, tmp_path):
        leaves = [[(i, MVT) for i in range(0, 10)], [(i, MVT) for i in range(10, 21)]]
        report = check_tiles(build_pmtiles(tmp_path / 'leaf.pmtiles', leaves=leaves))
        assert failing(report) == set(), report['checks']
        assert '21 tile' in report['checks']['pmtiles.entries']['message']

    def test_leaves_out_of_order(self, tmp_path):
        leaves = [[(i, MVT) for i in range(0, 10)], [(i, MVT) for i in range(10, 21)]]
        path = build_pmtiles(tmp_path / 'unsorted.pmtiles', leaves=leaves, swap_leaf_pointers=True)
        res = check_tiles(path)['checks']['pmtiles.entries']
        assert res['status'] == 'fail' and 'strictly increasing' in res['message']

    def test_leaf_pointer_outside_section(self, tmp_path):
        leaves = [[(i, MVT) for i in range(0, 10)], [(i, MVT) for i in range(10, 21)]]
        path = build_pmtiles(tmp_path / 'lp.pmtiles', leaves=leaves, header={'leaf_length': 5})
        res = check_tiles(path)['checks']['pmtiles.entries']
        assert res['status'] == 'fail' and 'leaf section' in res['message']

    def test_duplicate_tile_ids(self, tmp_path):
        tiles = [(0, MVT), (1, MVT), (1, MVT), (2, MVT)]
        report = check_tiles(build_pmtiles(tmp_path / 'dup.pmtiles', tiles=tiles))
        res = report['checks']['pmtiles.entries']
        assert res['status'] == 'fail' and 'strictly increasing' in res['message']

    def test_entries_beyond_data(self, tmp_path):
        path = build_pmtiles(tmp_path / 'beyond.pmtiles')
        raw = bytearray(path.read_bytes())
        h = parse_pmtiles_header(bytes(raw))
        struct.pack_into('<Q', raw, 64, h['data_length'] - 10)  # shrink data_length
        path.write_bytes(bytes(raw))
        report = check_tiles(path)
        assert report['checks']['pmtiles.entries']['status'] == 'fail'

    def test_sections_out_of_file(self, tmp_path):
        path = build_pmtiles(tmp_path / 's.pmtiles', header={'metadata_length': 10 ** 9})
        report = check_tiles(path)
        assert report['checks']['pmtiles.sections']['status'] == 'fail'
        assert report['checks']['pmtiles.root_directory']['status'] == 'skip'
        assert report['valid'] is False

    def test_root_beyond_16k(self, tmp_path):
        path = build_pmtiles(tmp_path / 'r.pmtiles', header={'root_offset': 20000})
        report = check_tiles(path)
        assert '16 KiB' in report['checks']['pmtiles.sections']['message']

    def test_header_field_values(self, tmp_path):
        path = build_pmtiles(tmp_path / 'h.pmtiles', header={
            'min_zoom': 5, 'max_zoom': 2, 'tile_type': 9, 'internal_compression': 0,
            'tile_compression': 7, 'max_lat_e7': 950000000})
        report = check_tiles(path)
        assert {'pmtiles.zoom', 'pmtiles.tile_type', 'pmtiles.compression',
                'pmtiles.bounds'} <= failing(report)

    def test_center_outside_bounds(self, tmp_path):
        path = build_pmtiles(tmp_path / 'c.pmtiles', header={
            'min_lon_e7': 0, 'max_lon_e7': 100000000, 'center_lon_e7': -50000000})
        report = check_tiles(path)
        assert 'center' in report['checks']['pmtiles.bounds']['message']

    def test_tiles_outside_zoom_range(self, tmp_path):
        path = build_pmtiles(tmp_path / 'z.pmtiles', header={'max_zoom': 1, 'center_zoom': 1})
        report = check_tiles(path)
        res = report['checks']['pmtiles.tile_zoom']
        assert res['status'] == 'fail' and res['violation_count'] == 16

    def test_counts_mismatch(self, tmp_path):
        path = build_pmtiles(tmp_path / 'n.pmtiles', header={'addressed_tiles': 99, 'tile_entries': 3})
        res = check_tiles(path)['checks']['pmtiles.counts']
        assert res['status'] == 'fail' and res['violation_count'] == 2
        path = build_pmtiles(tmp_path / 'n0.pmtiles', header={
            'addressed_tiles': 0, 'tile_entries': 0, 'tile_contents': 0})
        assert check_tiles(path)['checks']['pmtiles.counts']['status'] == 'pass'

    def test_corrupt_root_directory(self, tmp_path):
        path = build_pmtiles(tmp_path / 'root.pmtiles', root_raw=b'\x1f\x8b not really gzip')
        res = check_tiles(path)['checks']['pmtiles.root_directory']
        assert res['status'] == 'fail'
        path = build_pmtiles(tmp_path / 'root2.pmtiles', root_raw=gzip.compress(b'\x05\x01', mtime=0))
        assert check_tiles(path)['checks']['pmtiles.root_directory']['status'] == 'fail'

    def test_uncompressed_directories(self, tmp_path):
        path = build_pmtiles(tmp_path / 'raw.pmtiles', root_raw=encode_directory([(0, 0, len(MVT), 1)]),
                             tiles=[(0, MVT)], header={'internal_compression': 1, 'max_zoom': 0,
                                                       'center_zoom': 0})
        report = check_tiles(path)
        assert report['checks']['pmtiles.root_directory']['status'] == 'pass'
        # metadata section is gzip but header says none: metadata fails to parse
        assert report['checks']['pmtiles.metadata']['status'] == 'fail'

    def test_brotli_without_module_skips(self, tmp_path, monkeypatch):
        import sys
        monkeypatch.setitem(sys.modules, 'brotli', None)
        path = build_pmtiles(tmp_path / 'br.pmtiles', header={'internal_compression': 3})
        report = check_tiles(path)
        assert report['checks']['pmtiles.root_directory']['status'] == 'skip'
        assert report['checks']['pmtiles.metadata']['status'] == 'skip'

    def test_metadata_without_vector_layers(self, tmp_path):
        path = build_pmtiles(tmp_path / 'm.pmtiles', metadata={'name': 'x'})
        report = check_tiles(path)
        assert report['checks']['pmtiles.vector_layers']['status'] == 'fail'
        assert report['checks']['pmtiles.vector_layers']['severity'] == 'warning'
        path = build_pmtiles(tmp_path / 'm2.pmtiles', header={'metadata_length': 0})
        assert check_tiles(path)['checks']['pmtiles.metadata']['status'] == 'fail'


class TestTilesIntegration:
    def test_unrecognized_file(self, tmp_path):
        p = tmp_path / 'x.bin'
        p.write_bytes(b'nothing to see')
        report = check_tiles(p)
        assert report['valid'] is False
        assert 'tiles.format' in report['checks']

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            check_tiles(tmp_path / 'nope.pmtiles')

    def test_findings(self, tmp_path):
        path = build_pmtiles(tmp_path / 'h.pmtiles', header={'tile_type': 9})
        findings = collect_findings({'tiles': check_tiles(path)})
        assert 'tiles.pmtiles.tile_type' in {f['check_id'] for f in findings}
        assert exit_code(findings) == 1

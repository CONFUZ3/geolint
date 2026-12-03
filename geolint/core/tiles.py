"""
Vector tile archive validation for GeoLint: MBTiles (SQLite) and PMTiles v3.

Both formats are read with the standard library only (``sqlite3``, ``struct``,
``gzip``). PMTiles directories compressed with brotli or zstd are decoded when
the ``brotli`` / ``zstandard`` modules happen to be installed, otherwise the
directory checks are skipped with a message.

Results use the profile result shape (see :mod:`geolint.core.metadata`) and
are gathered into a report that feeds ``collect_findings`` under ``'tiles'``.
"""

import gzip
import json
import math
import sqlite3
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from geolint.core.metadata import bbox_problems, build_report, result, run_specs, spec

# Full decompression is attempted for at most this many tiles; cheap header
# checks (length and magic bytes) run on every tile.
DEFAULT_MAX_DECODE = 2000
MAX_ZOOM = 30
WEB_MERCATOR_MAX_LAT = 85.0511287798066

_GZIP_MAGIC = b'\x1f\x8b'
_PNG_MAGIC = b'\x89PNG'
_JPEG_MAGIC = b'\xff\xd8\xff'
_ZLIB_HEADERS = (b'\x78\x01', b'\x78\x5e', b'\x78\x9c', b'\x78\xda')


def detect_tile_format(path) -> Optional[str]:
    """Return 'pmtiles' | 'mbtiles' | None from magic bytes (then extension)."""
    p = Path(path)
    try:
        with open(p, 'rb') as fh:
            head = fh.read(16)
    except OSError:
        return None
    if head.startswith(b'PMTiles'):
        return 'pmtiles'
    if head.startswith(b'SQLite format 3\x00'):
        return 'mbtiles'
    suffix = p.suffix.lower()
    if suffix == '.pmtiles':
        return 'pmtiles'
    if suffix == '.mbtiles':
        return 'mbtiles'
    return None


def _decode_tile_payload(data: bytes, fmt: str) -> Optional[str]:
    """Return None when the tile payload looks decodable, else a reason."""
    if fmt == 'pbf':
        if data.startswith(_GZIP_MAGIC):
            try:
                gzip.decompress(data)
            except Exception as e:  # noqa: BLE001
                return f'gzip error: {e}'
            return None
        if data.startswith(_ZLIB_HEADERS):
            try:
                zlib.decompress(data)
            except Exception as e:  # noqa: BLE001
                return f'zlib error: {e}'
            return None
        # Uncompressed MVT: first field must be layers (field 3, wire type 2).
        if data[:1] == b'\x1a':
            return None
        return 'not gzip, zlib or a raw MVT protobuf'
    if fmt == 'png':
        return None if data.startswith(_PNG_MAGIC) else 'missing PNG signature'
    if fmt in ('jpg', 'jpeg'):
        return None if data.startswith(_JPEG_MAGIC) else 'missing JPEG signature'
    if fmt == 'webp':
        return None if data[:4] == b'RIFF' and data[8:12] == b'WEBP' else 'missing WebP signature'
    return None


def _lonlat_to_tile(lon, lat, z) -> Tuple[int, int]:
    """XYZ tile containing lon/lat at zoom z (y counted from the north)."""
    lat = max(min(lat, WEB_MERCATOR_MAX_LAT), -WEB_MERCATOR_MAX_LAT)
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(r)) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


# --------------------------------------------------------------------------- #
# MBTiles
# --------------------------------------------------------------------------- #


class _MBTilesCtx:
    def __init__(self, path, max_decode: int):
        self.path = Path(path)
        self.max_decode = max_decode
        self.con = None
        self.open_error = None
        try:
            con = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)
            con.execute('SELECT count(*) FROM sqlite_master').fetchone()
            self.con = con
        except Exception as e:  # noqa: BLE001
            self.open_error = str(e)
        self._meta = None

    def columns(self, table) -> Optional[List[str]]:
        row = self.con.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (table,)
        ).fetchone()
        if row is None:
            return None
        return [r[1] for r in self.con.execute(f'PRAGMA table_info("{table}")').fetchall()]

    def tiles_ok(self) -> bool:
        cols = self.columns('tiles') if self.con else None
        return bool(cols) and {'zoom_level', 'tile_column', 'tile_row', 'tile_data'} <= set(cols)

    def meta(self) -> Dict[str, str]:
        if self._meta is None:
            self._meta = {}
            cols = self.columns('metadata') if self.con else None
            if cols and {'name', 'value'} <= set(cols):
                for name, value in self.con.execute('SELECT name, value FROM metadata'):
                    if name is not None:
                        self._meta[str(name)] = value
        return self._meta

    def fmt(self) -> str:
        return str(self.meta().get('format') or '').strip().lower()

    def declared_zoom(self) -> Tuple[Optional[int], Optional[int]]:
        out = []
        for key in ('minzoom', 'maxzoom'):
            try:
                out.append(int(str(self.meta().get(key)).strip()))
            except (TypeError, ValueError):
                out.append(None)
        return out[0], out[1]

    def bounds(self) -> Optional[Tuple[float, float, float, float]]:
        raw = self.meta().get('bounds')
        if raw is None:
            return None
        try:
            parts = [float(v) for v in str(raw).split(',')]
        except ValueError:
            return None
        return tuple(parts) if len(parts) == 4 else None


def _needs_db(func):
    def wrapper(ctx, s):
        if ctx.con is None:
            return result(s, 'skip', 'not a readable SQLite database')
        return func(ctx, s)
    return wrapper


def _needs_tiles(func):
    def wrapper(ctx, s):
        if ctx.con is None or not ctx.tiles_ok():
            return result(s, 'skip', 'no usable tiles table')
        return func(ctx, s)
    return wrapper


def _mb_sqlite(ctx, s):
    if ctx.con is None:
        return result(s, 'fail', f'cannot open as SQLite: {ctx.open_error}', 1)
    return result(s, 'pass', 'readable SQLite database')


@_needs_db
def _mb_schema(ctx, s):
    problems = []
    mcols = ctx.columns('metadata')
    if mcols is None:
        problems.append('metadata table missing')
    elif not {'name', 'value'} <= set(mcols):
        problems.append(f'metadata table lacks name/value columns (has {mcols})')
    tcols = ctx.columns('tiles')
    if tcols is None:
        problems.append('tiles table or view missing')
    elif not {'zoom_level', 'tile_column', 'tile_row', 'tile_data'} <= set(tcols):
        problems.append(f'tiles lacks zoom_level/tile_column/tile_row/tile_data (has {tcols})')
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', 'metadata and tiles tables have the required columns')


@_needs_db
def _mb_required(ctx, s):
    meta = ctx.meta()
    missing = [k for k in ('name', 'format') if not str(meta.get(k) or '').strip()]
    if missing:
        return result(s, 'fail', f'required metadata key(s) missing: {missing}', len(missing), missing)
    return result(s, 'pass', f"name={meta['name']!r}, format={meta['format']!r}")


_KNOWN_FORMATS = {'pbf', 'png', 'jpg', 'jpeg', 'webp'}


@_needs_db
def _mb_format(ctx, s):
    fmt = ctx.fmt()
    if not fmt:
        return result(s, 'skip', 'format not declared')
    if fmt not in _KNOWN_FORMATS and '/' not in fmt:
        return result(s, 'fail', f'unknown tile format {fmt!r} (expected pbf, png, jpg or webp)', 1)
    return result(s, 'pass', f'format {fmt}')


@_needs_db
def _mb_bounds(ctx, s):
    raw = ctx.meta().get('bounds')
    if raw is None:
        res = result(s, 'fail', 'bounds not declared (recommended)', 1)
        res['severity'] = 'warning'
        return res
    b = ctx.bounds()
    if b is None:
        return result(s, 'fail', f'bounds {raw!r} is not four comma-separated numbers', 1)
    w, so, e, n = b
    problems = bbox_problems(w, so, e, n, allow_antimeridian=False)
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', f'bounds {w},{so},{e},{n}')


@_needs_db
def _mb_center(ctx, s):
    raw = ctx.meta().get('center')
    if raw is None:
        return result(s, 'skip', 'center not declared')
    try:
        parts = [float(v) for v in str(raw).split(',')]
    except ValueError:
        return result(s, 'fail', f'center {raw!r} is not numeric', 1)
    if len(parts) != 3:
        return result(s, 'fail', f'center {raw!r} must be lon,lat,zoom', 1)
    lon, lat, z = parts
    problems = []
    b = ctx.bounds()
    if b and not (b[0] <= lon <= b[2] and b[1] <= lat <= b[3]):
        problems.append(f'center {lon},{lat} outside bounds')
    zmin, zmax = ctx.declared_zoom()
    if zmin is not None and zmax is not None and not (zmin <= z <= zmax):
        problems.append(f'center zoom {z:g} outside {zmin}..{zmax}')
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', f'center {raw}')


@_needs_db
def _mb_zoom_range(ctx, s):
    meta = ctx.meta()
    zmin, zmax = ctx.declared_zoom()
    problems = []
    for key, val in (('minzoom', zmin), ('maxzoom', zmax)):
        if key in meta and val is None:
            problems.append(f'{key} {meta[key]!r} is not an integer')
        elif val is not None and not 0 <= val <= MAX_ZOOM:
            problems.append(f'{key} {val} outside 0..{MAX_ZOOM}')
    if zmin is not None and zmax is not None and zmin > zmax:
        problems.append(f'minzoom {zmin} greater than maxzoom {zmax}')
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    if zmin is None and zmax is None:
        return result(s, 'skip', 'minzoom/maxzoom not declared')
    return result(s, 'pass', f'zoom {zmin}..{zmax}')


@_needs_tiles
def _mb_zoom_levels(ctx, s):
    present = [r[0] for r in ctx.con.execute(
        'SELECT DISTINCT zoom_level FROM tiles ORDER BY zoom_level').fetchall()]
    if not present:
        return result(s, 'fail', 'tiles table is empty', 1)
    zmin, zmax = ctx.declared_zoom()
    if zmin is None or zmax is None:
        return result(s, 'skip', f'zoom levels present: {present}; none declared to compare')
    declared = set(range(zmin, zmax + 1))
    missing = sorted(declared - set(present))
    extra = sorted(set(present) - declared)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f'declared but empty: {missing}')
        if extra:
            parts.append(f'present but outside minzoom..maxzoom: {extra}')
        return result(s, 'fail', '; '.join(parts), len(missing) + len(extra), missing + extra)
    return result(s, 'pass', f'zoom levels {zmin}..{zmax} all present')


@_needs_tiles
def _mb_tile_rows(ctx, s):
    rows = ctx.con.execute(
        'SELECT count(*) FROM tiles WHERE zoom_level < 0 OR zoom_level > ? '
        'OR tile_column < 0 OR tile_row < 0 '
        'OR tile_column >= (1 << zoom_level) OR tile_row >= (1 << zoom_level)',
        (MAX_ZOOM,),
    ).fetchone()[0]
    if rows:
        sample = ctx.con.execute(
            'SELECT zoom_level, tile_column, tile_row FROM tiles WHERE zoom_level < 0 OR zoom_level > ? '
            'OR tile_column < 0 OR tile_row < 0 '
            'OR tile_column >= (1 << zoom_level) OR tile_row >= (1 << zoom_level) LIMIT 10',
            (MAX_ZOOM,),
        ).fetchall()
        return result(s, 'fail', f'{rows} tile(s) with column/row outside 0..2^z-1',
                      rows, [list(r) for r in sample])
    return result(s, 'pass', 'all tile columns/rows within range')


@_needs_tiles
def _mb_tms_flip(ctx, s):
    b = ctx.bounds()
    if b is None or bbox_problems(*b, allow_antimeridian=False):
        return result(s, 'skip', 'no valid bounds to compare tile rows against')
    scheme = str(ctx.meta().get('scheme') or 'tms').strip().lower()
    w, so, e, n = b
    inside = flipped_inside = total = 0
    zooms = [r[0] for r in ctx.con.execute('SELECT DISTINCT zoom_level FROM tiles').fetchall()
             if r[0] is not None and 0 <= r[0] <= MAX_ZOOM]
    for z in zooms:
        x0, y_top = _lonlat_to_tile(w, n, z)
        x1, y_bottom = _lonlat_to_tile(e, so, z)
        m = (1 << z) - 1
        # Expected row range in the declared scheme, with one tile of slack.
        if scheme == 'xyz':
            r0, r1 = y_top, y_bottom
            f0, f1 = m - y_bottom, m - y_top
        else:
            r0, r1 = m - y_bottom, m - y_top
            f0, f1 = y_top, y_bottom
        x0, x1 = x0 - 1, x1 + 1
        q = ('SELECT count(*), '
             'sum(CASE WHEN tile_row BETWEEN ? AND ? THEN 1 ELSE 0 END), '
             'sum(CASE WHEN tile_row BETWEEN ? AND ? THEN 1 ELSE 0 END) '
             'FROM tiles WHERE zoom_level = ? AND tile_column BETWEEN ? AND ?')
        c, a, f = ctx.con.execute(q, (r0 - 1, r1 + 1, f0 - 1, f1 + 1, z, x0, x1)).fetchone()
        all_z = ctx.con.execute('SELECT count(*) FROM tiles WHERE zoom_level = ?', (z,)).fetchone()[0]
        total += all_z
        inside += a or 0
        flipped_inside += f or 0
    if total == 0:
        return result(s, 'skip', 'no tiles')
    outside = total - inside
    if outside == 0:
        return result(s, 'pass', f'all tile rows fall inside bounds using the {scheme} scheme')
    if flipped_inside > inside:
        other = 'XYZ' if scheme != 'xyz' else 'TMS'
        return result(s, 'fail', f'{outside} of {total} tiles fall outside bounds; rows look {other}-ordered '
                      f'(declared scheme {scheme}): likely missing y-flip', outside)
    return result(s, 'fail', f'{outside} of {total} tiles fall outside declared bounds', outside)


@_needs_tiles
def _mb_empty_tiles(ctx, s):
    n = ctx.con.execute(
        'SELECT count(*) FROM tiles WHERE tile_data IS NULL OR length(tile_data) = 0').fetchone()[0]
    if n:
        return result(s, 'fail', f'{n} empty tile(s) (NULL or zero-length tile_data)', n)
    return result(s, 'pass', 'no empty tiles')


@_needs_tiles
def _mb_tile_decode(ctx, s):
    fmt = ctx.fmt()
    if fmt not in _KNOWN_FORMATS:
        return result(s, 'skip', f'tile format {fmt or "unknown"} not decoded')
    bad, sample, decoded = 0, [], 0
    cur = ctx.con.execute(
        'SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles '
        'WHERE tile_data IS NOT NULL AND length(tile_data) > 0')
    total = 0
    for z, x, y, data in cur:
        total += 1
        data = bytes(data)
        if total <= ctx.max_decode:
            reason = _decode_tile_payload(data, fmt)
            decoded += 1
        else:  # header-only check beyond the decode cap
            reason = None
            if fmt == 'pbf' and not (data.startswith(_GZIP_MAGIC) or data.startswith(_ZLIB_HEADERS)
                                     or data[:1] == b'\x1a'):
                reason = 'not gzip, zlib or a raw MVT protobuf'
            elif fmt != 'pbf':
                reason = _decode_tile_payload(data[:16], fmt)
        if reason:
            bad += 1
            if len(sample) < 10:
                sample.append([z, x, y, reason])
    note = f' (fully decoded {decoded}, header-checked the rest)' if total > decoded else ''
    if bad:
        return result(s, 'fail', f'{bad} of {total} tile(s) are not decodable {fmt}{note}', bad, sample)
    return result(s, 'pass', f'{total} tile(s) decodable as {fmt}{note}')


@_needs_tiles
def _mb_duplicate_coords(ctx, s):
    n = ctx.con.execute(
        'SELECT coalesce(sum(c - 1), 0) FROM (SELECT count(*) AS c FROM tiles '
        'GROUP BY zoom_level, tile_column, tile_row HAVING c > 1)').fetchone()[0]
    if n:
        return result(s, 'fail', f'{n} duplicate tile(s) at the same zoom/column/row', n)
    return result(s, 'pass', 'no duplicate tile coordinates')


@_needs_tiles
def _mb_duplicate_content(ctx, s):
    n = ctx.con.execute(
        'SELECT coalesce(sum(c - 1), 0) FROM (SELECT count(*) AS c FROM tiles '
        'WHERE tile_data IS NOT NULL AND length(tile_data) > 0 '
        'GROUP BY tile_data HAVING c > 1)').fetchone()[0]
    if n:
        return result(s, 'fail', f'{n} tile(s) repeat the content of another tile '
                      '(could be deduplicated)', n)
    return result(s, 'pass', 'no duplicate tile content')


@_needs_db
def _mb_vector_layers(ctx, s):
    if ctx.fmt() != 'pbf':
        return result(s, 'skip', 'not a vector (pbf) tileset')
    raw = ctx.meta().get('json')
    if raw is None:
        return result(s, 'fail', "pbf tileset without 'json' metadata (vector_layers required)", 1)
    try:
        data = json.loads(raw)
    except ValueError as e:
        return result(s, 'fail', f"'json' metadata is not valid JSON: {e}", 1)
    layers = data.get('vector_layers') if isinstance(data, dict) else None
    if not isinstance(layers, list) or not layers:
        return result(s, 'fail', "'json' metadata has no vector_layers array", 1)
    bad = [i for i, lyr in enumerate(layers)
           if not isinstance(lyr, dict) or not isinstance(lyr.get('id'), str)
           or not isinstance(lyr.get('fields'), dict)]
    if bad:
        return result(s, 'fail', f'{len(bad)} vector_layers entr(y/ies) without string id and fields object',
                      len(bad), bad)
    return result(s, 'pass', f"{len(layers)} vector layer(s): {[lyr['id'] for lyr in layers][:10]}")


MBTILES_CHECKS = (
    spec('mbtiles.sqlite', 'Readable SQLite database', _mb_sqlite),
    spec('mbtiles.schema', 'metadata and tiles tables', _mb_schema),
    spec('mbtiles.metadata_required', 'Required metadata keys (name, format)', _mb_required),
    spec('mbtiles.format', 'Known tile format', _mb_format, 'warning'),
    spec('mbtiles.bounds', 'bounds valid', _mb_bounds),
    spec('mbtiles.center', 'center inside bounds and zoom range', _mb_center, 'warning'),
    spec('mbtiles.zoom_range', 'minzoom/maxzoom valid', _mb_zoom_range),
    spec('mbtiles.zoom_levels', 'Zoom levels present match declared', _mb_zoom_levels, 'warning'),
    spec('mbtiles.tile_rows', 'Tile column/row within range', _mb_tile_rows),
    spec('mbtiles.tms_flip', 'Tile rows consistent with TMS scheme and bounds', _mb_tms_flip, 'warning'),
    spec('mbtiles.empty_tiles', 'No empty tiles', _mb_empty_tiles, 'warning'),
    spec('mbtiles.tile_decode', 'Tiles decodable', _mb_tile_decode),
    spec('mbtiles.duplicate_coords', 'No duplicate tile coordinates', _mb_duplicate_coords),
    spec('mbtiles.duplicate_content', 'Duplicate tile content', _mb_duplicate_content, 'info'),
    spec('mbtiles.vector_layers', 'json metadata declares vector_layers', _mb_vector_layers),
)


def check_mbtiles(path, *, max_decode: int = DEFAULT_MAX_DECODE) -> dict:
    ctx = _MBTilesCtx(path, max_decode)
    try:
        checks = run_specs(MBTILES_CHECKS, ctx)
        info = {}
        if ctx.con is not None:
            info = {k: v for k, v in ctx.meta().items() if k != 'json'}
            if ctx.tiles_ok():
                info['tile_count'] = ctx.con.execute('SELECT count(*) FROM tiles').fetchone()[0]
    finally:
        if ctx.con is not None:
            ctx.con.close()
    return build_report(path, 'tiles', 'mbtiles', 'MBTiles tileset', checks, info)


# --------------------------------------------------------------------------- #
# PMTiles v3
# --------------------------------------------------------------------------- #

PMTILES_HEADER_LEN = 127
_HEADER_FMT = '<7sB' + 'Q' * 11 + 'BBBBBB' + 'iiii' + 'B' + 'ii'
COMPRESSION = {0: 'unknown', 1: 'none', 2: 'gzip', 3: 'brotli', 4: 'zstd'}
TILE_TYPES = {0: 'unknown', 1: 'mvt', 2: 'png', 3: 'jpeg', 4: 'webp', 5: 'avif'}
_MAX_DIR_ENTRIES = 10_000_000
_MAX_LEAF_DEPTH = 4


def parse_pmtiles_header(buf: bytes) -> dict:
    """Decode the fixed 127-byte PMTiles v3 header (no validation)."""
    vals = struct.unpack(_HEADER_FMT, buf[:PMTILES_HEADER_LEN])
    keys = ('magic', 'version', 'root_offset', 'root_length', 'metadata_offset', 'metadata_length',
            'leaf_offset', 'leaf_length', 'data_offset', 'data_length', 'addressed_tiles',
            'tile_entries', 'tile_contents', 'clustered', 'internal_compression',
            'tile_compression', 'tile_type', 'min_zoom', 'max_zoom', 'min_lon_e7', 'min_lat_e7',
            'max_lon_e7', 'max_lat_e7', 'center_zoom', 'center_lon_e7', 'center_lat_e7')
    return dict(zip(keys, vals))


def read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    """Read an unsigned LEB128 varint; returns (value, new_pos)."""
    shift = value = 0
    while True:
        if pos >= len(buf):
            raise ValueError('truncated varint')
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError('varint too long')


def decode_directory(buf: bytes) -> List[Tuple[int, int, int, int]]:
    """Decode a (decompressed) PMTiles directory into (tile_id, offset, length, run_length)."""
    n, pos = read_varint(buf, 0)
    if n > _MAX_DIR_ENTRIES:
        raise ValueError(f'directory claims {n} entries')
    ids, runs, lens, offs = [], [], [], []
    last = 0
    for _ in range(n):
        v, pos = read_varint(buf, pos)
        last += v
        ids.append(last)
    for _ in range(n):
        v, pos = read_varint(buf, pos)
        runs.append(v)
    for _ in range(n):
        v, pos = read_varint(buf, pos)
        lens.append(v)
    for i in range(n):
        v, pos = read_varint(buf, pos)
        if v == 0 and i > 0:
            offs.append(offs[i - 1] + lens[i - 1])
        else:
            offs.append(v - 1)
    if pos != len(buf):
        raise ValueError(f'{len(buf) - pos} trailing byte(s) after directory')
    return list(zip(ids, offs, lens, runs))


def decompress(data: bytes, compression: int) -> bytes:
    if compression == 1:
        return data
    if compression == 2:
        return gzip.decompress(data)
    if compression == 3:
        try:
            import brotli
        except ImportError as e:
            raise RuntimeError('brotli compression needs the optional brotli module') from e
        return brotli.decompress(data)
    if compression == 4:
        try:
            import zstandard
        except ImportError as e:
            raise RuntimeError('zstd compression needs the optional zstandard module') from e
        return zstandard.ZstdDecompressor().decompress(data)
    raise ValueError(f'unknown compression {compression}')


def tile_id_zoom(tile_id: int) -> int:
    """Zoom level of a PMTiles Hilbert tile id."""
    acc, z = 0, 0
    while z <= 32:
        size = 1 << (2 * z)
        if tile_id < acc + size:
            return z
        acc += size
        z += 1
    return z


class _PMTilesCtx:
    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        with open(self.path, 'rb') as fh:
            self.head = fh.read(PMTILES_HEADER_LEN)
        self.h = None
        if len(self.head) == PMTILES_HEADER_LEN:
            self.h = parse_pmtiles_header(self.head)
        self._root = None
        self._root_error = None
        self._entries = None
        self._entries_error = None

    def header_ok(self) -> bool:
        return self.h is not None and self.h['magic'] == b'PMTiles' and self.h['version'] == 3

    def sections_ok(self) -> bool:
        return self.header_ok() and not _section_problems(self)

    def read(self, offset, length) -> bytes:
        with open(self.path, 'rb') as fh:
            fh.seek(offset)
            return fh.read(length)

    def root(self):
        if self._root is None and self._root_error is None:
            try:
                raw = self.read(self.h['root_offset'], self.h['root_length'])
                self._root = decode_directory(decompress(raw, self.h['internal_compression']))
            except Exception as e:  # noqa: BLE001
                self._root_error = str(e)
        return self._root

    def all_entries(self):
        """(tile_entries, leaf_problems) after following leaf directories."""
        if self._entries is None and self._entries_error is None:
            tiles, problems = [], []
            self._walk(self.root() or [], 0, tiles, problems, 'root')
            self._entries = (tiles, problems)
        return self._entries

    def _walk(self, entries, depth, tiles, problems, where):
        h = self.h
        for tid, off, length, run in entries:
            if run > 0:
                tiles.append((tid, off, length, run))
                continue
            if depth >= _MAX_LEAF_DEPTH:
                problems.append(f'{where}: leaf directories nested deeper than {_MAX_LEAF_DEPTH}')
                return
            if off + length > h['leaf_length']:
                problems.append(f'{where}: leaf pointer at tile id {tid} outside the leaf section')
                continue
            try:
                raw = self.read(h['leaf_offset'] + off, length)
                leaf = decode_directory(decompress(raw, h['internal_compression']))
            except Exception as e:  # noqa: BLE001
                problems.append(f'{where}: leaf directory at offset {off} unreadable: {e}')
                continue
            self._walk(leaf, depth + 1, tiles, problems, f'leaf@{off}')


def _needs_header(func):
    def wrapper(ctx, s):
        if not ctx.header_ok():
            return result(s, 'skip', 'no valid PMTiles v3 header')
        return func(ctx, s)
    return wrapper


def _needs_sections(func):
    def wrapper(ctx, s):
        if not ctx.sections_ok():
            return result(s, 'skip', 'header sections are out of range')
        return func(ctx, s)
    return wrapper


def _pm_header(ctx, s):
    if len(ctx.head) < PMTILES_HEADER_LEN:
        return result(s, 'fail', f'file is {ctx.size} bytes; shorter than the 127-byte header', 1)
    if ctx.h['magic'] != b'PMTiles':
        return result(s, 'fail', f"bad magic {ctx.h['magic']!r} (expected b'PMTiles')", 1)
    if ctx.h['version'] != 3:
        return result(s, 'fail', f"unsupported spec version {ctx.h['version']} (expected 3)", 1)
    return result(s, 'pass', 'PMTiles v3 header')


def _section_problems(ctx) -> List[str]:
    h, size = ctx.h, ctx.size
    problems = []
    for name in ('root', 'metadata', 'leaf', 'data'):
        off, length = h[f'{name}_offset'], h[f'{name}_length']
        if off < PMTILES_HEADER_LEN and length:
            problems.append(f'{name} section offset {off} overlaps the header')
        if off + length > size:
            problems.append(f'{name} section [{off}, {off + length}) beyond file size {size}')
    if h['root_length'] == 0:
        problems.append('root directory length is 0')
    if h['root_offset'] + h['root_length'] > 16384:
        problems.append('header and root directory exceed the first 16 KiB')
    return problems


@_needs_header
def _pm_sections(ctx, s):
    problems = _section_problems(ctx)
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', 'all section offsets/lengths within the file')


@_needs_header
def _pm_zoom(ctx, s):
    h = ctx.h
    problems = []
    if h['min_zoom'] > h['max_zoom']:
        problems.append(f"min_zoom {h['min_zoom']} greater than max_zoom {h['max_zoom']}")
    if h['max_zoom'] > MAX_ZOOM:
        problems.append(f"max_zoom {h['max_zoom']} above {MAX_ZOOM}")
    if not h['min_zoom'] <= h['center_zoom'] <= h['max_zoom']:
        problems.append(f"center_zoom {h['center_zoom']} outside {h['min_zoom']}..{h['max_zoom']}")
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', f"zoom {h['min_zoom']}..{h['max_zoom']}")


@_needs_header
def _pm_bounds(ctx, s):
    h = ctx.h
    w, so, e, n = (h[k] / 1e7 for k in ('min_lon_e7', 'min_lat_e7', 'max_lon_e7', 'max_lat_e7'))
    problems = bbox_problems(w, so, e, n, allow_antimeridian=False)
    clon, clat = h['center_lon_e7'] / 1e7, h['center_lat_e7'] / 1e7
    if not problems and not (w <= clon <= e and so <= clat <= n):
        problems.append(f'center {clon},{clat} outside bounds')
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', f'bounds {w},{so},{e},{n}')


@_needs_header
def _pm_tile_type(ctx, s):
    t = ctx.h['tile_type']
    if t not in TILE_TYPES:
        return result(s, 'fail', f'unknown tile type {t}', 1)
    return result(s, 'pass', f'tile type {TILE_TYPES[t]}')


@_needs_header
def _pm_compression(ctx, s):
    h = ctx.h
    problems = []
    if h['internal_compression'] not in COMPRESSION or h['internal_compression'] == 0:
        problems.append(f"internal compression {h['internal_compression']} is unknown")
    if h['tile_compression'] not in COMPRESSION:
        problems.append(f"tile compression {h['tile_compression']} is invalid")
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', f"internal {COMPRESSION[h['internal_compression']]}, "
                  f"tiles {COMPRESSION[h['tile_compression']]}")


@_needs_sections
def _pm_root(ctx, s):
    root = ctx.root()
    if root is None:
        if 'optional' in (ctx._root_error or ''):
            return result(s, 'skip', ctx._root_error)
        return result(s, 'fail', f'root directory unreadable: {ctx._root_error}', 1)
    if not root:
        return result(s, 'fail', 'root directory has no entries', 1)
    return result(s, 'pass', f'root directory with {len(root)} entr(y/ies)')


@_needs_sections
def _pm_entries(ctx, s):
    if not ctx.root():
        return result(s, 'skip', 'root directory unavailable')
    h = ctx.h
    problems = []
    tiles, leaf_problems = ctx.all_entries()
    problems.extend(leaf_problems)
    # Leaf directories are walked in order, so a correctly built archive yields
    # globally increasing tile ids.
    prev = -1
    unsorted = 0
    for tid, _, _, _ in tiles:
        if tid <= prev:
            unsorted += 1
        prev = tid
    if unsorted:
        problems.append(f'{unsorted} entr(y/ies) not in strictly increasing tile id order')
    outside = [tid for tid, off, length, _ in tiles if off + length > h['data_length']]
    if outside:
        problems.append(f'{len(outside)} tile entr(y/ies) extend beyond the tile data section')
    zero = [tid for tid, _, length, _ in tiles if length == 0]
    if zero:
        problems.append(f'{len(zero)} tile entr(y/ies) with zero length')
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems[:10])
    return result(s, 'pass', f'{len(tiles)} tile entr(y/ies) sorted and within the data section')


@_needs_sections
def _pm_tile_zoom(ctx, s):
    if not ctx.root():
        return result(s, 'skip', 'root directory unavailable')
    tiles, _ = ctx.all_entries()
    h = ctx.h
    bad = 0
    for tid, _, _, run in tiles:
        z0 = tile_id_zoom(tid)
        z1 = tile_id_zoom(tid + max(run, 1) - 1)
        if z0 < h['min_zoom'] or z1 > h['max_zoom']:
            bad += 1
    if bad:
        return result(s, 'fail', f"{bad} tile entr(y/ies) outside zoom {h['min_zoom']}..{h['max_zoom']}", bad)
    return result(s, 'pass', 'all tiles within the header zoom range')


@_needs_sections
def _pm_counts(ctx, s):
    if not ctx.root():
        return result(s, 'skip', 'root directory unavailable')
    tiles, _ = ctx.all_entries()
    h = ctx.h
    actual = {
        'addressed_tiles': sum(run for _, _, _, run in tiles),
        'tile_entries': len(tiles),
        'tile_contents': len({off for _, off, _, _ in tiles}),
    }
    mismatches = [f'{k} header {h[k]} vs directory {v}' for k, v in actual.items()
                  if h[k] != 0 and h[k] != v]
    if mismatches:
        return result(s, 'fail', '; '.join(mismatches), len(mismatches), mismatches)
    return result(s, 'pass', ', '.join(f'{k}={v}' for k, v in actual.items()))


@_needs_sections
def _pm_metadata(ctx, s):
    h = ctx.h
    if h['metadata_length'] == 0:
        return result(s, 'fail', 'no JSON metadata section', 1)
    try:
        raw = decompress(ctx.read(h['metadata_offset'], h['metadata_length']), h['internal_compression'])
        meta = json.loads(raw)
    except RuntimeError as e:
        return result(s, 'skip', str(e))
    except Exception as e:  # noqa: BLE001
        return result(s, 'fail', f'metadata is not readable JSON: {e}', 1)
    if not isinstance(meta, dict):
        return result(s, 'fail', 'metadata JSON is not an object', 1)
    ctx.meta = meta
    return result(s, 'pass', f'metadata JSON with {len(meta)} key(s)')


@_needs_sections
def _pm_vector_layers(ctx, s):
    h = ctx.h
    if h['tile_type'] != 1:
        return result(s, 'skip', 'not an MVT tileset')
    meta = getattr(ctx, 'meta', None)
    if not isinstance(meta, dict):
        return result(s, 'skip', 'metadata unavailable')
    layers = meta.get('vector_layers')
    if not isinstance(layers, list) or not layers:
        return result(s, 'fail', 'MVT tileset metadata has no vector_layers', 1)
    bad = [i for i, lyr in enumerate(layers) if not isinstance(lyr, dict) or not isinstance(lyr.get('id'), str)]
    if bad:
        return result(s, 'fail', f'{len(bad)} vector_layers entr(y/ies) without a string id', len(bad), bad)
    return result(s, 'pass', f'{len(layers)} vector layer(s)')


PMTILES_CHECKS = (
    spec('pmtiles.header', 'PMTiles v3 header', _pm_header),
    spec('pmtiles.sections', 'Section offsets within file', _pm_sections),
    spec('pmtiles.zoom', 'Zoom range valid', _pm_zoom),
    spec('pmtiles.bounds', 'Bounds and center valid', _pm_bounds),
    spec('pmtiles.tile_type', 'Known tile type', _pm_tile_type),
    spec('pmtiles.compression', 'Known compression', _pm_compression),
    spec('pmtiles.root_directory', 'Root directory decodes', _pm_root),
    spec('pmtiles.entries', 'Directory entries sorted and in range', _pm_entries),
    spec('pmtiles.tile_zoom', 'Tiles within header zoom range', _pm_tile_zoom, 'warning'),
    spec('pmtiles.counts', 'Header tile counts match directories', _pm_counts, 'warning'),
    spec('pmtiles.metadata', 'JSON metadata readable', _pm_metadata),
    spec('pmtiles.vector_layers', 'MVT metadata declares vector_layers', _pm_vector_layers, 'warning'),
)


def check_pmtiles(path) -> dict:
    ctx = _PMTilesCtx(path)
    checks = run_specs(PMTILES_CHECKS, ctx)
    info = {}
    if ctx.h is not None and ctx.header_ok():
        info = {k: (v.decode('latin-1') if isinstance(v, bytes) else v) for k, v in ctx.h.items()}
        info['tile_type_name'] = TILE_TYPES.get(ctx.h['tile_type'])
        info['tile_compression_name'] = COMPRESSION.get(ctx.h['tile_compression'])
    return build_report(path, 'tiles', 'pmtiles', 'PMTiles v3 archive', checks, info)


def check_tiles(path, *, max_decode: int = DEFAULT_MAX_DECODE) -> dict:
    """Validate an MBTiles or PMTiles archive (format detected from magic bytes)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'file not found: {p}')
    fmt = detect_tile_format(p)
    if fmt == 'pmtiles':
        return check_pmtiles(p)
    if fmt == 'mbtiles':
        return check_mbtiles(p, max_decode=max_decode)
    s = spec('tiles.format', 'Recognized tile archive', None)
    res = result(s, 'fail', 'not a PMTiles or MBTiles (SQLite) file', 1)
    return build_report(p, 'tiles', 'unknown', 'Unrecognized tile archive', {res['check_id']: res})

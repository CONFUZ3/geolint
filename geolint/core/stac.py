"""
Structural STAC validation for GeoLint (no network, no jsonschema).

Validates the core SpatioTemporal Asset Catalog structure of an Item,
Collection or Catalog: required fields, ``type``, ``stac_version``, ``id``,
GeoJSON geometry and bbox agreement, datetime rules, links and assets, and the
Collection extent shape. Extension schemas are not fetched or validated.

When ``pystac`` is installed an extra warning-level check confirms pystac can
deserialize the object; pystac is never required.

Results use the profile result shape (see :mod:`geolint.core.metadata`).
"""

import datetime as _dt
import json
import math
import re
from pathlib import Path
from typing import List, Optional, Tuple

from geolint.core.metadata import (
    build_report,
    bbox_problems,
    result,
    run_specs,
    spec,
)

DEFAULT_BBOX_GEOMETRY_TOLERANCE = 1e-6

_SEMVER_RE = re.compile(r'^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$')
_RFC3339_RE = re.compile(
    r'^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2}):(\d{2})(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$'
)
_GEOJSON_TYPES = {'Point', 'MultiPoint', 'LineString', 'MultiLineString',
                  'Polygon', 'MultiPolygon', 'GeometryCollection'}

_TYPE_NAMES = {'Feature': 'item', 'Collection': 'collection', 'Catalog': 'catalog'}
_TITLES = {
    'item': 'STAC Item', 'collection': 'STAC Collection', 'catalog': 'STAC Catalog',
}


def detect_stac_type(data) -> Optional[str]:
    """Return 'item' | 'collection' | 'catalog' for STAC-looking JSON, else None."""
    if not isinstance(data, dict):
        return None
    t = data.get('type')
    looks_stac = 'stac_version' in data or 'links' in data
    if t == 'Feature' and (looks_stac or 'assets' in data):
        return 'item'
    if t in ('Collection', 'Catalog') and looks_stac:
        return _TYPE_NAMES[t]
    # Pre-1.0 catalogs/collections had no 'type'; infer from shape.
    if t is None and 'stac_version' in data:
        return 'collection' if 'extent' in data else 'catalog'
    return None


def parse_rfc3339(value) -> Optional[_dt.datetime]:
    """Parse an RFC 3339 date-time (timezone required); None when invalid."""
    if not isinstance(value, str):
        return None
    m = _RFC3339_RE.match(value.strip())
    if not m:
        return None
    text = value.strip().replace('z', 'Z').replace('t', 'T').replace(' ', 'T')
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    frac = m.group(7)
    if frac and len(frac) > 7:  # fromisoformat accepts at most microseconds
        text = text.replace(frac, frac[:7])
    try:
        return _dt.datetime.fromisoformat(text)
    except ValueError:
        return None


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _bbox_2d(bbox) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(bbox, list) or len(bbox) not in (4, 6) or not all(_is_number(v) for v in bbox):
        return None
    if len(bbox) == 6:
        return (bbox[0], bbox[1], bbox[3], bbox[4])
    return tuple(bbox)


def _bbox_issue(bbox) -> List[str]:
    if not isinstance(bbox, list) or len(bbox) not in (4, 6):
        return ['bbox must be an array of 4 or 6 numbers']
    if not all(_is_number(v) for v in bbox):
        return ['bbox values must be finite numbers']
    if len(bbox) == 6 and bbox[2] > bbox[5]:
        return [f'minimum elevation {bbox[2]} greater than maximum {bbox[5]}']
    w, s, e, n = _bbox_2d(bbox)
    return bbox_problems(w, s, e, n)


def declared_bbox(data) -> Optional[Tuple[float, float, float, float]]:
    """The (w, s, e, n) a STAC object declares, for dataset consistency checks."""
    if not isinstance(data, dict):
        return None
    if data.get('type') == 'Feature':
        return _bbox_2d(data.get('bbox'))
    try:
        return _bbox_2d(data['extent']['spatial']['bbox'][0])
    except (KeyError, IndexError, TypeError):
        return None


def declared_epsg(data) -> Optional[int]:
    """EPSG code declared by the projection extension (proj:epsg / proj:code)."""
    if not isinstance(data, dict):
        return None
    props = data.get('properties') if data.get('type') == 'Feature' else data.get('summaries')
    props = props if isinstance(props, dict) else {}
    epsg = props.get('proj:epsg')
    if isinstance(epsg, list):
        epsg = epsg[0] if epsg else None
    if isinstance(epsg, int) and not isinstance(epsg, bool):
        return epsg
    code = props.get('proj:code')
    if isinstance(code, list):
        code = code[0] if code else None
    if isinstance(code, str) and code.upper().startswith('EPSG:'):
        try:
            return int(code.split(':', 1)[1])
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- #
# Checks (ctx is the parsed JSON dict)
# --------------------------------------------------------------------------- #


def _type(d, s):
    expected = {'item': 'Feature', 'collection': 'Collection', 'catalog': 'Catalog'}[d['_kind']]
    t = d.get('type')
    if t != expected:
        return result(s, 'fail', f'type must be {expected!r}; found {t!r}', 1)
    return result(s, 'pass', f'type {t}')


def _stac_version(d, s):
    v = d.get('stac_version')
    if v is None:
        return result(s, 'fail', 'stac_version is missing', 1)
    if not isinstance(v, str) or not _SEMVER_RE.match(v):
        return result(s, 'fail', f'stac_version {v!r} is not a semantic version string', 1)
    return result(s, 'pass', f'stac_version {v}')


def _id(d, s):
    v = d.get('id')
    if not isinstance(v, str) or not v.strip():
        return result(s, 'fail', 'id must be a non-empty string', 1)
    return result(s, 'pass', f'id {v}')


def _extensions(d, s):
    ext = d.get('stac_extensions')
    if ext is None:
        return result(s, 'pass', 'no stac_extensions declared')
    if not isinstance(ext, list):
        return result(s, 'fail', 'stac_extensions must be an array', 1)
    bad = [e for e in ext if not isinstance(e, str) or not e.strip()]
    if bad:
        return result(s, 'fail', f'{len(bad)} stac_extensions entr(y/ies) are not strings', len(bad))
    not_url = [e for e in ext if not re.match(r'^https?://', e)]
    if not_url:
        return result(s, 'fail', f'stac_extensions should be schema URLs: {not_url}', len(not_url),
                      not_url[:10])
    return result(s, 'pass', f'{len(ext)} extension(s)')


def _links(d, s):
    links = d.get('links')
    if links is None:
        return result(s, 'fail', 'links is missing', 1)
    if not isinstance(links, list):
        return result(s, 'fail', 'links must be an array', 1)
    bad = [i for i, ln in enumerate(links)
           if not isinstance(ln, dict)
           or not isinstance(ln.get('rel'), str) or not ln.get('rel')
           or not isinstance(ln.get('href'), str) or not ln.get('href')]
    if bad:
        return result(s, 'fail', f'{len(bad)} link(s) without a string rel and href', len(bad), bad[:10])
    return result(s, 'pass', f'{len(links)} link(s)')


def _assets(d, s):
    assets = d.get('assets')
    if assets is None:
        if d['_kind'] == 'item':
            return result(s, 'fail', 'assets is missing', 1)
        return result(s, 'skip', 'no assets')
    if not isinstance(assets, dict):
        return result(s, 'fail', 'assets must be an object keyed by asset name', 1)
    bad = [k for k, a in assets.items()
           if not isinstance(a, dict) or not isinstance(a.get('href'), str) or not a.get('href')]
    if bad:
        return result(s, 'fail', f'{len(bad)} asset(s) without a string href: {bad[:10]}', len(bad),
                      bad[:10])
    return result(s, 'pass', f'{len(assets)} asset(s)')


def _description(d, s):
    v = d.get('description')
    if not isinstance(v, str) or not v.strip():
        return result(s, 'fail', 'description must be a non-empty string', 1)
    return result(s, 'pass', 'description present')


def _license(d, s):
    v = d.get('license')
    if not isinstance(v, str) or not v.strip():
        return result(s, 'fail', 'license must be a non-empty string (SPDX id, "other" or "various")', 1)
    return result(s, 'pass', f'license {v}')


def _geometry(d, s):
    if 'geometry' not in d:
        return result(s, 'fail', 'geometry is missing (use null for no geometry)', 1)
    g = d['geometry']
    if g is None:
        return result(s, 'pass', 'geometry is null')
    if not isinstance(g, dict) or g.get('type') not in _GEOJSON_TYPES:
        found = g.get('type') if isinstance(g, dict) else g
        return result(s, 'fail', f'geometry is not a GeoJSON geometry (type {found!r})', 1)
    try:
        from shapely.geometry import shape
        geom = shape(g)
    except Exception as e:  # noqa: BLE001
        return result(s, 'fail', f'geometry cannot be parsed: {e}', 1)
    if geom.is_empty:
        return result(s, 'fail', 'geometry is empty', 1)
    if not geom.is_valid:
        from shapely.validation import explain_validity
        return result(s, 'fail', f'geometry is invalid: {explain_validity(geom)}', 1)
    return result(s, 'pass', f"valid {g['type']}")


def _bbox(d, s):
    g = d.get('geometry')
    bbox = d.get('bbox')
    if bbox is None:
        if g is not None:
            return result(s, 'fail', 'bbox is required when geometry is not null', 1)
        return result(s, 'pass', 'no bbox (geometry is null)')
    problems = _bbox_issue(bbox)
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    if not isinstance(g, dict):
        return result(s, 'pass', 'bbox valid')
    try:
        from shapely.geometry import shape
        geom = shape(g)
    except Exception:  # noqa: BLE001
        return result(s, 'skip', 'geometry unparsable; bbox not compared')
    if geom.is_empty:
        return result(s, 'skip', 'geometry empty; bbox not compared')
    w, so, e, n = _bbox_2d(bbox)
    gw, gs, ge, gn = geom.bounds
    tol = d.get('_tolerance', DEFAULT_BBOX_GEOMETRY_TOLERANCE)
    if w > e:  # antimeridian bbox: compare latitudes only
        diffs = {'south': abs(so - gs), 'north': abs(n - gn)}
    else:
        diffs = {'west': abs(w - gw), 'south': abs(so - gs), 'east': abs(e - ge), 'north': abs(n - gn)}
    off = {k: v for k, v in diffs.items() if v > tol}
    if off:
        detail = ', '.join(f'{k} off by {v:.6g}' for k, v in off.items())
        return result(s, 'fail', f'bbox does not match geometry bounds ({detail})', len(off), sorted(off))
    return result(s, 'pass', 'bbox matches geometry bounds')


def _properties(d, s):
    p = d.get('properties')
    if not isinstance(p, dict):
        return result(s, 'fail', 'properties must be an object', 1)
    return result(s, 'pass', f'{len(p)} propert(y/ies)')


def _datetime(d, s):
    p = d.get('properties')
    if not isinstance(p, dict):
        return result(s, 'skip', 'properties missing')
    if 'datetime' not in p:
        return result(s, 'fail', 'properties.datetime is required (null allowed with start/end_datetime)', 1)
    problems = []
    dt = p.get('datetime')
    if dt is not None and parse_rfc3339(dt) is None:
        problems.append(f'datetime {dt!r} is not RFC 3339')
    start, end = p.get('start_datetime'), p.get('end_datetime')
    if dt is None and (start is None or end is None):
        problems.append('datetime is null but start_datetime and end_datetime are not both set')
    ps = pe = None
    if start is not None:
        ps = parse_rfc3339(start)
        if ps is None:
            problems.append(f'start_datetime {start!r} is not RFC 3339')
    if end is not None:
        pe = parse_rfc3339(end)
        if pe is None:
            problems.append(f'end_datetime {end!r} is not RFC 3339')
    if ps and pe and ps > pe:
        problems.append('start_datetime is after end_datetime')
    for key in ('created', 'updated'):
        if p.get(key) is not None and parse_rfc3339(p[key]) is None:
            problems.append(f'{key} {p[key]!r} is not RFC 3339')
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    return result(s, 'pass', f'datetime {dt}' if dt else f'range {start} to {end}')


def _collection_link(d, s):
    links = d.get('links') if isinstance(d.get('links'), list) else []
    has_link = any(isinstance(ln, dict) and ln.get('rel') == 'collection' for ln in links)
    col = d.get('collection')
    if has_link and not (isinstance(col, str) and col):
        return result(s, 'fail', "a rel='collection' link exists but the collection field is missing", 1)
    if col is not None and not isinstance(col, str):
        return result(s, 'fail', 'collection must be a string', 1)
    return result(s, 'pass', f'collection {col}' if col else 'no parent collection')


def _extent(d, s):
    ext = d.get('extent')
    if not isinstance(ext, dict):
        return result(s, 'fail', 'extent must be an object with spatial and temporal members', 1)
    problems = []
    spatial = ext.get('spatial')
    if not isinstance(spatial, dict) or not isinstance(spatial.get('bbox'), list) or not spatial['bbox']:
        problems.append('extent.spatial.bbox must be a non-empty array of bboxes')
    else:
        for i, bb in enumerate(spatial['bbox']):
            for p in _bbox_issue(bb):
                problems.append(f'spatial.bbox[{i}]: {p}')
    temporal = ext.get('temporal')
    if not isinstance(temporal, dict) or not isinstance(temporal.get('interval'), list) \
            or not temporal['interval']:
        problems.append('extent.temporal.interval must be a non-empty array of intervals')
    else:
        for i, iv in enumerate(temporal['interval']):
            if not isinstance(iv, list) or len(iv) != 2:
                problems.append(f'temporal.interval[{i}] must be [start, end]')
                continue
            if iv[0] is None and iv[1] is None:
                problems.append(f'temporal.interval[{i}] has both ends open (null)')
            parsed = []
            for v in iv:
                if v is None:
                    parsed.append(None)
                    continue
                pv = parse_rfc3339(v)
                if pv is None:
                    problems.append(f'temporal.interval[{i}] value {v!r} is not RFC 3339')
                parsed.append(pv)
            if len(parsed) == 2 and parsed[0] and parsed[1] and parsed[0] > parsed[1]:
                problems.append(f'temporal.interval[{i}] start is after end')
    if problems:
        return result(s, 'fail', '; '.join(problems[:5]), len(problems), problems[:10])
    return result(s, 'pass', f"{len(spatial['bbox'])} bbox(es), {len(temporal['interval'])} interval(s)")


def _pystac(d, s):
    try:
        import pystac
    except ImportError:
        return result(s, 'skip', 'pystac not installed (optional)')
    data = {k: v for k, v in d.items() if not k.startswith('_')}
    try:
        pystac.read_dict(data)
    except Exception as e:  # noqa: BLE001
        return result(s, 'fail', f'pystac could not read the object: {e}', 1)
    return result(s, 'pass', 'pystac reads the object')


_COMMON = (
    spec('stac.type', 'type field correct', _type),
    spec('stac.stac_version', 'stac_version is a semantic version', _stac_version),
    spec('stac.id', 'id is a non-empty string', _id),
    spec('stac.extensions', 'stac_extensions are schema URLs', _extensions, 'warning'),
    spec('stac.links', 'links have rel and href', _links),
)

ITEM_CHECKS = _COMMON + (
    spec('stac.geometry', 'geometry is valid GeoJSON or null', _geometry),
    spec('stac.bbox', 'bbox valid and consistent with geometry', _bbox),
    spec('stac.properties', 'properties is an object', _properties),
    spec('stac.datetime', 'datetime or start/end_datetime valid', _datetime),
    spec('stac.assets', 'assets have href', _assets),
    spec('stac.collection', 'collection field matches collection link', _collection_link, 'warning'),
    spec('stac.pystac', 'pystac can read the object (optional)', _pystac, 'warning'),
)

COLLECTION_CHECKS = _COMMON + (
    spec('stac.description', 'description present', _description),
    spec('stac.license', 'license present', _license),
    spec('stac.extent', 'extent has valid spatial and temporal members', _extent),
    spec('stac.assets', 'assets have href', _assets),
    spec('stac.pystac', 'pystac can read the object (optional)', _pystac, 'warning'),
)

CATALOG_CHECKS = _COMMON + (
    spec('stac.description', 'description present', _description),
    spec('stac.pystac', 'pystac can read the object (optional)', _pystac, 'warning'),
)

_CHECKS = {'item': ITEM_CHECKS, 'collection': COLLECTION_CHECKS, 'catalog': CATALOG_CHECKS}


def check_stac_dict(data, *, path=None, kind: str = None,
                    tolerance: float = DEFAULT_BBOX_GEOMETRY_TOLERANCE) -> dict:
    """Validate a parsed STAC object; returns a metadata report."""
    kind = kind or detect_stac_type(data)
    if kind is None:
        parse = spec('metadata.parse', 'Metadata file is readable and recognized', None)
        res = result(parse, 'fail', 'not a STAC Item, Collection or Catalog', 1)
        return build_report(path, 'metadata', 'unknown', 'Unrecognized metadata', {res['check_id']: res})
    ctx = dict(data)
    ctx['_kind'] = kind
    ctx['_tolerance'] = tolerance
    checks = run_specs(_CHECKS[kind], ctx)
    info = {'id': data.get('id'), 'stac_version': data.get('stac_version')}
    return build_report(path, 'metadata', f'stac-{kind}', _TITLES[kind], checks, info)


def check_stac(path) -> dict:
    """Validate a STAC JSON file on disk."""
    with open(Path(path), 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    return check_stac_dict(data, path=path)

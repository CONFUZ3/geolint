"""
Per-feature exceptions: accept individual flagged features with a recorded reason.

A baseline (``geolint.core.findings``) suppresses whole findings by fingerprint.
Exceptions are finer grained: each entry accepts ONE feature for ONE check, so
the rest of that check keeps gating CI. Entries live in a JSON file (default
``.geolint-exceptions.json``)::

    {
      "version": 1,
      "id_column": "parcel_id",
      "exceptions": [
        {"check_id": "slivers", "feature": "id:parcel_id=42",
         "reason": "Survey artefact, accepted by GIS lead",
         "author": "dana", "created": "2026-11-02", "expires": "2027-06-30"}
      ]
    }

Feature keys
------------
* ``id:<column>=<value>``: the value of an identifier column. Preferred when an
  id column is configured, because it survives edits to the geometry.
* ``geom:<hash>``: a hash of the normalized geometry WKB. Survives row
  reordering and attribute edits. Identical geometries get ``#2``, ``#3``...
  suffixes in row order (the same is done for repeated id values).
* ``row:<n>``: the 0-based row position. Last resort, used only for null/empty
  geometries without an id value.

Matching
--------
During validation every active (non-expired) entry is resolved to a row of the
loaded data. For per-feature checks, GeoLint re-evaluates the check on exactly
that row, so an exception works even when the row is not among the capped
sample locations of a finding. The finding's count drops by the number of
excepted units (features, or overlap pairs / dangling endpoints / pseudo-nodes
for the checks that count those), excepted rows are removed from
``locations``, and a finding whose count reaches zero is dropped.

Expired entries are ignored and reported as an ``exception_expired`` finding
(warning by default). Entries that no longer match a flagged feature are
reported as ``exception_stale`` (info by default); ``geolint exceptions prune``
removes them.
"""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely
from shapely import STRtree

DEFAULT_EXCEPTIONS_FILE = '.geolint-exceptions.json'
FILE_VERSION = 1
KEY_PREFIXES = ('id:', 'geom:', 'row:')

# Checks that report per-dataset facts rather than features; a per-feature
# exception can never match them (use a baseline instead).
UNSUPPORTED_CHECKS = frozenset({
    'mixed_types', 'crs_missing', 'null_attributes', 'shapefile_field_names',
    'coverage_gaps', 'exception_expired', 'exception_stale',
})

_ORIGINAL_ROWS_ATTR = 'geolint_original_rows'


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def empty_exceptions() -> Dict:
    """A new, empty exceptions document."""
    return {'version': FILE_VERSION, 'id_column': None, 'exceptions': []}


def parse_date(value) -> Optional[date]:
    """Parse a YYYY-MM-DD string (or date) into a date; None passes through."""
    if value is None or value == '':
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"invalid date '{value}' (expected YYYY-MM-DD)") from exc


def _validate_entry(entry, i: int) -> Dict:
    if not isinstance(entry, dict):
        raise ValueError(f"exception #{i} is not an object")
    for field in ('check_id', 'feature', 'reason'):
        if not str(entry.get(field) or '').strip():
            raise ValueError(f"exception #{i} is missing required field '{field}'")
    parse_date(entry.get('expires'))
    parse_date(entry.get('created'))
    return entry


def load_exceptions(path) -> Dict:
    """
    Load an exceptions file. A missing file yields an empty document.

    Raises:
        ValueError: If the file is not a valid exceptions document.
    """
    path = Path(path)
    if not path.exists():
        return empty_exceptions()
    with open(path, 'r', encoding='utf-8') as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"exceptions file is not valid JSON: {exc}") from exc
    if isinstance(data, list):
        data = {'exceptions': data}
    if not isinstance(data, dict) or not isinstance(data.get('exceptions', []), list):
        raise ValueError("exceptions file must be an object with an 'exceptions' list")
    doc = empty_exceptions()
    doc['id_column'] = data.get('id_column')
    doc['exceptions'] = [_validate_entry(e, i) for i, e in enumerate(data.get('exceptions', []))]
    return doc


def save_exceptions(path, doc: Dict) -> Path:
    """Write an exceptions document (stable, human-diffable JSON)."""
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        'version': FILE_VERSION,
        'id_column': doc.get('id_column'),
        'exceptions': list(doc.get('exceptions', [])),
    }
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, default=str)
        fh.write('\n')
    return path


def new_entry(check_id: str, feature: str, reason: str, *, author: str = None,
              expires=None, created=None) -> Dict:
    """Build a validated exception entry."""
    reason = (reason or '').strip()
    if not reason:
        raise ValueError("a reason is required")
    entry = {
        'check_id': str(check_id),
        'feature': str(feature),
        'reason': reason,
        'author': author or None,
        'created': (parse_date(created) or date.today()).isoformat(),
        'expires': parse_date(expires).isoformat() if expires else None,
    }
    return entry


def add_entry(doc: Dict, entry: Dict) -> Tuple[str, int]:
    """
    Add an entry, replacing an existing one for the same check and feature.

    Returns ('added' | 'updated', index).
    """
    items = doc.setdefault('exceptions', [])
    for i, existing in enumerate(items):
        if existing.get('check_id') == entry['check_id'] and existing.get('feature') == entry['feature']:
            items[i] = entry
            return 'updated', i
    items.append(entry)
    return 'added', len(items) - 1


def remove_entries(doc: Dict, *, index: int = None, check_id: str = None,
                   feature: str = None) -> List[Dict]:
    """Remove entries by list index, or by check id and/or feature key."""
    items = doc.get('exceptions', [])
    if index is not None:
        if not 0 <= index < len(items):
            raise IndexError(f"no exception at index {index} (file has {len(items)})")
        return [items.pop(index)]
    if check_id is None and feature is None:
        raise ValueError("give an index, or a check id and/or feature key")
    keep, removed = [], []
    for e in items:
        hit = ((check_id is None or e.get('check_id') == check_id)
               and (feature is None or e.get('feature') == feature))
        (removed if hit else keep).append(e)
    doc['exceptions'] = keep
    return removed


def is_expired(entry: Dict, today: date = None) -> bool:
    """True when the entry has an expiry date before ``today`` (valid through that day)."""
    exp = parse_date(entry.get('expires'))
    return exp is not None and exp < (today or date.today())


# ---------------------------------------------------------------------------
# Config / path resolution
# ---------------------------------------------------------------------------

def exceptions_settings(config) -> Dict:
    """
    Read the optional ``[exceptions]`` table (``file``, ``id_column``) from the
    config file behind ``config``. Relative ``file`` paths are resolved against
    the config file's directory.
    """
    settings = {'file': None, 'id_column': None}
    source = getattr(config, 'source', None)
    if not source:
        return settings
    try:
        from geolint.core.config import _parse_file
        data = _parse_file(Path(source)) or {}
    except Exception:  # noqa: BLE001 - config already loaded once; be lenient
        return settings
    if 'geolint' in data and isinstance(data['geolint'], dict):
        data = data['geolint']
    table = data.get('exceptions') or {}
    if not isinstance(table, dict):
        return settings
    if table.get('file'):
        p = Path(table['file'])
        settings['file'] = p if p.is_absolute() else Path(source).parent / p
    if table.get('id_column'):
        settings['id_column'] = str(table['id_column'])
    return settings


def resolve_exceptions_path(explicit=None, config=None, *, for_write: bool = False) -> Optional[Path]:
    """
    Pick the exceptions file: explicit path, then config ``[exceptions] file``,
    then ``.geolint-exceptions.json`` in the working directory.

    For reading, None is returned when no explicit path is given and the
    implicit file does not exist.
    """
    if explicit:
        return Path(explicit)
    configured = exceptions_settings(config).get('file')
    candidate = configured or Path.cwd() / DEFAULT_EXCEPTIONS_FILE
    if for_write or candidate.exists():
        return Path(candidate)
    return None


# ---------------------------------------------------------------------------
# Feature keys
# ---------------------------------------------------------------------------

def _norm_value(v):
    """Normalize an id value so keys are stable across formats (5.0 -> 5)."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, 'item'):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return v


def _with_occurrence(base: List[Optional[str]]) -> List[Optional[str]]:
    """Suffix repeated keys with #2, #3... in row order."""
    seen: Dict[str, int] = {}
    out = []
    for k in base:
        if k is None:
            out.append(None)
            continue
        n = seen.get(k, 0) + 1
        seen[k] = n
        out.append(k if n == 1 else f"{k}#{n}")
    return out


def geometry_keys(gdf) -> List[Optional[str]]:
    """``geom:<hash>`` key per row (None for null/empty geometries)."""
    geoms = np.asarray(gdf.geometry.to_numpy(), dtype=object)
    usable = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    base: List[Optional[str]] = [None] * len(geoms)
    for i in np.where(usable)[0]:
        g = geoms[i]
        try:
            g = shapely.normalize(g)
        except Exception:  # noqa: BLE001 - hash the raw geometry instead
            pass
        digest = hashlib.sha1(shapely.to_wkb(g, byte_order=1)).hexdigest()[:16]
        base[int(i)] = f"geom:{digest}"
    return _with_occurrence(base)


def id_keys(gdf, column: str) -> List[Optional[str]]:
    """``id:<column>=<value>`` key per row (None for null ids)."""
    if column not in gdf.columns:
        return [None] * len(gdf)
    base = []
    for v in gdf[column].tolist():
        nv = _norm_value(v)
        base.append(None if nv is None else f"id:{column}={nv}")
    return _with_occurrence(base)


def _original_rows(gdf) -> List[int]:
    rows = gdf.attrs.get(_ORIGINAL_ROWS_ATTR) if hasattr(gdf, 'attrs') else None
    if rows is not None and len(rows) == len(gdf):
        return [int(r) for r in rows]
    return list(range(len(gdf)))


def row_keys(gdf) -> List[str]:
    """``row:<n>`` key per row (original row number when the data is a sample)."""
    return [f"row:{r}" for r in _original_rows(gdf)]


def feature_keys(gdf, id_column: str = None) -> List[str]:
    """The preferred key per row: id value, else geometry hash, else row number."""
    rows = row_keys(gdf)
    geom = geometry_keys(gdf)
    ids = id_keys(gdf, id_column) if id_column else [None] * len(gdf)
    return [i or g or r for i, g, r in zip(ids, geom, rows)]


def _id_column_of(key: str) -> Optional[str]:
    if key.startswith('id:') and '=' in key:
        return key[3:].split('=', 1)[0]
    return None


def build_key_index(gdf, id_columns: Iterable[str] = ()) -> Dict[str, int]:
    """Map every key form (row, geometry, requested id columns) to its row position."""
    index: Dict[str, int] = {}
    for pos, k in enumerate(row_keys(gdf)):
        index[k] = pos
    for pos, k in enumerate(geometry_keys(gdf)):
        if k:
            index[k] = pos
    for col in sorted(set(c for c in id_columns if c)):
        for pos, k in enumerate(id_keys(gdf, col)):
            if k:
                index[k] = pos
    return index


def resolve_feature(gdf, value, id_column: str = None) -> str:
    """
    Turn a user-supplied ``--feature`` value into a stored key.

    * A full key (``id:...``, ``geom:...``, ``row:...``) is checked against the data.
    * With an id column, the value is looked up as an id value first.
    * A non-negative integer is a 0-based row position; the row's preferred key
      (id value, else geometry hash, else row number) is returned.

    Raises:
        ValueError: If the value does not identify a feature in ``gdf``.
    """
    value = str(value).strip()
    if value.startswith(KEY_PREFIXES):
        col = _id_column_of(value)
        if value.startswith('id:') and col is None:
            raise ValueError("id keys look like id:<column>=<value>")
        if col is not None and col not in gdf.columns:
            raise ValueError(f"id column not found in data: {col}")
        if value not in build_key_index(gdf, [col] if col else []):
            raise ValueError(f"feature key not found in data: {value}")
        return value
    if id_column:
        if id_column not in gdf.columns:
            raise ValueError(f"id column not found in data: {id_column}")
        key = f"id:{id_column}={value}"
        if key in build_key_index(gdf, [id_column]):
            return key
    if value.isdigit():
        row = int(value)
        if row >= len(gdf):
            raise ValueError(f"row {row} is out of range (data has {len(gdf)} features)")
        return feature_keys(gdf, id_column)[row]
    raise ValueError(
        f"cannot resolve feature '{value}': give a 0-based row number, a full key "
        "(id:<column>=<value>, geom:<hash>, row:<n>)"
        + (f", or a value of '{id_column}'" if id_column else ", or set --id-column")
    )


# ---------------------------------------------------------------------------
# Per-feature re-evaluation of checks
# ---------------------------------------------------------------------------

def _usable(geoms) -> np.ndarray:
    return ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))


def _type_mask(geoms, types) -> np.ndarray:
    return np.array([g is not None and g.geom_type in types for g in geoms], dtype=bool)


def _threshold(config, name, default):
    return config.threshold(name, default) if config is not None else default


def _flagged_units(check_id: str, gdf, positions: List[int], report: Dict,
                   config) -> Optional[Dict[int, set]]:
    """
    Units counted by ``check_id`` that involve each candidate row.

    Returns None when the check has no per-feature evaluator (the caller then
    falls back to the finding's ``locations``). Mirrors the logic in
    geolint.core.checks / validation so excepted counts match the check counts.
    """
    from geolint.core import checks as C

    geoms = np.asarray(gdf.geometry.to_numpy(), dtype=object)
    n = len(geoms)
    positions = [p for p in positions if 0 <= p < n]
    usable = _usable(geoms) if n else np.zeros(0, dtype=bool)
    out: Dict[int, set] = {}

    def per_feature(pred):
        for p in positions:
            if pred(p):
                out[p] = {p}
        return out

    polys = _type_mask(geoms, ('Polygon', 'MultiPolygon')) & usable
    lines = _type_mask(geoms, ('LineString', 'MultiLineString')) & usable

    if check_id == 'invalid_geometries':
        return per_feature(lambda p: geoms[p] is None or not geoms[p].is_valid)
    if check_id == 'empty_geometries':
        return per_feature(lambda p: geoms[p] is None or geoms[p].is_empty)
    if check_id == 'null_geometries':
        return per_feature(lambda p: geoms[p] is None)
    if check_id == 'duplicate_vertices':
        return per_feature(lambda p: bool(usable[p]) and C._geom_has_duplicate_vertices(geoms[p]))
    if check_id == 'winding_order':
        return per_feature(lambda p: bool(polys[p]) and C._polygon_winding_violation(geoms[p]))
    if check_id == 'self_intersections':
        return per_feature(lambda p: bool(lines[p]) and not geoms[p].is_simple)
    if check_id == 'slivers':
        a_tol = _threshold(config, 'sliver_area_tol', 1e-12)
        l_tol = _threshold(config, 'sliver_length_tol', 1e-12)
        return per_feature(lambda p: (bool(polys[p]) and geoms[p].area <= a_tol)
                           or (bool(lines[p]) and geoms[p].length <= l_tol))
    if check_id == 'coordinate_range':
        if gdf.crs is None or not gdf.crs.is_geographic:
            return out

        def out_of_range(p):
            if not usable[p]:
                return False
            minx, miny, maxx, maxy = geoms[p].bounds
            return maxx > 180 or minx < -180 or maxy > 90 or miny < -90
        return per_feature(out_of_range)
    if check_id == 'id_uniqueness':
        col = (((report or {}).get('checks') or {}).get('attributes') or {}).get(
            'id_uniqueness', {}).get('id_column')
        if not col or col not in gdf.columns:
            return out
        dup = gdf[col].duplicated(keep=False).to_numpy()
        return per_feature(lambda p: bool(dup[p]))
    if check_id == 'duplicate_geometries':
        vpos = np.where(usable)[0]
        if len(vpos) == 0:
            return out
        tree = STRtree(geoms[vpos])
        for p in positions:
            if not usable[p]:
                continue
            for q in vpos[tree.query(geoms[p], predicate='intersects')]:
                if q < p and geoms[p].equals(geoms[q]):
                    out[p] = {p}
                    break
        return out
    if check_id == 'overlapping_polygons':
        ppos = np.where(polys)[0]
        if len(ppos) == 0:
            return out
        tree = STRtree(geoms[ppos])
        for p in positions:
            if not polys[p]:
                continue
            units = set()
            for q in ppos[tree.query(geoms[p], predicate='intersects')]:
                q = int(q)
                if q == p:
                    continue
                lo, hi = (q, p) if q < p else (p, q)
                if geoms[lo].intersection(geoms[hi]).area > 0:
                    units.add(('pair', lo, hi))
            if units:
                out[p] = units
        return out
    if check_id in ('line_dangles', 'pseudo_nodes'):
        lpos = np.where(lines)[0]
        records = []
        for pos in lpos:
            for part in C._iter_line_parts(geoms[pos]):
                for end_label, coord in C._part_endpoints(part):
                    records.append((int(pos), end_label, coord))
        if not records:
            return out
        wanted = set(positions)
        if check_id == 'line_dangles':
            tol = _threshold(config, 'dangle_tolerance', 0.0)
            connected = C._endpoint_connected_mask(records, tol)
            for k, (rec, conn) in enumerate(zip(records, connected)):
                if not conn and rec[0] in wanted:
                    out.setdefault(rec[0], set()).add(('endpoint', k))
            return out
        node_map: Dict[tuple, List[int]] = {}
        for pos, _, coord in records:
            key = (round(coord[0], 10), round(coord[1], 10))
            node_map.setdefault(key, []).append(pos)
        for key, members in node_map.items():
            if len(members) == 2:
                for pos in set(members) & wanted:
                    out.setdefault(pos, set()).add(('node', key))
        return out
    return None


# ---------------------------------------------------------------------------
# Applying exceptions to findings
# ---------------------------------------------------------------------------

def _entry_label(e: Dict) -> str:
    return f"{e.get('check_id')}@{e.get('feature')}"


def _adjust_message(message: str, old: int, new: int, excepted: int) -> str:
    prefix = f"{old} "
    if message.startswith(prefix):
        message = f"{new} " + message[len(prefix):]
    return f"{message} ({excepted} excepted)"


def apply_exceptions(findings: List[Dict], entries: List[Dict], gdf, *,
                     report: Dict = None, config=None,
                     today: date = None) -> Tuple[List[Dict], Dict]:
    """
    Apply per-feature exceptions to a list of findings.

    Args:
        findings: Findings from collect_findings (not modified).
        entries: Exception entries (from load_exceptions()['exceptions']).
        gdf: The GeoDataFrame the findings were computed on (same row order).
        report: The validation report (needed for id_uniqueness's column).
        config: Config, for thresholds and the housekeeping severities.
        today: Override for the current date (tests).

    Returns:
        (new_findings, summary). ``summary`` has counts plus ``expired`` and
        ``stale`` entry lists (each item carries its file ``index``).
    """
    from geolint.core.config import default_config
    if config is None:
        config = default_config()
    today = today or date.today()
    sampled = bool(gdf is not None and hasattr(gdf, 'attrs')
                   and gdf.attrs.get(_ORIGINAL_ROWS_ATTR) is not None)

    summary = {
        'total': len(entries),
        'active': 0,
        'applied': 0,
        'excepted_units': 0,
        'suppressed_findings': 0,
        'expired': [],
        'stale': [],
        'not_in_sample': 0,
    }
    if not entries:
        return list(findings), summary

    active = []
    for i, e in enumerate(entries):
        if is_expired(e, today):
            summary['expired'].append({**e, 'index': i})
        else:
            active.append((i, e))
    summary['active'] = len(active)

    if gdf is not None and len(gdf):
        work = gdf.reset_index(drop=True)
        work.attrs = dict(gdf.attrs)
        id_cols = {_id_column_of(e['feature']) for _, e in active}
        key_index = build_key_index(work, id_cols)
    else:
        key_index, work = {}, gdf

    # Resolve entries to row positions, grouped by check id.
    by_check: Dict[str, List[Tuple[int, int]]] = {}
    unresolved = {}
    for i, e in active:
        pos = key_index.get(str(e['feature']))
        if pos is None:
            unresolved[i] = 'feature not found in data'
            continue
        by_check.setdefault(str(e['check_id']), []).append((i, pos))

    matched = set()
    reasons = dict(unresolved)
    new_findings = []
    for f in findings:
        ents = by_check.get(f.get('check_id'))
        if not ents:
            new_findings.append(f)
            continue
        cand = sorted({p for _, p in ents})
        units_by_pos = _flagged_units(f['check_id'], work, cand, report or {}, config)
        if units_by_pos is None:  # fall back to the finding's own locations
            locs = set(int(x) for x in (f.get('locations') or []) if isinstance(x, (int, np.integer)))
            units_by_pos = {p: {p} for p in cand if p in locs}

        units, excepted_pos = set(), set()
        for i, p in ents:
            u = units_by_pos.get(p)
            if u:
                units |= u
                excepted_pos.add(p)
                matched.add(i)
            else:
                reasons.setdefault(i, 'feature is no longer flagged by this check')
        if not units:
            new_findings.append(f)
            continue

        count = int(f.get('count', 0))
        reduce = min(len(units), count)
        summary['excepted_units'] += reduce
        new_count = count - reduce
        if new_count <= 0:
            summary['suppressed_findings'] += 1
            continue
        g = dict(f)
        g['count'] = new_count
        g['locations'] = [x for x in (f.get('locations') or []) if x not in excepted_pos]
        g['message'] = _adjust_message(str(f.get('message', '')), count, new_count, reduce)
        g['excepted'] = reduce
        new_findings.append(g)

    for i, e in active:
        if i in matched:
            continue
        reason = reasons.get(i, 'check reported no finding')
        if sampled and reason == 'feature not found in data':
            # The feature may simply be outside the sample: not evidence of staleness.
            summary['not_in_sample'] += 1
            continue
        summary['stale'].append({**e, 'index': i, 'stale_reason': reason})
    summary['applied'] = len(matched)

    def housekeeping(check_id, items, what):
        sev = config.severity(check_id)
        if not items or sev == 'off':
            return
        shown = ', '.join(_entry_label(x) for x in items[:5])
        more = f" and {len(items) - 5} more" if len(items) > 5 else ''
        new_findings.append({
            'check_id': check_id,
            'severity': sev,
            'message': f"{len(items)} {what}: {shown}{more}",
            'count': len(items),
            'fingerprint': check_id,
            'locations': [],
        })

    housekeeping('exception_expired', summary['expired'], 'expired exceptions ignored')
    housekeeping('exception_stale', summary['stale'],
                 'stale exceptions match no flagged feature (run geolint exceptions prune)')
    return new_findings, summary


def apply_exceptions_to_report(report: Dict, gdf, path, config=None, *,
                               today: date = None) -> Dict:
    """
    Load ``path`` and apply it to ``report['findings']`` in place.

    Updates ``findings``, ``findings_summary`` and stores the summary (with the
    file path) under ``report['exceptions']``. Returns the summary.
    """
    from geolint.core.findings import summarize
    doc = load_exceptions(path)
    findings, summary = apply_exceptions(
        report.get('findings', []) or [], doc['exceptions'], gdf,
        report=report, config=config, today=today,
    )
    summary = {'file': str(path), **summary}
    report['findings'] = findings
    report['findings_summary'] = summarize(findings)
    report['exceptions'] = summary
    return summary

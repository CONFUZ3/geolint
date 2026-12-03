"""
Metadata validation and generation for GeoLint.

Covers three metadata families, all parsed with the standard library only and
without network access:

* ISO 19115 / 19139 XML (``gmd``/``gco`` namespaces) and ISO 19115-3 XML
  (``mdb`` and friends). Elements are matched by local name, so both encodings
  share one rule set.
* FGDC CSDGM XML (``<metadata><idinfo>...``).
* STAC Item / Collection / Catalog JSON (see :mod:`geolint.core.stac`).

Every check returns the same normalized result as a conformance profile check
(:mod:`geolint.core.profiles`)::

    {check_id, title, severity, status, message, violation_count, sample}

with ``status`` in ``{'pass', 'fail', 'skip', 'error'}``. A report groups the
results so they can feed :func:`geolint.core.findings.collect_findings` (under
the ``'metadata'`` key) and from there SARIF and exit codes.

Fields whose value is a ``TODO`` placeholder (as written by
:func:`generate_metadata`) are reported as failing with ``warning`` severity
and ``placeholder: True``, whatever the element's normal severity, so a freshly
generated skeleton shows what still needs editing without failing a build.
"""

import datetime as _dt
import json
import math
import re
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from geolint.core.profiles import CheckSpec, _result

# --------------------------------------------------------------------------- #
# Shared result / report helpers (also used by stac.py and tiles.py)
# --------------------------------------------------------------------------- #

_PLACEHOLDER_RE = re.compile(r'^\s*TODO\b', re.IGNORECASE)
_EMAIL_RE = re.compile(r'^[^@\s<>]+@[^@\s<>]+\.[A-Za-z]{2,}$')
_UUID_RE = re.compile(
    r'^(urn:uuid:)?\{?[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}\}?$',
    re.IGNORECASE,
)
_LANG_RE = re.compile(r'^[a-z]{2,3}(\s*[-_;,]\s*[a-z]{2,3})?$', re.IGNORECASE)

DEFAULT_BBOX_TOLERANCE_DEG = 0.01
DEFAULT_BBOX_MAX_RATIO = 10.0


def spec(check_id: str, title: str, func: Callable, severity: str = 'error') -> CheckSpec:
    """Declare a metadata/tile check (a profile CheckSpec with a non-gdf target)."""
    return CheckSpec(check_id, title, 'metadata', func, severity=severity)


def result(s: CheckSpec, status: str, message: str, violation_count: int = 0,
           sample=None, **extra) -> dict:
    """Build a normalized check result (same shape as profile results)."""
    res = _result(s, status, message, violation_count, sample)
    res.update(extra)
    return res


def is_placeholder(value) -> bool:
    """True when a value is a TODO placeholder written by the generator."""
    return isinstance(value, str) and bool(_PLACEHOLDER_RE.match(value))


def placeholder_result(s: CheckSpec, what: str) -> dict:
    """A failing result downgraded to warning because the value is a placeholder."""
    res = result(s, 'fail', f'{what} is a TODO placeholder and needs editing', 1,
                 placeholder=True)
    res['severity'] = 'warning'
    return res


def run_specs(specs: Sequence[CheckSpec], ctx) -> Dict[str, dict]:
    """Run each check in isolation; a raising check yields status 'error'."""
    results = {}
    for s in specs:
        try:
            res = s.func(ctx, s)
        except Exception as e:  # noqa: BLE001 - per-check isolation
            res = result(s, 'error', f'check raised: {e}')
        results[s.id] = res
    return results


def build_report(path, kind: str, standard: str, title: str,
                 checks: Dict[str, dict], info: Optional[dict] = None) -> dict:
    """Wrap check results into a report with a summary and a validity verdict."""
    summary = {'pass': 0, 'fail': 0, 'skip': 0, 'error': 0, 'errors': 0, 'warnings': 0}
    for r in checks.values():
        summary[r['status']] = summary.get(r['status'], 0) + 1
        if r['status'] in ('fail', 'error'):
            if r['severity'] == 'error':
                summary['errors'] += 1
            elif r['severity'] == 'warning':
                summary['warnings'] += 1
    valid = not any(
        r['status'] in ('fail', 'error') and r['severity'] == 'error'
        for r in checks.values()
    )
    return {
        'file': str(path) if path is not None else None,
        'kind': kind,
        'standard': standard,
        'title': title,
        'valid': valid,
        'summary': summary,
        'checks': checks,
        'info': info or {},
    }


def report_findings(report: dict, bucket: str, config=None) -> List[dict]:
    """Findings for a metadata/tiles report via the shared collect_findings hook."""
    from geolint.core.findings import collect_findings
    return collect_findings({bucket: report}, config)


def _to_float(value) -> Optional[float]:
    try:
        f = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def bbox_problems(west, south, east, north, *, allow_antimeridian: bool = True) -> List[str]:
    """
    Validate a WGS84 bounding box. Returns a list of problem descriptions.

    ``west > east`` is accepted as an antimeridian crossing only when west lies
    in the eastern hemisphere and east in the western one (for example 170 to
    -170); any other ``west > east`` is reported.
    """
    problems = []
    vals = {'west': west, 'south': south, 'east': east, 'north': north}
    for name, v in vals.items():
        if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
            problems.append(f'{name} is missing or not a number')
    if problems:
        return problems
    for name in ('west', 'east'):
        if not -180 <= vals[name] <= 180:
            problems.append(f'{name} longitude {vals[name]} outside [-180, 180]')
    for name in ('south', 'north'):
        if not -90 <= vals[name] <= 90:
            problems.append(f'{name} latitude {vals[name]} outside [-90, 90]')
    if south > north:
        problems.append(f'south ({south}) greater than north ({north})')
    if west > east:
        crossing = allow_antimeridian and west > 0 and east < 0
        if not crossing:
            problems.append(f'west ({west}) greater than east ({east})')
    return problems


def bbox_crosses_antimeridian(west, east) -> bool:
    return west is not None and east is not None and west > east


# --------------------------------------------------------------------------- #
# Date helpers
# --------------------------------------------------------------------------- #

_ISO_DATE_RE = re.compile(
    r'^(\d{4})(?:-(\d{2})(?:-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?'
    r'(Z|[+-]\d{2}:?\d{2})?)?)?)?$'
)


def parse_iso_date(value) -> Optional[_dt.datetime]:
    """Parse an ISO 8601 date / datetime (year, year-month and full forms)."""
    if not isinstance(value, str):
        return None
    m = _ISO_DATE_RE.match(value.strip())
    if not m:
        return None
    year, month, day, hh, mm, ss, _tz = m.groups()
    try:
        return _dt.datetime(int(year), int(month or 1), int(day or 1),
                            int(hh or 0), int(mm or 0), int(ss or 0))
    except ValueError:
        return None


def parse_fgdc_date(value) -> Optional[_dt.datetime]:
    """Parse an FGDC date: YYYY, YYYYMM or YYYYMMDD."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    if not re.fullmatch(r'\d{4}(\d{2}(\d{2})?)?', v):
        return None
    try:
        return _dt.datetime(int(v[:4]), int(v[4:6] or 1), int(v[6:8] or 1))
    except ValueError:
        return None


_FGDC_DATE_WORDS = {'unknown', 'unpublished material', 'present'}

# --------------------------------------------------------------------------- #
# XML helpers
# --------------------------------------------------------------------------- #


def _strip_namespaces(root: ET.Element) -> None:
    for el in root.iter():
        if isinstance(el.tag, str) and '}' in el.tag:
            el.tag = el.tag.split('}', 1)[1]
        for key in list(el.attrib):
            if '}' in key:
                el.attrib[key.split('}', 1)[1]] = el.attrib.pop(key)


def _value(el: Optional[ET.Element]) -> Optional[str]:
    """First non-empty text or codeListValue within an element (document order)."""
    if el is None:
        return None
    for node in el.iter():
        clv = node.get('codeListValue')
        if clv and clv.strip():
            return clv.strip()
        if node.text and node.text.strip():
            return node.text.strip()
    return None


def _values(elements) -> List[str]:
    out = []
    for el in elements:
        v = _value(el)
        if v:
            out.append(v)
    return out


def _real_values(values: List[str]) -> List[str]:
    return [v for v in values if not is_placeholder(v)]


def _presence(s: CheckSpec, values: List[str], what: str, ok_message=None) -> dict:
    """Pass when a non-placeholder value exists; placeholder-only downgrades to warning."""
    if not values:
        return result(s, 'fail', f'{what} is missing', 1)
    real = _real_values(values)
    if not real:
        return placeholder_result(s, what)
    return result(s, 'pass', ok_message or f'{what} present')


def _read_xml(path) -> Tuple[Optional[ET.Element], Optional[str], Optional[str]]:
    """Parse XML; returns (root, root_namespace, error)."""
    try:
        tree = ET.parse(str(path))
    except ET.ParseError as e:
        return None, None, f'XML is not well-formed: {e}'
    root = tree.getroot()
    ns = root.tag.split('}', 1)[0][1:] if root.tag.startswith('{') else ''
    return root, ns, None


def _find_metadata_root(root: ET.Element) -> Tuple[Optional[ET.Element], Optional[str]]:
    """Locate the metadata element and its standard (after namespace stripping)."""
    if root.tag == 'MD_Metadata':
        return root, None
    if root.tag == 'metadata':
        return root, 'fgdc'
    found = root.find('.//MD_Metadata')
    if found is not None:
        return found, None
    return None, None


# --------------------------------------------------------------------------- #
# ISO 19115 / 19139 / 19115-3
# --------------------------------------------------------------------------- #

ISO_TOPIC_CATEGORIES = frozenset({
    'farming', 'biota', 'boundaries', 'climatologyMeteorologyAtmosphere', 'economy',
    'elevation', 'environment', 'geoscientificInformation', 'health',
    'imageryBaseMapsEarthCover', 'intelligenceMilitary', 'inlandWaters', 'location',
    'oceans', 'planningCadastre', 'society', 'structure', 'transportation',
    'utilitiesCommunication', 'extraTerrestrial', 'disaster',
})


class _IsoCtx:
    def __init__(self, md: ET.Element, standard: str):
        self.md = md
        self.standard = standard
        ident = md.find('identificationInfo/*')
        self.ident = ident if ident is not None else ET.Element('missing')

    def parties(self) -> List[ET.Element]:
        return self.md.findall('contact/*') + self.ident.findall('pointOfContact/*')

    def bbox(self) -> Optional[dict]:
        boxes = self.ident.findall('.//EX_GeographicBoundingBox')
        if not boxes:
            boxes = self.md.findall('.//EX_GeographicBoundingBox')
        if not boxes:
            return None
        b = boxes[0]
        tags = {'west': 'westBoundLongitude', 'east': 'eastBoundLongitude',
                'south': 'southBoundLatitude', 'north': 'northBoundLatitude'}
        raw = {k: _value(b.find(tag)) for k, tag in tags.items()}
        return {'raw': raw, **{k: _to_float(v) for k, v in raw.items()}}

    def reference_systems(self) -> List[Tuple[str, Optional[str]]]:
        out = []
        for ident in self.md.findall('referenceSystemInfo/*/referenceSystemIdentifier/*'):
            code = _value(ident.find('code'))
            space = _value(ident.find('codeSpace'))
            if code:
                out.append((code, space))
        return out

    def feature_count(self) -> Optional[int]:
        counts = [_to_float(v) for v in _values(self.md.findall('.//geometricObjectCount'))]
        counts = [int(c) for c in counts if c is not None]
        return sum(counts) if counts else None


def _iso_title(ctx, s):
    return _presence(s, _values(ctx.ident.findall('citation/*/title')), 'citation title')


def _iso_abstract(ctx, s):
    return _presence(s, _values(ctx.ident.findall('abstract')), 'abstract')


def _iso_date(ctx, s):
    vals = _values(ctx.ident.findall('citation/*/date/*/date'))
    if not vals:
        return result(s, 'fail', 'citation date is missing', 1)
    real = _real_values(vals)
    if not real:
        return placeholder_result(s, 'citation date')
    bad = [v for v in real if parse_iso_date(v) is None]
    if bad:
        return result(s, 'fail', f'invalid ISO 8601 citation date(s): {bad}', len(bad), bad)
    return result(s, 'pass', f'citation date(s) valid: {", ".join(real)}')


def _iso_metadata_date(ctx, s):
    if ctx.standard == 'iso19115-3':
        vals = _values(ctx.md.findall('dateInfo/*/date'))
    else:
        vals = _values(ctx.md.findall('dateStamp'))
    if not vals:
        return result(s, 'fail', 'metadata date (dateStamp) is missing', 1)
    real = _real_values(vals)
    if not real:
        return placeholder_result(s, 'metadata date')
    bad = [v for v in real if parse_iso_date(v) is None]
    if bad:
        return result(s, 'fail', f'invalid metadata date: {bad[0]}', len(bad), bad)
    return result(s, 'pass', f'metadata date {real[0]}')


_PARTY_NAME_PATHS = ('.//organisationName', './/individualName', './/positionName',
                     './/party/*/name')


def _iso_contact(ctx, s):
    parties = ctx.parties()
    if not parties:
        return result(s, 'fail', 'no responsible party / contact', 1)
    names = []
    for p in parties:
        for path in _PARTY_NAME_PATHS:
            names.extend(_values(p.findall(path)))
    if not names:
        return result(s, 'fail', 'responsible party has no organisation, individual or position name', 1)
    if not _real_values(names):
        return placeholder_result(s, 'contact name')
    return result(s, 'pass', f'{len(parties)} responsible part(y/ies), e.g. {_real_values(names)[0]}')


def _iso_contact_email(ctx, s):
    emails = []
    for p in ctx.parties():
        emails.extend(_values(p.findall('.//electronicMailAddress')))
    if not emails:
        return result(s, 'fail', 'no contact e-mail address', 1)
    real = _real_values(emails)
    if not real:
        return placeholder_result(s, 'contact e-mail')
    bad = [e for e in real if not _EMAIL_RE.match(e)]
    if bad:
        return result(s, 'fail', f'invalid e-mail address(es): {bad}', len(bad), bad)
    return result(s, 'pass', f'contact e-mail {real[0]}')


def _iso_topic_category(ctx, s):
    vals = _values(ctx.ident.findall('topicCategory'))
    if not vals:
        return result(s, 'fail', 'no topic category', 1)
    real = _real_values(vals)
    if not real:
        return placeholder_result(s, 'topic category')
    bad = [v for v in real if v not in ISO_TOPIC_CATEGORIES]
    if bad:
        return result(s, 'fail', f'invalid MD_TopicCategoryCode value(s): {bad}', len(bad), bad)
    return result(s, 'pass', f'topic category: {", ".join(real)}')


def _iso_keywords(ctx, s):
    vals = _values(ctx.ident.findall('descriptiveKeywords/*/keyword'))
    return _presence(s, vals, 'keywords', f'{len(_real_values(vals))} keyword(s)')


def _iso_bbox(ctx, s):
    b = ctx.bbox()
    if b is None:
        return result(s, 'fail', 'no geographic bounding box', 1)
    return result(s, 'pass', 'geographic bounding box present')


def _bbox_validity(s, b):
    if b is None:
        return result(s, 'skip', 'no bounding box declared')
    raw = b['raw']
    if any(is_placeholder(v) for v in raw.values()):
        return placeholder_result(s, 'bounding box')
    problems = bbox_problems(b['west'], b['south'], b['east'], b['north'])
    if problems:
        return result(s, 'fail', '; '.join(problems), len(problems), problems)
    msg = (f"W={b['west']} S={b['south']} E={b['east']} N={b['north']}")
    if bbox_crosses_antimeridian(b['west'], b['east']):
        msg += ' (crosses the antimeridian)'
    return result(s, 'pass', msg)


def _iso_bbox_valid(ctx, s):
    return _bbox_validity(s, ctx.bbox())


def _iso_reference_system(ctx, s):
    refs = ctx.reference_systems()
    codes = [c for c, _ in refs]
    return _presence(s, codes, 'reference system', f'reference system {", ".join(codes)}')


def _iso_lineage(ctx, s):
    return _presence(s, _values(ctx.md.findall('.//LI_Lineage/statement')), 'lineage statement')


def _iso_constraints(ctx, s):
    blocks = ctx.ident.findall('resourceConstraints/*')
    vals = []
    for b in blocks:
        for child in b:
            v = _value(child)
            if v:
                vals.append(v)
    return _presence(s, vals, 'use/access constraints', f'{len(blocks)} constraint block(s)')


def _iso_distribution_format(ctx, s):
    vals = []
    for fmt in ctx.md.findall('distributionInfo/*/distributionFormat/*'):
        v = _value(fmt.find('name')) or _value(fmt.find('formatSpecificationCitation/*/title'))
        if v:
            vals.append(v)
    return _presence(s, vals, 'distribution format', f'distribution format: {", ".join(vals)}')


def _iso_file_identifier(ctx, s):
    if ctx.standard == 'iso19115-3':
        vals = _values(ctx.md.findall('metadataIdentifier/*/code'))
    else:
        vals = _values(ctx.md.findall('fileIdentifier'))
    if not vals:
        return result(s, 'fail', 'no metadata file identifier', 1)
    real = _real_values(vals)
    if not real:
        return placeholder_result(s, 'file identifier')
    if not _UUID_RE.match(real[0]):
        return result(s, 'fail', f'file identifier {real[0]!r} is not a UUID', 1, [real[0]])
    return result(s, 'pass', f'file identifier {real[0]}')


def _iso_language(ctx, s):
    if ctx.standard == 'iso19115-3':
        vals = (_values(ctx.md.findall('defaultLocale/*/language'))
                or _values(ctx.ident.findall('defaultLocale/*/language')))
    else:
        vals = _values(ctx.md.findall('language')) or _values(ctx.ident.findall('language'))
    if not vals:
        return result(s, 'fail', 'no language declared', 1)
    real = _real_values(vals)
    if not real:
        return placeholder_result(s, 'language')
    bad = [v for v in real if not _LANG_RE.match(v)]
    if bad:
        return result(s, 'fail', f'language {bad[0]!r} is not an ISO 639 code', len(bad), bad)
    return result(s, 'pass', f'language {real[0]}')


def _placeholder_scan(root: ET.Element) -> List[str]:
    hits = []
    for el in root.iter():
        for v in [el.text, el.get('codeListValue')]:
            if v and is_placeholder(v):
                hits.append(el.tag)
    return hits


def _any_placeholders(ctx, s):
    hits = _placeholder_scan(ctx.md)
    if hits:
        return result(s, 'fail', f'{len(hits)} TODO placeholder value(s) remain', len(hits),
                      sorted(set(hits)), placeholder=True)
    return result(s, 'pass', 'no TODO placeholders')


ISO_CHECKS: Tuple[CheckSpec, ...] = (
    spec('iso19115.title', 'Citation title present', _iso_title),
    spec('iso19115.abstract', 'Abstract present', _iso_abstract),
    spec('iso19115.date', 'Citation date valid', _iso_date),
    spec('iso19115.metadata_date', 'Metadata date valid', _iso_metadata_date),
    spec('iso19115.contact', 'Responsible party present', _iso_contact),
    spec('iso19115.contact_email', 'Contact e-mail valid', _iso_contact_email, 'warning'),
    spec('iso19115.topic_category', 'Topic category valid', _iso_topic_category, 'warning'),
    spec('iso19115.keywords', 'Keywords present', _iso_keywords, 'warning'),
    spec('iso19115.bbox', 'Geographic bounding box present', _iso_bbox, 'warning'),
    spec('iso19115.bbox_valid', 'Geographic bounding box valid', _iso_bbox_valid),
    spec('iso19115.reference_system', 'Reference system declared', _iso_reference_system, 'warning'),
    spec('iso19115.lineage', 'Lineage statement present', _iso_lineage, 'warning'),
    spec('iso19115.constraints', 'Use/access constraints present', _iso_constraints, 'warning'),
    spec('iso19115.distribution_format', 'Distribution format declared',
         _iso_distribution_format, 'warning'),
    spec('iso19115.file_identifier', 'File identifier is a UUID', _iso_file_identifier, 'warning'),
    spec('iso19115.language', 'Language is an ISO 639 code', _iso_language, 'warning'),
    spec('iso19115.placeholders', 'No TODO placeholders remain', _any_placeholders, 'warning'),
)

# --------------------------------------------------------------------------- #
# FGDC CSDGM
# --------------------------------------------------------------------------- #

_FGDC_PROGRESS = {'complete', 'in work', 'planned'}


class _FgdcCtx:
    def __init__(self, md: ET.Element):
        self.md = md

    def vals(self, path) -> List[str]:
        return _values(self.md.findall(path))

    def bbox(self) -> Optional[dict]:
        b = self.md.find('idinfo/spdom/bounding')
        if b is None:
            return None
        raw = {k: _value(b.find(f'{k}bc')) for k in ('west', 'east', 'south', 'north')}
        return {'raw': raw, **{k: _to_float(v) for k, v in raw.items()}}

    def feature_count(self) -> Optional[int]:
        counts = [_to_float(v) for v in self.vals('spdoinfo/ptvctinf/sdtsterm/ptvctcnt')]
        counts = [int(c) for c in counts if c is not None]
        return sum(counts) if counts else None


def _fgdc_presence(path, what):
    def check(ctx, s):
        return _presence(s, ctx.vals(path), what)
    return check


def _fgdc_date_check(s, values, what, allow_words=True):
    if not values:
        return result(s, 'fail', f'{what} is missing', 1)
    real = _real_values(values)
    if not real:
        return placeholder_result(s, what)
    bad = [v for v in real
           if parse_fgdc_date(v) is None and not (allow_words and v.lower() in _FGDC_DATE_WORDS)]
    if bad:
        return result(s, 'fail', f'invalid FGDC date(s) for {what} (expected YYYY[MM[DD]]): {bad}',
                      len(bad), bad)
    return result(s, 'pass', f'{what} {real[0]}')


def _fgdc_pubdate(ctx, s):
    return _fgdc_date_check(s, ctx.vals('idinfo/citation/citeinfo/pubdate'), 'publication date')


def _fgdc_timeperd(ctx, s):
    tp = ctx.md.find('idinfo/timeperd')
    if tp is None:
        return result(s, 'fail', 'time period of content (timeperd) is missing', 1)
    info = tp.find('timeinfo')
    if info is None:
        return result(s, 'fail', 'timeperd has no timeinfo', 1)
    singles = _values(info.findall('sngdate/caldate')) + _values(info.findall('mdattim/sngdate/caldate'))
    begin = _values(info.findall('rngdates/begdate'))
    end = _values(info.findall('rngdates/enddate'))
    dates = singles + begin + end
    if not dates:
        return result(s, 'fail', 'timeinfo has no calendar date or date range', 1)
    if not _real_values(dates):
        return placeholder_result(s, 'time period')
    checked = _fgdc_date_check(s, dates, 'time period date')
    if checked['status'] != 'pass':
        return checked
    if begin and end:
        b, e = parse_fgdc_date(begin[0]), parse_fgdc_date(end[0])
        if b and e and b > e:
            return result(s, 'fail', f'begdate {begin[0]} is after enddate {end[0]}', 1)
    current = _values(tp.findall('current'))
    if not current:
        return result(s, 'fail', 'currentness reference (timeperd/current) is missing', 1)
    return result(s, 'pass', f'time period {dates[0]}' + (f' to {end[0]}' if begin and end else ''))


def _fgdc_status(ctx, s):
    progress = ctx.vals('idinfo/status/progress')
    update = ctx.vals('idinfo/status/update')
    if not progress or not update:
        missing = [n for n, v in (('progress', progress), ('update', update)) if not v]
        return result(s, 'fail', f'status is missing {", ".join(missing)}', len(missing))
    if not _real_values(progress) or not _real_values(update):
        return placeholder_result(s, 'status')
    if progress[0].lower() not in _FGDC_PROGRESS:
        return result(s, 'fail', f'progress {progress[0]!r} is not one of Complete, In work, Planned',
                      1, [progress[0]])
    return result(s, 'pass', f'progress {progress[0]}, update {update[0]}')


def _fgdc_bbox(ctx, s):
    b = ctx.bbox()
    if b is None:
        return result(s, 'fail', 'spatial domain bounding coordinates missing', 1)
    return _bbox_validity(s, b)


def _fgdc_keywords(ctx, s):
    themes = ctx.md.findall('idinfo/keywords/theme')
    if not themes:
        return result(s, 'fail', 'no theme keywords', 1)
    keys = _values(ctx.md.findall('idinfo/keywords/theme/themekey'))
    if not keys:
        return result(s, 'fail', 'theme keywords have no themekey', 1)
    if not _real_values(keys):
        return placeholder_result(s, 'theme keywords')
    no_thesaurus = [t for t in themes if not _value(t.find('themekt'))]
    if no_thesaurus:
        return result(s, 'fail', f'{len(no_thesaurus)} theme block(s) without themekt', len(no_thesaurus))
    return result(s, 'pass', f'{len(keys)} theme keyword(s)')


def _fgdc_metadata_date(ctx, s):
    return _fgdc_date_check(s, ctx.vals('metainfo/metd'), 'metadata date', allow_words=False)


def _fgdc_metadata_contact(ctx, s):
    info = ctx.md.find('metainfo/metc/cntinfo')
    if info is None:
        return result(s, 'fail', 'metadata contact (metainfo/metc/cntinfo) is missing', 1)
    names = _values(info.findall('cntperp/cntper')) + _values(info.findall('cntorgp/cntorg')) \
        + _values(info.findall('cntperp/cntorg')) + _values(info.findall('cntorgp/cntper'))
    return _presence(s, names, 'metadata contact person/organization')


def _fgdc_contact_email(ctx, s):
    emails = ctx.vals('metainfo/metc/cntinfo/cntemail') or ctx.vals('idinfo/ptcontac/cntinfo/cntemail')
    if not emails:
        return result(s, 'fail', 'no contact e-mail address', 1)
    real = _real_values(emails)
    if not real:
        return placeholder_result(s, 'contact e-mail')
    bad = [e for e in real if not _EMAIL_RE.match(e)]
    if bad:
        return result(s, 'fail', f'invalid e-mail address(es): {bad}', len(bad), bad)
    return result(s, 'pass', f'contact e-mail {real[0]}')


def _fgdc_metadata_standard(ctx, s):
    name = ctx.vals('metainfo/metstdn')
    ver = ctx.vals('metainfo/metstdv')
    if not name or not ver:
        return result(s, 'fail', 'metadata standard name/version (metstdn/metstdv) missing', 1)
    return result(s, 'pass', f'{name[0]} {ver[0]}')


def _fgdc_reference_system(ctx, s):
    sp = ctx.md.find('spref/horizsys')
    if sp is None or not len(sp):
        return result(s, 'fail', 'no horizontal coordinate system (spref/horizsys)', 1)
    return result(s, 'pass', f'horizontal coordinate system: {sp[0].tag}')


FGDC_CHECKS: Tuple[CheckSpec, ...] = (
    spec('fgdc.title', 'Citation title present', _fgdc_presence('idinfo/citation/citeinfo/title', 'title')),
    spec('fgdc.originator', 'Originator present',
         _fgdc_presence('idinfo/citation/citeinfo/origin', 'originator')),
    spec('fgdc.pubdate', 'Publication date valid', _fgdc_pubdate),
    spec('fgdc.abstract', 'Abstract present', _fgdc_presence('idinfo/descript/abstract', 'abstract')),
    spec('fgdc.purpose', 'Purpose present', _fgdc_presence('idinfo/descript/purpose', 'purpose')),
    spec('fgdc.time_period', 'Time period of content valid', _fgdc_timeperd),
    spec('fgdc.status', 'Status (progress/update) valid', _fgdc_status),
    spec('fgdc.bbox', 'Bounding coordinates valid', _fgdc_bbox),
    spec('fgdc.keywords', 'Theme keywords present', _fgdc_keywords),
    spec('fgdc.access_constraints', 'Access constraints present',
         _fgdc_presence('idinfo/accconst', 'access constraints')),
    spec('fgdc.use_constraints', 'Use constraints present',
         _fgdc_presence('idinfo/useconst', 'use constraints')),
    spec('fgdc.metadata_date', 'Metadata date valid', _fgdc_metadata_date),
    spec('fgdc.metadata_contact', 'Metadata contact present', _fgdc_metadata_contact),
    spec('fgdc.contact_email', 'Contact e-mail valid', _fgdc_contact_email, 'warning'),
    spec('fgdc.metadata_standard', 'Metadata standard declared', _fgdc_metadata_standard, 'warning'),
    spec('fgdc.reference_system', 'Horizontal reference system declared',
         _fgdc_reference_system, 'warning'),
    spec('fgdc.placeholders', 'No TODO placeholders remain', _any_placeholders, 'warning'),
)

_STANDARD_TITLES = {
    'iso19139': 'ISO 19115 / 19139 XML metadata',
    'iso19115-3': 'ISO 19115-3 XML metadata',
    'fgdc': 'FGDC CSDGM XML metadata',
}


# --------------------------------------------------------------------------- #
# Declared-extent extraction (used by dataset consistency checks)
# --------------------------------------------------------------------------- #

_EPSG_PATTERNS = (
    re.compile(r'EPSG/\d+/(\d+)', re.IGNORECASE),     # http://www.opengis.net/def/crs/EPSG/0/4326
    re.compile(r'EPSG:+(?:[\d.]*:)?(\d+)', re.IGNORECASE),  # EPSG:4326, urn:ogc:def:crs:EPSG::4326
    re.compile(r'EPSG\s*(?:code\s*)?(\d+)', re.IGNORECASE),
)


def parse_epsg(code: str, codespace: Optional[str] = None) -> Optional[int]:
    """Extract an EPSG integer from common reference system encodings."""
    if code is None:
        return None
    text = str(code).strip()
    for pat in _EPSG_PATTERNS:
        m = pat.search(text)
        if m:
            return int(m.group(1))
    if text.upper() in ('CRS84', 'OGC:CRS84') or text.endswith('/OGC/1.3/CRS84'):
        return 4326
    if re.fullmatch(r'\d{4,6}', text) and (codespace is None or 'epsg' in codespace.lower()):
        return int(text)
    return None


class MetadataDocument:
    """A parsed metadata document with the facts needed for consistency checks."""

    def __init__(self, standard: str, ctx=None, data=None):
        self.standard = standard
        self.ctx = ctx          # _IsoCtx / _FgdcCtx for XML
        self.data = data        # dict for STAC

    def declared_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        if self.standard.startswith('stac'):
            from geolint.core.stac import declared_bbox
            return declared_bbox(self.data)
        b = self.ctx.bbox() if self.ctx is not None else None
        if not b or any(b[k] is None for k in ('west', 'south', 'east', 'north')):
            return None
        return (b['west'], b['south'], b['east'], b['north'])

    def declared_crs(self) -> List[Tuple[str, Optional[int]]]:
        """[(label, epsg or None)] of declared horizontal reference systems."""
        if self.standard.startswith('stac'):
            from geolint.core.stac import declared_epsg
            epsg = declared_epsg(self.data)
            return [(f'EPSG:{epsg}', epsg)] if epsg else []
        if self.standard == 'fgdc':
            sp = self.ctx.md.find('spref')
            if sp is None:
                return []
            text = ' '.join(t.strip() for t in sp.itertext() if t and t.strip())
            epsg = parse_epsg(text)
            if epsg:
                return [(f'EPSG:{epsg}', epsg)]
            if sp.find('horizsys/geograph') is not None:
                return [('geographic', None)]
            if sp.find('horizsys/planar') is not None:
                return [('planar', None)]
            return []
        return [(code if not space else f'{space}:{code}' if ':' not in code else code,
                 parse_epsg(code, space))
                for code, space in self.ctx.reference_systems() if not is_placeholder(code)]

    def declared_feature_count(self) -> Optional[int]:
        if self.standard.startswith('stac'):
            return None
        return self.ctx.feature_count() if self.ctx is not None else None


# --------------------------------------------------------------------------- #
# Dataset / metadata consistency
# --------------------------------------------------------------------------- #


class _ConsistencyCtx:
    def __init__(self, doc: MetadataDocument, gdf, tolerance: float, max_ratio: float):
        self.doc = doc
        self.gdf = gdf
        self.tolerance = tolerance
        self.max_ratio = max_ratio
        self._geom_bounds = False

    def geom_bounds(self):
        """Per-feature WGS84 bounds (n x 4 array) or None."""
        if self._geom_bounds is False:
            self._geom_bounds = _geom_bounds_wgs84(self.gdf)
        return self._geom_bounds

    def data_extent(self, unwrap: bool = False) -> Optional[Tuple[float, float, float, float]]:
        """Data extent; with ``unwrap`` western-hemisphere features shift by +360."""
        b = self.geom_bounds()
        if b is None:
            return None
        if unwrap:
            b = b.copy()
            west = b[:, 2] < 0
            b[west, 0] += 360
            b[west, 2] += 360
        return (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))


def _geom_bounds_wgs84(gdf):
    if gdf is None or gdf.crs is None:
        return None
    geoms = gdf.geometry
    geoms = geoms[geoms.geom_type.notna() & ~geoms.is_empty]
    if geoms.empty:
        return None
    crs = gdf.crs
    if not (crs.to_epsg() == 4326 or crs.equals('OGC:CRS84')):
        # Reproject the geometries (vectorized) rather than the bbox corners, so
        # a projected bbox does not inflate the lon/lat extent.
        geoms = geoms.to_crs('EPSG:4326')
    import numpy as np
    b = np.asarray(geoms.bounds.to_numpy(), dtype=float)
    b = b[np.isfinite(b).all(axis=1)]
    return b if len(b) else None


def data_bounds_wgs84(gdf) -> Optional[Tuple[float, float, float, float]]:
    """Total bounds of a GeoDataFrame in WGS84 lon/lat, or None if not computable."""
    b = _geom_bounds_wgs84(gdf)
    if b is None:
        return None
    return (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))


def _unwrap(west, east):
    """Return (west, east) with east shifted by 360 for antimeridian boxes."""
    if west > east:
        return west, east + 360
    return west, east


def _cons_bbox_extent(ctx, s):
    declared = ctx.doc.declared_bbox()
    if declared is None:
        return result(s, 'skip', 'metadata declares no usable bounding box')
    crossing = declared[0] > declared[2]
    data = ctx.data_extent(unwrap=crossing)
    if data is None:
        return result(s, 'skip', 'data bounds unavailable (no CRS, empty, or not reprojectable)')
    dw, ds, de, dn = declared
    dw, de = _unwrap(dw, de)
    w, so, e, n = data
    tol = ctx.tolerance
    over = {'west': dw - w, 'south': ds - so, 'east': e - de, 'north': n - dn}
    exceed = {k: round(v, 6) for k, v in over.items() if v > tol}
    plain = ctx.data_extent()
    if exceed:
        detail = ', '.join(f'{k} by {v} deg' for k, v in exceed.items())
        return result(s, 'fail', f'data extends beyond the declared bbox ({detail}; tolerance {tol} deg)',
                      len(exceed), sorted(exceed), data_bbox=list(plain), declared_bbox=list(declared))
    return result(s, 'pass', f'data bounds within declared bbox (tolerance {tol} deg)',
                  data_bbox=list(plain), declared_bbox=list(declared))


def _cons_bbox_oversized(ctx, s):
    declared = ctx.doc.declared_bbox()
    if declared is None:
        return result(s, 'skip', 'no declared bbox')
    crossing = declared[0] > declared[2]
    data = ctx.data_extent(unwrap=crossing)
    if data is None:
        return result(s, 'skip', 'data bounds unavailable')
    dw, ds, de, dn = declared
    dw, de = _unwrap(dw, de)
    floor = max(ctx.tolerance, 1e-6)
    declared_area = max(de - dw, floor) * max(dn - ds, floor)
    data_area = max(data[2] - data[0], floor) * max(data[3] - data[1], floor)
    ratio = declared_area / data_area
    if ratio > ctx.max_ratio:
        return result(s, 'fail', f'declared bbox is {ratio:.1f}x the data extent '
                      f'(limit {ctx.max_ratio:g}x)', 1, ratio=ratio)
    return result(s, 'pass', f'declared bbox is {ratio:.2f}x the data extent', ratio=ratio)


def _cons_crs(ctx, s):
    declared = ctx.doc.declared_crs()
    if not declared:
        return result(s, 'skip', 'metadata declares no reference system')
    crs = ctx.gdf.crs
    if crs is None:
        return result(s, 'skip', 'dataset has no CRS')
    data_epsg = crs.to_epsg()
    labels = [lbl for lbl, _ in declared]
    epsgs = [e for _, e in declared if e]
    if epsgs:
        if data_epsg in epsgs:
            return result(s, 'pass', f'declared EPSG:{data_epsg} matches the data')
        from pyproj import CRS
        for e in epsgs:
            try:
                if CRS.from_epsg(e).equals(crs, ignore_axis_order=True):
                    return result(s, 'pass', f'declared EPSG:{e} is equivalent to the data CRS')
            except Exception:  # noqa: BLE001
                continue
        data_label = f'EPSG:{data_epsg}' if data_epsg else crs.name
        return result(s, 'fail', f'declared reference system {labels} does not match data CRS {data_label}',
                      1, labels)
    # Only a kind (FGDC geographic/planar) is known.
    kinds = {lbl for lbl in labels if lbl in ('geographic', 'planar')}
    if kinds:
        data_kind = 'geographic' if crs.is_geographic else 'planar'
        if data_kind in kinds:
            return result(s, 'pass', f'declared {data_kind} coordinate system matches the data')
        return result(s, 'fail', f'declared {sorted(kinds)} coordinate system but data CRS is {data_kind}', 1)
    return result(s, 'skip', f'declared reference system {labels} could not be interpreted')


def _cons_feature_count(ctx, s):
    declared = ctx.doc.declared_feature_count()
    if declared is None:
        return result(s, 'skip', 'metadata declares no feature count')
    actual = len(ctx.gdf)
    if declared != actual:
        return result(s, 'fail', f'declared feature count {declared} but dataset has {actual}',
                      abs(declared - actual))
    return result(s, 'pass', f'feature count {actual} matches')


CONSISTENCY_CHECKS: Tuple[CheckSpec, ...] = (
    spec('consistency.bbox_extent', 'Data lies within declared bbox', _cons_bbox_extent),
    spec('consistency.bbox_oversized', 'Declared bbox not much larger than data',
         _cons_bbox_oversized, 'warning'),
    spec('consistency.crs', 'Declared reference system matches data CRS', _cons_crs),
    spec('consistency.feature_count', 'Declared feature count matches data',
         _cons_feature_count, 'warning'),
)


def check_consistency(doc: MetadataDocument, gdf, *, tolerance: float = DEFAULT_BBOX_TOLERANCE_DEG,
                      max_ratio: float = DEFAULT_BBOX_MAX_RATIO) -> Dict[str, dict]:
    """Compare a parsed metadata document against a loaded GeoDataFrame."""
    return run_specs(CONSISTENCY_CHECKS, _ConsistencyCtx(doc, gdf, tolerance, max_ratio))


# --------------------------------------------------------------------------- #
# Entry point: detect and check a metadata file
# --------------------------------------------------------------------------- #

_PARSE_SPEC = spec('metadata.parse', 'Metadata file is readable and recognized', None)


def _parse_failure(path, message, standard='unknown') -> dict:
    res = result(_PARSE_SPEC, 'fail', message, 1)
    return build_report(path, 'metadata', standard, 'Unrecognized metadata', {res['check_id']: res})


def detect_standard(path) -> str:
    """Return 'iso19139' | 'iso19115-3' | 'fgdc' | 'stac-item' | 'stac-collection' |
    'stac-catalog' | 'unknown'."""
    p = Path(path)
    try:
        head = p.read_bytes()[:4096].lstrip(b'\xef\xbb\xbf').lstrip()
    except OSError:
        return 'unknown'
    if head.startswith(b'{'):
        try:
            with open(p, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return 'unknown'
        from geolint.core.stac import detect_stac_type
        t = detect_stac_type(data)
        return f'stac-{t}' if t else 'unknown'
    root, ns, err = _read_xml(p)
    if root is None:
        return 'unknown'
    return _xml_standard(root, ns)


def _xml_standard(root, ns) -> str:
    all_ns = {el.tag.split('}', 1)[0][1:] for el in root.iter()
              if isinstance(el.tag, str) and el.tag.startswith('{')}
    _strip_namespaces(root)
    md, kind = _find_metadata_root(root)
    if md is None:
        return 'unknown'
    if kind == 'fgdc':
        return 'fgdc'
    if any('standards.iso.org/iso/19115/-3' in n for n in all_ns | {ns or ''}):
        return 'iso19115-3'
    return 'iso19139'


def load_metadata(path) -> Tuple[Optional[MetadataDocument], Optional[str]]:
    """Parse a metadata file into a MetadataDocument; returns (doc, error)."""
    p = Path(path)
    if not p.exists():
        return None, f'file not found: {p}'
    standard = detect_standard(p)
    if standard.startswith('stac'):
        with open(p, 'r', encoding='utf-8') as fh:
            return MetadataDocument(standard, data=json.load(fh)), None
    root, ns, err = _read_xml(p)
    if root is None:
        if p.suffix.lower() == '.json':
            return None, 'JSON is not a recognized STAC Item, Collection or Catalog'
        return None, err or 'unrecognized metadata file'
    standard = _xml_standard(root, ns)
    md, _ = _find_metadata_root(root)
    if standard == 'unknown' or md is None:
        return None, (f'unrecognized XML root element <{root.tag}>; expected ISO MD_Metadata '
                      'or FGDC <metadata>')
    if standard == 'fgdc':
        return MetadataDocument(standard, ctx=_FgdcCtx(md)), None
    return MetadataDocument(standard, ctx=_IsoCtx(md, standard)), None


def check_metadata(path, *, dataset=None, gdf=None, config=None) -> dict:
    """
    Validate a metadata file (ISO 19139 / 19115-3, FGDC, or STAC JSON).

    Args:
        path: Metadata file.
        dataset: Optional dataset path; enables the consistency checks.
        gdf: Optional pre-loaded GeoDataFrame for the consistency checks.
        config: Optional Config; thresholds ``metadata_bbox_tolerance_deg`` and
            ``metadata_bbox_max_ratio`` tune the consistency checks.

    Returns:
        A report dict (see :func:`build_report`).
    """
    doc, err = load_metadata(path)
    if doc is None:
        return _parse_failure(path, err)

    if doc.standard.startswith('stac'):
        from geolint.core.stac import check_stac_dict
        report = check_stac_dict(doc.data, path=path)
    else:
        specs = FGDC_CHECKS if doc.standard == 'fgdc' else ISO_CHECKS
        checks = run_specs(specs, doc.ctx)
        report = build_report(path, 'metadata', doc.standard, _STANDARD_TITLES[doc.standard], checks)

    if dataset is not None or gdf is not None:
        tol = float(config.threshold('metadata_bbox_tolerance_deg', DEFAULT_BBOX_TOLERANCE_DEG)) \
            if config is not None else DEFAULT_BBOX_TOLERANCE_DEG
        ratio = float(config.threshold('metadata_bbox_max_ratio', DEFAULT_BBOX_MAX_RATIO)) \
            if config is not None else DEFAULT_BBOX_MAX_RATIO
        load_spec = spec('consistency.dataset', 'Dataset loads for consistency checks', None)
        if gdf is None:
            try:
                from geolint.core.validation import load_dataset
                gdf = load_dataset(dataset)
            except Exception as e:  # noqa: BLE001
                checks = dict(report['checks'])
                checks[load_spec.id] = result(load_spec, 'fail', f'cannot load dataset: {e}', 1)
                return build_report(path, 'metadata', report['standard'], report['title'], checks,
                                    {**report['info'], 'dataset': str(dataset)})
        checks = dict(report['checks'])
        checks.update(check_consistency(doc, gdf, tolerance=tol, max_ratio=ratio))
        report = build_report(path, 'metadata', report['standard'], report['title'], checks,
                              {**report['info'], 'dataset': str(dataset) if dataset else None})
    return report


# --------------------------------------------------------------------------- #
# Metadata generation
# --------------------------------------------------------------------------- #

NS = {
    'gmd': 'http://www.isotc211.org/2005/gmd',
    'gco': 'http://www.isotc211.org/2005/gco',
    'gml': 'http://www.opengis.net/gml/3.2',
    'xsi': 'http://www.w3.org/2001/XMLSchema-instance',
}
_ISO_CODELIST = 'http://standards.iso.org/iso/19139/resources/gmxCodelists.xml'
_FORMAT_NAMES = {
    '.gpkg': 'GeoPackage', '.geojson': 'GeoJSON', '.json': 'GeoJSON', '.shp': 'ESRI Shapefile',
    '.zip': 'ESRI Shapefile (zipped)', '.parquet': 'GeoParquet', '.fgb': 'FlatGeobuf',
    '.csv': 'CSV', '.kml': 'KML', '.gml': 'GML',
}

TODO = 'TODO'


def _dtype_name(dtype) -> str:
    kind = getattr(dtype, 'kind', 'O')
    return {'i': 'Integer', 'u': 'Integer', 'f': 'Real', 'b': 'Boolean',
            'M': 'Date', 'm': 'Duration'}.get(kind, 'String')


def describe_dataset(gdf, path=None) -> dict:
    """Facts about a dataset used to fill a metadata skeleton."""
    bbox = None
    try:
        bbox = data_bounds_wgs84(gdf)
    except Exception:  # noqa: BLE001
        bbox = None
    epsg = gdf.crs.to_epsg() if gdf.crs is not None else None
    geom_types = sorted({t for t in gdf.geom_type.dropna().unique()}) if len(gdf) else []
    attrs = []
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue
        series = gdf[col]
        entry = {'name': str(col), 'type': _dtype_name(series.dtype)}
        if entry['type'] in ('Integer', 'Real') and series.notna().any():
            entry['min'] = float(series.min())
            entry['max'] = float(series.max())
        attrs.append(entry)
    created = _dt.date.today()
    if path is not None and Path(path).exists():
        created = _dt.date.fromtimestamp(Path(path).stat().st_mtime)
    p = Path(path) if path is not None else None
    return {
        'name': p.stem if p is not None else 'dataset',
        'format': _FORMAT_NAMES.get(p.suffix.lower(), p.suffix.lstrip('.').upper()) if p else 'unknown',
        'bbox': bbox,
        'epsg': epsg,
        'crs_name': gdf.crs.name if gdf.crs is not None else None,
        'crs_geographic': bool(gdf.crs.is_geographic) if gdf.crs is not None else None,
        'geometry_types': geom_types,
        'feature_count': int(len(gdf)),
        'attributes': attrs,
        'created': created,
    }


def _iso_object_type(types: List[str]) -> str:
    kinds = set()
    for t in types:
        if 'Point' in t:
            kinds.add('point')
        elif 'Line' in t:
            kinds.add('curve')
        elif 'Polygon' in t:
            kinds.add('surface')
        else:
            kinds.add('complex')
    return kinds.pop() if len(kinds) == 1 else 'complex'


def _q(tag: str) -> str:
    prefix, local = tag.split(':')
    return f'{{{NS[prefix]}}}{local}'


def _sub(parent, tag, text=None, **attrs) -> ET.Element:
    el = ET.SubElement(parent, _q(tag), {(_q(k) if ':' in k else k): v for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def _cs(parent, tag, text) -> ET.Element:
    el = _sub(parent, tag)
    _sub(el, 'gco:CharacterString', text)
    return el


def _code(parent, tag, code_tag, value) -> ET.Element:
    el = _sub(parent, tag)
    list_name = code_tag.split(':')[1]
    _sub(el, code_tag, value, codeList=f'{_ISO_CODELIST}#{list_name}', codeListValue=value)
    return el


def _iso_party(parent, tag, email):
    party = _sub(_sub(parent, tag), 'gmd:CI_ResponsibleParty')
    _cs(party, 'gmd:organisationName', f'{TODO}: organisation name')
    info = _sub(_sub(party, 'gmd:contactInfo'), 'gmd:CI_Contact')
    addr = _sub(_sub(info, 'gmd:address'), 'gmd:CI_Address')
    _cs(addr, 'gmd:electronicMailAddress', email or f'{TODO}: contact e-mail')
    _code(party, 'gmd:role', 'gmd:CI_RoleCode', 'pointOfContact')


def _generate_iso19139(facts, title, abstract, email) -> ET.Element:
    for prefix, uri in NS.items():
        ET.register_namespace(prefix, uri)
    md = ET.Element(_q('gmd:MD_Metadata'))
    _cs(md, 'gmd:fileIdentifier', str(uuid.uuid4()))
    _code(md, 'gmd:language', 'gmd:LanguageCode', f'{TODO}: ISO 639-2 language code')
    _code(md, 'gmd:characterSet', 'gmd:MD_CharacterSetCode', 'utf8')
    _code(md, 'gmd:hierarchyLevel', 'gmd:MD_ScopeCode', 'dataset')
    _iso_party(md, 'gmd:contact', email)
    _sub(_sub(md, 'gmd:dateStamp'), 'gco:Date', _dt.date.today().isoformat())
    _cs(md, 'gmd:metadataStandardName', 'ISO 19115:2003/19139')
    _cs(md, 'gmd:metadataStandardVersion', '1.0')

    vsr = _sub(_sub(md, 'gmd:spatialRepresentationInfo'), 'gmd:MD_VectorSpatialRepresentation')
    go = _sub(_sub(vsr, 'gmd:geometricObjects'), 'gmd:MD_GeometricObjects')
    _code(go, 'gmd:geometricObjectType', 'gmd:MD_GeometricObjectTypeCode',
          _iso_object_type(facts['geometry_types']))
    _sub(_sub(go, 'gmd:geometricObjectCount'), 'gco:Integer', facts['feature_count'])

    rs = _sub(_sub(_sub(_sub(md, 'gmd:referenceSystemInfo'), 'gmd:MD_ReferenceSystem'),
                   'gmd:referenceSystemIdentifier'), 'gmd:RS_Identifier')
    if facts['epsg']:
        _cs(rs, 'gmd:code', f"EPSG:{facts['epsg']}")
        _cs(rs, 'gmd:codeSpace', 'EPSG')
    else:
        _cs(rs, 'gmd:code', f"{TODO}: reference system code"
            + (f" ({facts['crs_name']})" if facts['crs_name'] else ''))

    ident = _sub(_sub(md, 'gmd:identificationInfo'), 'gmd:MD_DataIdentification')
    cit = _sub(_sub(ident, 'gmd:citation'), 'gmd:CI_Citation')
    _cs(cit, 'gmd:title', title or facts['name'])
    cdate = _sub(_sub(cit, 'gmd:date'), 'gmd:CI_Date')
    _sub(_sub(cdate, 'gmd:date'), 'gco:Date', facts['created'].isoformat())
    _code(cdate, 'gmd:dateType', 'gmd:CI_DateTypeCode', 'creation')
    _cs(ident, 'gmd:abstract', abstract or f'{TODO}: describe the dataset')
    _iso_party(ident, 'gmd:pointOfContact', email)
    kw = _sub(_sub(ident, 'gmd:descriptiveKeywords'), 'gmd:MD_Keywords')
    _cs(kw, 'gmd:keyword', f'{TODO}: keyword')
    lc = _sub(_sub(ident, 'gmd:resourceConstraints'), 'gmd:MD_LegalConstraints')
    _cs(lc, 'gmd:useLimitation', f'{TODO}: use limitations')
    _cs(lc, 'gmd:otherConstraints', f'{TODO}: access constraints / licence')
    _code(ident, 'gmd:spatialRepresentationType', 'gmd:MD_SpatialRepresentationTypeCode', 'vector')
    _code(ident, 'gmd:language', 'gmd:LanguageCode', f'{TODO}: ISO 639-2 language code')
    _code(ident, 'gmd:characterSet', 'gmd:MD_CharacterSetCode', 'utf8')
    tc = _sub(ident, 'gmd:topicCategory')
    _sub(tc, 'gmd:MD_TopicCategoryCode', f'{TODO}: MD_TopicCategoryCode value')
    gb = _sub(_sub(_sub(_sub(ident, 'gmd:extent'), 'gmd:EX_Extent'), 'gmd:geographicElement'),
              'gmd:EX_GeographicBoundingBox')
    bbox = facts['bbox']
    for name, idx in (('westBoundLongitude', 0), ('eastBoundLongitude', 2),
                      ('southBoundLatitude', 1), ('northBoundLatitude', 3)):
        val = f'{bbox[idx]:.6f}' if bbox else f'{TODO}: {name}'
        _sub(_sub(gb, f'gmd:{name}'), 'gco:Decimal', val)
    attrs = '; '.join(f"{a['name']} ({a['type']})" for a in facts['attributes']) or 'none'
    _cs(ident, 'gmd:supplementalInformation',
        f"Geometry types: {', '.join(facts['geometry_types']) or 'none'}. "
        f"Feature count: {facts['feature_count']}. Attributes: {attrs}.")

    fcd = _sub(_sub(md, 'gmd:contentInfo'), 'gmd:MD_FeatureCatalogueDescription')
    _sub(_sub(fcd, 'gmd:includedWithDataset'), 'gco:Boolean', 'false')
    ft = _sub(fcd, 'gmd:featureTypes')
    _sub(ft, 'gco:LocalName', facts['name'])
    _sub(fcd, 'gmd:featureCatalogueCitation', **{'gco:nilReason': 'missing'})

    fmt = _sub(_sub(_sub(_sub(md, 'gmd:distributionInfo'), 'gmd:MD_Distribution'),
                    'gmd:distributionFormat'), 'gmd:MD_Format')
    _cs(fmt, 'gmd:name', facts['format'])
    _sub(fmt, 'gmd:version', **{'gco:nilReason': 'unknown'})

    dq = _sub(_sub(md, 'gmd:dataQualityInfo'), 'gmd:DQ_DataQuality')
    _code(_sub(_sub(dq, 'gmd:scope'), 'gmd:DQ_Scope'), 'gmd:level', 'gmd:MD_ScopeCode', 'dataset')
    lin = _sub(_sub(dq, 'gmd:lineage'), 'gmd:LI_Lineage')
    _cs(lin, 'gmd:statement', f'{TODO}: describe the sources and processing steps')
    return md


def _fgdc_sub(parent, tag, text=None) -> ET.Element:
    el = ET.SubElement(parent, tag)
    if text is not None:
        el.text = str(text)
    return el


def _sdts_type(geom_type: str) -> str:
    if 'Point' in geom_type:
        return 'Entity point'
    if 'Line' in geom_type:
        return 'String'
    if 'Polygon' in geom_type:
        return 'G-polygon'
    return 'Composite object'


def _generate_fgdc(facts, title, abstract, email) -> ET.Element:
    s = _fgdc_sub
    md = ET.Element('metadata')
    idinfo = s(md, 'idinfo')
    citeinfo = s(s(idinfo, 'citation'), 'citeinfo')
    s(citeinfo, 'origin', f'{TODO}: originator')
    s(citeinfo, 'pubdate', facts['created'].strftime('%Y%m%d'))
    s(citeinfo, 'title', title or facts['name'])
    s(citeinfo, 'geoform', 'vector digital data')
    descript = s(idinfo, 'descript')
    s(descript, 'abstract', abstract or f'{TODO}: describe the dataset')
    s(descript, 'purpose', f'{TODO}: purpose')
    tp = s(idinfo, 'timeperd')
    s(s(s(tp, 'timeinfo'), 'sngdate'), 'caldate', facts['created'].strftime('%Y%m%d'))
    s(tp, 'current', 'file modification date')
    status = s(idinfo, 'status')
    s(status, 'progress', f'{TODO}: Complete, In work or Planned')
    s(status, 'update', f'{TODO}: maintenance frequency')
    bounding = s(s(idinfo, 'spdom'), 'bounding')
    bbox = facts['bbox']
    for name, idx in (('westbc', 0), ('eastbc', 2), ('northbc', 3), ('southbc', 1)):
        s(bounding, name, f'{bbox[idx]:.6f}' if bbox else f'{TODO}: {name}')
    theme = s(s(idinfo, 'keywords'), 'theme')
    s(theme, 'themekt', 'None')
    s(theme, 'themekey', f'{TODO}: keyword')
    s(idinfo, 'accconst', f'{TODO}: access constraints')
    s(idinfo, 'useconst', f'{TODO}: use constraints')
    cnt = s(s(idinfo, 'ptcontac'), 'cntinfo')
    s(s(cnt, 'cntorgp'), 'cntorg', f'{TODO}: organisation name')
    s(cnt, 'cntemail', email or f'{TODO}: contact e-mail')

    spdo = s(md, 'spdoinfo')
    s(spdo, 'direct', 'Vector')
    if facts['geometry_types']:
        ptv = s(spdo, 'ptvctinf')
        term = s(ptv, 'sdtsterm')
        s(term, 'sdtstype', _sdts_type(facts['geometry_types'][0]) if len(facts['geometry_types']) == 1
          else 'Composite object')
        s(term, 'ptvctcnt', facts['feature_count'])

    horiz = s(s(md, 'spref'), 'horizsys')
    if facts['crs_geographic'] is True:
        geo = s(horiz, 'geograph')
        s(geo, 'latres', '0.000001')
        s(geo, 'longres', '0.000001')
        s(geo, 'geogunit', 'Decimal degrees')
        if facts['epsg']:
            s(s(horiz, 'geodetic'), 'horizdn', f"{facts['crs_name']} (EPSG:{facts['epsg']})")
    elif facts['crs_geographic'] is False:
        mapproj = s(s(horiz, 'planar'), 'mapproj')
        s(mapproj, 'mapprojn', facts['crs_name'] or f'{TODO}: projection name')
        params = s(mapproj, 'mapprojp')
        s(params, 'otherprj', f"EPSG:{facts['epsg']}" if facts['epsg']
          else f'{TODO}: projection definition')
    else:
        s(s(horiz, 'local'), 'localdes', f'{TODO}: coordinate system (dataset has no CRS)')

    detailed = s(s(md, 'eainfo'), 'detailed')
    enttyp = s(detailed, 'enttyp')
    s(enttyp, 'enttypl', facts['name'])
    s(enttyp, 'enttypd', f'{TODO}: entity type definition')
    s(enttyp, 'enttypds', 'Producer defined')
    for a in facts['attributes']:
        attr = s(detailed, 'attr')
        s(attr, 'attrlabl', a['name'])
        s(attr, 'attrdef', f"{TODO}: definition of {a['name']} ({a['type']})")
        s(attr, 'attrdefs', 'Producer defined')
        dom = s(attr, 'attrdomv')
        if 'min' in a:
            rdom = s(dom, 'rdom')
            s(rdom, 'rdommin', repr(a['min']))
            s(rdom, 'rdommax', repr(a['max']))
        else:
            s(dom, 'udom', f"{a['type']} values")

    dig = s(s(s(s(md, 'distinfo'), 'stdorder'), 'digform'), 'digtinfo')
    s(dig, 'formname', facts['format'])

    meta = s(md, 'metainfo')
    s(meta, 'metd', _dt.date.today().strftime('%Y%m%d'))
    mc = s(s(meta, 'metc'), 'cntinfo')
    s(s(mc, 'cntorgp'), 'cntorg', f'{TODO}: organisation name')
    s(mc, 'cntemail', email or f'{TODO}: contact e-mail')
    s(meta, 'metstdn', 'FGDC Content Standard for Digital Geospatial Metadata')
    s(meta, 'metstdv', 'FGDC-STD-001-1998')
    return md


GENERATE_STANDARDS = ('iso19139', 'fgdc')


def generate_metadata(dataset=None, *, gdf=None, standard: str = 'iso19139', title: str = None,
                      abstract: str = None, contact_email: str = None) -> str:
    """
    Generate a metadata skeleton (XML text) for a dataset.

    Values inferred from the data: WGS84 bounding box, CRS (EPSG code), geometry
    type, feature count, attribute list, file format and dates. Everything else
    is written as a ``TODO`` placeholder that :func:`check_metadata` reports as a
    warning.
    """
    if standard not in GENERATE_STANDARDS:
        raise ValueError(f'unsupported standard {standard!r}; choose from {GENERATE_STANDARDS}')
    if gdf is None:
        from geolint.core.validation import load_dataset
        gdf = load_dataset(dataset)
    facts = describe_dataset(gdf, dataset)
    if standard == 'fgdc':
        root = _generate_fgdc(facts, title, abstract, contact_email)
    else:
        root = _generate_iso19139(facts, title, abstract, contact_email)
    ET.indent(root, space='  ')
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'

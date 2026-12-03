"""
CRS diagnostics and datum transformation helpers.

This module holds the checks grouped under ``checks['crs']`` by
:func:`geolint.core.checks.run_checks`:

- ``axis_order_swapped``: geographic data stored as lat/lon instead of lon/lat.
- ``crs_unit_mismatch``: coordinates whose magnitude does not match the CRS
  unit (degrees in a metre CRS, feet in a metre CRS, metres in a degree CRS).
- ``crs_extent_mismatch``: features outside the declared CRS's area of use,
  which usually means a wrong ``.prj`` or a wrong ``--assign-crs``.

It also provides the datum transformation listing / selection used by
``geolint info --transformations`` and ``geolint fix --transformation``, the
``--swap-axes`` repair, and the extra CRS details (compound / vertical CRS,
dynamic datum, coordinate epoch) reported by ``get_crs_info``.

All heuristics are deliberately conservative: a check only flags a dataset
when a swapped / rescaled interpretation of the coordinates is clearly more
plausible than the coordinates as stored.
"""

import json
import math
import warnings
from typing import Dict, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import shapely
from pyproj import CRS, Transformer
from pyproj.transformer import AreaOfInterest, TransformerGroup

from geolint.core._landmask import is_land

_MAX_SAMPLE = 20

# Sampling caps keep the heuristics fast on very large datasets.
_MAX_SAMPLE_FEATURES = 5000
_MAX_SAMPLE_COORDS = 20000

# Threshold defaults (overridable from [thresholds] in geolint.toml).
CRS_THRESHOLD_DEFAULTS: Dict[str, float] = {
    # Margin, in degrees, added around the CRS area of use before a feature
    # counts as outside it. Generous on purpose: UTM / national grids are
    # routinely used a few degrees beyond their official extent.
    'crs_extent_margin_deg': 5.0,
    # Minimum combined confidence before axis_order_swapped is reported.
    'axis_swap_min_confidence': 0.7,
    # Minimum combined confidence before crs_unit_mismatch is reported.
    'crs_unit_min_confidence': 0.7,
}

# Fraction cut-offs used by the "as stored vs alternative" comparisons.
_LOW_FRACTION = 0.1
_HIGH_FRACTION = 0.9

# Minimum number of distinct sampled coordinates for the land-mask evidence.
_MIN_LAND_POINTS = 3
_MIN_LAND_POINTS_FULL = 10

_FOOT_M = 0.3048
_US_FOOT_M = 1200.0 / 3937.0


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def horizontal_crs(crs: Optional[CRS]) -> Optional[CRS]:
    """
    Return the horizontal component of a CRS.

    Bound CRSs are unwrapped to their source CRS and compound CRSs to their
    first geographic or projected component. Returns None when ``crs`` is None.
    """
    if crs is None:
        return None
    crs = CRS.from_user_input(crs)
    if crs.is_bound and crs.source_crs is not None:
        crs = crs.source_crs
    if crs.is_compound:
        for sub in crs.sub_crs_list:
            if sub.is_bound and sub.source_crs is not None:
                sub = sub.source_crs
            if sub.is_geographic or sub.is_projected:
                return sub
    return crs


def _vertical_crs(crs: Optional[CRS]) -> Optional[CRS]:
    if crs is None:
        return None
    if crs.is_bound and crs.source_crs is not None:
        crs = crs.source_crs
    if crs.is_compound:
        # pyproj reports is_vertical=True for a compound CRS that contains a
        # vertical component, so look at the components explicitly.
        for sub in crs.sub_crs_list:
            if sub.is_bound and sub.source_crs is not None:
                sub = sub.source_crs
            if sub.is_vertical and not sub.is_compound:
                return sub
        return None
    if crs.is_vertical:
        return crs
    return None


def area_of_use_bounds(crs: Optional[CRS]) -> Optional[Tuple[float, float, float, float]]:
    """
    Return (west, south, east, north) in degrees for a CRS, or None.

    Falls back to the matching EPSG definition when the CRS itself (for
    example one parsed from an ESRI ``.prj``) carries no area of use.
    """
    if crs is None:
        return None
    aou = None
    try:
        aou = crs.area_of_use
    except Exception:
        aou = None
    if aou is None:
        try:
            epsg = crs.to_epsg()
            if epsg:
                aou = CRS.from_epsg(epsg).area_of_use
        except Exception:
            aou = None
    if aou is None:
        return None
    return (float(aou.west), float(aou.south), float(aou.east), float(aou.north))


def _area_of_use_name(crs: CRS) -> Optional[str]:
    try:
        if crs.area_of_use is not None:
            return crs.area_of_use.name
        epsg = crs.to_epsg()
        if epsg:
            aou = CRS.from_epsg(epsg).area_of_use
            return aou.name if aou is not None else None
    except Exception:
        return None
    return None


def _lon_span(aou) -> float:
    w, _, e, _ = aou
    return (e - w) if w <= e else (360.0 - w + e)


def _is_global(aou) -> bool:
    return _lon_span(aou) >= 359.0 and (aou[3] - aou[1]) >= 170.0


def inside_area_of_use(lon, lat, aou, margin_deg: float = 0.0) -> np.ndarray:
    """
    Vectorised test of lon/lat points against an area of use (with margin).

    Handles areas that cross the antimeridian (west > east). Non-finite
    coordinates are never inside.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    w, s, e, n = aou
    finite = np.isfinite(lon) & np.isfinite(lat)
    lat_ok = (lat >= s - margin_deg) & (lat <= n + margin_deg)
    if _lon_span(aou) + 2 * margin_deg >= 360.0:
        lon_ok = (lon >= -180.0 - margin_deg) & (lon <= 180.0 + margin_deg)
    elif w <= e:
        lon_ok = (lon >= w - margin_deg) & (lon <= e + margin_deg)
    else:
        lon_ok = (lon >= w - margin_deg) | (lon <= e + margin_deg)
    return finite & lat_ok & lon_ok


def _usable_geometries(gdf: gpd.GeoDataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return (positions, geometries) of non-null, non-empty geometries."""
    geoms = np.asarray(gdf.geometry.array, dtype=object)
    if len(geoms) == 0:
        return np.array([], dtype=int), geoms
    ok = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    positions = np.nonzero(ok)[0]
    return positions, geoms[positions]


def _sample_coordinates(geoms: np.ndarray) -> np.ndarray:
    """Return an (N, 2) array of sampled x/y coordinates from ``geoms``."""
    if len(geoms) == 0:
        return np.empty((0, 2))
    if len(geoms) > _MAX_SAMPLE_FEATURES:
        idx = np.linspace(0, len(geoms) - 1, _MAX_SAMPLE_FEATURES).astype(int)
        geoms = geoms[idx]
    coords = shapely.get_coordinates(geoms)
    if len(coords) > _MAX_SAMPLE_COORDS:
        idx = np.linspace(0, len(coords) - 1, _MAX_SAMPLE_COORDS).astype(int)
        coords = coords[idx]
    finite = np.isfinite(coords).all(axis=1)
    return coords[finite]


def _angular_to_degrees(crs: CRS) -> float:
    """Multiplier turning the CRS's angular unit into degrees (1.0 for degree)."""
    try:
        factor = crs.axis_info[0].unit_conversion_factor  # radians per unit
        if factor:
            return float(factor) * 180.0 / math.pi
    except Exception:
        pass
    return 1.0


def _linear_unit_factor(crs: CRS) -> Optional[float]:
    """Metres per CRS unit for a projected CRS, or None if unknown."""
    try:
        factor = crs.axis_info[0].unit_conversion_factor
        return float(factor) if factor else None
    except Exception:
        return None


def _unit_name(crs: CRS) -> Optional[str]:
    try:
        return crs.axis_info[0].unit_name if crs.axis_info else None
    except Exception:
        return None


def _to_geodetic(crs: CRS):
    """Return a vectorised x, y -> lon, lat function for ``crs``."""
    if crs.is_geographic:
        scale = _angular_to_degrees(crs)
        return lambda x, y: (np.asarray(x, dtype=float) * scale,
                             np.asarray(y, dtype=float) * scale)
    geod = crs.geodetic_crs
    transformer = Transformer.from_crs(crs, geod, always_xy=True)
    scale = _angular_to_degrees(geod)

    def _fn(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        with np.errstate(all='ignore'):
            lon, lat = transformer.transform(x, y, errcheck=False)
        lon = np.asarray(lon, dtype=float) * scale
        lat = np.asarray(lat, dtype=float) * scale
        bad = ~(np.isfinite(lon) & np.isfinite(lat))
        if bad.any():
            lon = np.where(bad, np.nan, lon)
            lat = np.where(bad, np.nan, lat)
        return lon, lat

    return _fn


def _combine(confidences: List[float]) -> float:
    """Combine independent evidence confidences (noisy-OR)."""
    remaining = 1.0
    for c in confidences:
        remaining *= (1.0 - c)
    return 1.0 - remaining


def _frac(mask: np.ndarray) -> float:
    return float(np.mean(mask)) if len(mask) else 0.0


def _not_applicable(reason: str, **extra) -> Dict:
    out = {'applicable': False, 'reason': reason}
    out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Check: axis order swapped
# ---------------------------------------------------------------------------

def check_axis_order_swapped(gdf: gpd.GeoDataFrame, *,
                             min_confidence: float = 0.7) -> Dict:
    """
    Detect geographic data stored as lat/lon instead of lon/lat.

    Evidence (each independent, combined with a noisy-OR):

    - y values outside [-90, 90] (impossible latitudes) while every x fits in
      [-90, 90] and every y fits in [-180, 180]: swapping makes all
      coordinates valid. Confidence 0.95.
    - Regional CRS: at most 10% of points fall inside the CRS area of use as
      stored but at least 90% do once swapped. Confidence 0.85.
    - Land mask: at most 10% of points are on land as stored but at least 90%
      are once swapped. Confidence 0.75 (0.6 with fewer than 10 points; not
      used with fewer than 3).

    Args:
        gdf: GeoDataFrame to check.
        min_confidence: Combined confidence at which ``swapped`` is True.

    Returns:
        Dict with ``applicable``, ``swapped``, ``confidence``, ``evidence``
        (list of strings), ``sampled_coordinates``, ``land_fraction``,
        ``area_of_use_fraction``, ``feature_count`` and ``sample_indices``.
    """
    base = {'swapped': False, 'confidence': 0.0, 'evidence': [],
            'feature_count': 0, 'sample_indices': []}
    if gdf.empty:
        return _not_applicable('empty dataset', **base)
    if gdf.crs is None:
        return _not_applicable('no CRS', **base)
    crs = horizontal_crs(gdf.crs)
    if crs is None or not crs.is_geographic:
        return _not_applicable('CRS is not geographic', **base)

    positions, geoms = _usable_geometries(gdf)
    coords = _sample_coordinates(geoms)
    if len(coords) == 0:
        return _not_applicable('no coordinates', **base)

    scale = _angular_to_degrees(crs)
    x = coords[:, 0] * scale
    y = coords[:, 1] * scale
    evidence: List[str] = []
    confidences: List[float] = []

    # 1. Impossible latitudes that become valid once swapped.
    y_bad = np.abs(y) > 90.0
    if y_bad.any() and (np.abs(x) <= 90.0).all() and (np.abs(y) <= 180.0).all():
        confidences.append(0.95)
        evidence.append(
            f"{int(y_bad.sum())} of {len(y)} sampled y values exceed +/-90 (impossible "
            "latitudes) while all x values fit within +/-90; swapping makes every "
            "coordinate a valid lon/lat"
        )

    # 2. Area of use of a regional CRS.
    aou = area_of_use_bounds(crs)
    aou_fraction = None
    if aou is not None and not _is_global(aou):
        stored = _frac(inside_area_of_use(x, y, aou, 0.5))
        swapped = _frac(inside_area_of_use(y, x, aou, 0.5))
        aou_fraction = {'as_stored': round(stored, 3), 'swapped': round(swapped, 3)}
        if stored <= _LOW_FRACTION and swapped >= _HIGH_FRACTION:
            confidences.append(0.85)
            evidence.append(
                f"{stored:.0%} of points fall inside the CRS area of use as stored, "
                f"{swapped:.0%} after swapping x/y"
            )

    # 3. Land mask.
    distinct = len(np.unique(np.round(coords, 6), axis=0))
    land_stored = _frac(is_land(x, y))
    land_swapped = _frac(is_land(y, x))
    land_fraction = {'as_stored': round(land_stored, 3), 'swapped': round(land_swapped, 3)}
    if (distinct >= _MIN_LAND_POINTS and land_stored <= _LOW_FRACTION
            and land_swapped >= _HIGH_FRACTION):
        conf = 0.75 if distinct >= _MIN_LAND_POINTS_FULL else 0.6
        confidences.append(conf)
        evidence.append(
            f"{land_stored:.0%} of points are on land as stored, "
            f"{land_swapped:.0%} after swapping x/y"
        )

    confidence = _combine(confidences)
    swapped_flag = confidence >= min_confidence
    return {
        'applicable': True,
        'swapped': bool(swapped_flag),
        'confidence': round(confidence, 3),
        'min_confidence': min_confidence,
        'evidence': evidence,
        'sampled_coordinates': int(len(coords)),
        'land_fraction': land_fraction,
        'area_of_use_fraction': aou_fraction,
        'feature_count': int(len(positions)) if swapped_flag else 0,
        'sample_indices': [int(p) for p in positions[:_MAX_SAMPLE]] if swapped_flag else [],
        'suggested_fix': 'geolint fix --swap-axes' if swapped_flag else None,
    }


# ---------------------------------------------------------------------------
# Check: unit mismatch
# ---------------------------------------------------------------------------

def check_crs_unit_mismatch(gdf: gpd.GeoDataFrame, *,
                            min_confidence: float = 0.7,
                            margin_deg: float = 5.0) -> Dict:
    """
    Detect coordinates whose magnitude does not match the CRS unit.

    Geographic CRS: at least 90% of coordinates outside the lon/lat range with
    magnitudes above 1000 look like projected metres or feet (confidence 0.9).

    Projected CRS: the coordinates as stored are compared with alternative
    interpretations. An alternative wins when at most 10% of points fall in
    the CRS area of use (expanded by ``margin_deg``) as stored and at least
    90% do under the alternative:

    - degrees (all values within +/-180 / +/-90): confidence 0.85, plus a
      land-mask signal (0.75) when the stored points are at sea but the
      degree reading is on land;
    - feet stored in a metre CRS, or metres stored in a foot CRS: 0.8.

    Returns:
        Dict with ``applicable``, ``mismatch``, ``crs_unit``,
        ``suspected_unit``, ``confidence``, ``evidence``.
    """
    base = {'mismatch': False, 'confidence': 0.0, 'evidence': [],
            'crs_unit': None, 'suspected_unit': None}
    if gdf.empty:
        return _not_applicable('empty dataset', **base)
    if gdf.crs is None:
        return _not_applicable('no CRS', **base)
    crs = horizontal_crs(gdf.crs)
    if crs is None or not (crs.is_geographic or crs.is_projected):
        return _not_applicable('CRS is neither geographic nor projected', **base)

    _, geoms = _usable_geometries(gdf)
    coords = _sample_coordinates(geoms)
    if len(coords) == 0:
        return _not_applicable('no coordinates', **base)

    x = coords[:, 0]
    y = coords[:, 1]
    unit = _unit_name(crs)
    candidates: Dict[str, Tuple[List[float], List[str]]] = {}

    def _add(unit_name, conf, text):
        confs, texts = candidates.setdefault(unit_name, ([], []))
        confs.append(conf)
        texts.append(text)

    if crs.is_geographic:
        scale = _angular_to_degrees(crs)
        lon, lat = x * scale, y * scale
        out = (np.abs(lon) > 180.0) | (np.abs(lat) > 90.0)
        biggest = float(np.max(np.abs(coords))) if len(coords) else 0.0
        if _frac(out) >= _HIGH_FRACTION and biggest > 1000.0:
            _add('metre or foot (projected coordinates)', 0.9,
                 f"{_frac(out):.0%} of coordinates are outside the lon/lat range with "
                 f"magnitudes up to {biggest:,.0f}; the data look projected")
    else:
        aou = area_of_use_bounds(crs)
        to_geo = _to_geodetic(crs)
        lon, lat = to_geo(x, y)
        stored_inside = _frac(inside_area_of_use(lon, lat, aou, margin_deg)) if aou else None

        # Degrees stored in a linear CRS.
        if (np.abs(x) <= 180.0).all() and (np.abs(y) <= 90.0).all():
            if aou is not None:
                deg_inside = _frac(inside_area_of_use(x, y, aou, margin_deg))
                if stored_inside <= _LOW_FRACTION and deg_inside >= _HIGH_FRACTION:
                    _add('degree', 0.85,
                         f"values fit within +/-180/+/-90; read as lon/lat, {deg_inside:.0%} "
                         f"fall inside the CRS area of use versus {stored_inside:.0%} as "
                         f"{unit or 'stored'}")
            distinct = len(np.unique(np.round(coords, 6), axis=0))
            if distinct >= _MIN_LAND_POINTS:
                land_stored = _frac(is_land(lon, lat))
                land_deg = _frac(is_land(x, y))
                if land_stored <= _LOW_FRACTION and land_deg >= _HIGH_FRACTION:
                    _add('degree', 0.75 if distinct >= _MIN_LAND_POINTS_FULL else 0.6,
                         f"read as lon/lat, {land_deg:.0%} of points are on land versus "
                         f"{land_stored:.0%} as {unit or 'stored'}")

        # Feet versus metres.
        factor = _linear_unit_factor(crs)
        if aou is not None and factor and stored_inside is not None \
                and stored_inside <= _LOW_FRACTION:
            for name, metres in (('metre', 1.0), ('foot', _FOOT_M)):
                ratio = metres / factor
                if abs(ratio - 1.0) < 0.01:
                    continue
                alt_lon, alt_lat = to_geo(x * ratio, y * ratio)
                alt_inside = _frac(inside_area_of_use(alt_lon, alt_lat, aou, margin_deg))
                if alt_inside >= _HIGH_FRACTION:
                    _add(name, 0.8,
                         f"rescaled by {ratio:.4f} ({name} to {unit}), {alt_inside:.0%} of "
                         f"points fall inside the CRS area of use versus {stored_inside:.0%} "
                         "as stored")

    best_unit, best_conf, best_evidence = None, 0.0, []
    for name, (confs, texts) in candidates.items():
        conf = _combine(confs)
        if conf > best_conf:
            best_unit, best_conf, best_evidence = name, conf, texts

    mismatch = best_conf >= min_confidence
    return {
        'applicable': True,
        'mismatch': bool(mismatch),
        'crs_unit': unit,
        'suspected_unit': best_unit if mismatch else None,
        'confidence': round(best_conf, 3),
        'min_confidence': min_confidence,
        'evidence': best_evidence,
        'sampled_coordinates': int(len(coords)),
    }


# ---------------------------------------------------------------------------
# Check: extent outside area of use
# ---------------------------------------------------------------------------

def _suggest_crs(bounds) -> List[Dict]:
    """Reuse infer_crs on the data bounds (ignoring the declared CRS)."""
    from geolint.core.crs import infer_crs
    from shapely.geometry import box

    minx, miny, maxx, maxy = (float(v) for v in bounds)
    probe = gpd.GeoDataFrame(geometry=[box(minx, miny, maxx, maxy)], crs=None)
    return infer_crs(probe)


def check_crs_extent_mismatch(gdf: gpd.GeoDataFrame, *,
                              margin_deg: float = 5.0) -> Dict:
    """
    Flag features that fall outside the declared CRS's area of use.

    A feature is outside when none of its bounding-box corners or centre,
    converted to lon/lat, lies within the area of use expanded by
    ``margin_deg`` degrees. Coordinates that cannot be converted at all (out
    of the projection's domain) count as outside.

    Returns:
        Dict with ``applicable``, ``outside_count``, ``outside_fraction``,
        ``area_of_use`` (west/south/east/north/name), ``data_bounds_lonlat``,
        ``margin_deg``, ``sample_indices`` and ``suggested_crs`` (from
        ``infer_crs``, only when something is outside).
    """
    base = {'outside_count': 0, 'outside_fraction': 0.0, 'sample_indices': [],
            'suggested_crs': []}
    if gdf.empty:
        return _not_applicable('empty dataset', **base)
    if gdf.crs is None:
        return _not_applicable('no CRS', **base)
    crs = horizontal_crs(gdf.crs)
    if crs is None or not (crs.is_geographic or crs.is_projected):
        return _not_applicable('CRS is neither geographic nor projected', **base)
    aou = area_of_use_bounds(crs)
    if aou is None:
        return _not_applicable('CRS has no area of use', **base)

    positions, geoms = _usable_geometries(gdf)
    if len(positions) == 0:
        return _not_applicable('no coordinates', **base)

    to_geo = _to_geodetic(crs)
    bounds = shapely.bounds(geoms)  # (n, 4)
    finite_rows = np.isfinite(bounds).all(axis=1)

    aou_info = {'west': aou[0], 'south': aou[1], 'east': aou[2], 'north': aou[3],
                'name': _area_of_use_name(crs)}

    total = (np.nanmin(bounds[:, 0]), np.nanmin(bounds[:, 1]),
             np.nanmax(bounds[:, 2]), np.nanmax(bounds[:, 3]))

    # Corners + centre of every feature's bbox, converted to lon/lat.
    minx, miny, maxx, maxy = bounds.T
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    px = np.stack([minx, maxx, minx, maxx, cx], axis=1).ravel()
    py = np.stack([miny, miny, maxy, maxy, cy], axis=1).ravel()
    lon, lat = to_geo(px, py)
    inside = inside_area_of_use(lon, lat, aou, margin_deg).reshape(-1, 5).any(axis=1)
    outside = ~inside & finite_rows

    lon_f = lon[np.isfinite(lon) & np.isfinite(lat)]
    lat_f = lat[np.isfinite(lon) & np.isfinite(lat)]
    data_bounds_ll = ([float(lon_f.min()), float(lat_f.min()),
                       float(lon_f.max()), float(lat_f.max())] if len(lon_f) else None)

    outside_positions = positions[outside]
    count = int(outside.sum())
    result = {
        'applicable': True,
        'outside_count': count,
        'outside_fraction': round(count / len(positions), 4),
        'area_of_use': aou_info,
        'data_bounds_lonlat': data_bounds_ll,
        'margin_deg': margin_deg,
        'crs_name': crs.name,
        'sample_indices': [int(p) for p in outside_positions[:_MAX_SAMPLE]],
        'suggested_crs': [],
    }
    if count:
        try:
            current = crs.to_epsg()
            result['suggested_crs'] = [
                s for s in _suggest_crs(total) if s.get('epsg') != current
            ][:5]
        except Exception:
            result['suggested_crs'] = []
    return result


# ---------------------------------------------------------------------------
# Group runner (hooked into run_checks)
# ---------------------------------------------------------------------------

def run_crs_checks(gdf: gpd.GeoDataFrame, *, thresholds: Optional[Dict] = None,
                   safe=None) -> Dict:
    """
    Run the CRS diagnostics and return the ``checks['crs']`` group.

    Args:
        gdf: GeoDataFrame to check.
        thresholds: Optional mapping with any of the keys in
            ``CRS_THRESHOLD_DEFAULTS`` (typically ``config.thresholds``).
        safe: Wrapper ``safe(func, *args, **kwargs)`` that turns exceptions
            into ``{'error': str}``; defaults to a local equivalent.
    """
    thresholds = thresholds or {}

    def _t(name):
        return float(thresholds.get(name, CRS_THRESHOLD_DEFAULTS[name]))

    if safe is None:
        def safe(func, *args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                return {'error': str(e)}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        axis = safe(check_axis_order_swapped, gdf,
                    min_confidence=_t('axis_swap_min_confidence'))
        unit = safe(check_crs_unit_mismatch, gdf,
                    min_confidence=_t('crs_unit_min_confidence'),
                    margin_deg=_t('crs_extent_margin_deg'))
        extent = safe(check_crs_extent_mismatch, gdf,
                      margin_deg=_t('crs_extent_margin_deg'))

    # Tie the symptoms to a root cause so the findings explain themselves.
    if isinstance(extent, dict) and extent.get('outside_count'):
        if isinstance(axis, dict) and axis.get('swapped'):
            extent['likely_cause'] = 'axis_order_swapped'
        elif isinstance(unit, dict) and unit.get('mismatch'):
            extent['likely_cause'] = 'crs_unit_mismatch'

    return {
        'axis_order_swapped': axis,
        'crs_unit_mismatch': unit,
        'crs_extent_mismatch': extent,
    }


# ---------------------------------------------------------------------------
# Repair: swap axes
# ---------------------------------------------------------------------------

def swap_axes(gdf: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, Dict]:
    """
    Swap x and y of every geometry, preserving Z values.

    Null and empty geometries are left untouched. The CRS is kept as is.

    Returns:
        Tuple of (new GeoDataFrame, report dict with ``swapped_features``).
    """
    out = gdf.copy()
    geoms = np.asarray(out.geometry.array, dtype=object)
    if len(geoms) == 0:
        return out, {'operation': 'swap_axes', 'swapped_features': 0}
    ok = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))

    def _swap(coords):
        swapped = coords.copy()
        swapped[:, 0] = coords[:, 1]
        swapped[:, 1] = coords[:, 0]
        return swapped

    new = geoms.copy()
    if ok.any():
        new[ok] = shapely.transform(geoms[ok], _swap, include_z=None)
    out[out.geometry.name] = gpd.GeoSeries(new, index=out.index, crs=out.crs)
    return out, {'operation': 'swap_axes', 'swapped_features': int(ok.sum())}


# ---------------------------------------------------------------------------
# Datum transformations
# ---------------------------------------------------------------------------

def _is_ballpark(transformer_or_op) -> bool:
    ops = None
    try:
        ops = transformer_or_op.operations
    except Exception:
        ops = None
    if ops:
        if any(getattr(op, 'has_ballpark_transformation', False) for op in ops):
            return True
    if getattr(transformer_or_op, 'has_ballpark_transformation', False):
        return True
    desc = (getattr(transformer_or_op, 'description', None)
            or getattr(transformer_or_op, 'name', None) or '')
    return 'ballpark' in desc.lower()


def _is_conversion_only(transformer) -> bool:
    try:
        ops = transformer.operations
    except Exception:
        return False
    if not ops:
        return False
    return all(getattr(op, 'type_name', '') == 'Conversion' for op in ops)


def _accuracy(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v >= 0 else None


def _grids(op) -> List[Dict]:
    out = []
    for g in (getattr(op, 'grids', None) or []):
        out.append({'name': g.short_name, 'available': bool(g.available),
                    'url': g.url or None})
    return out


def _transformer_grids(transformer) -> List[Dict]:
    grids = []
    try:
        for op in (transformer.operations or []):
            grids.extend(_grids(op))
    except Exception:
        pass
    return grids


def describe_transformer(transformer) -> Dict:
    """Summarise a pyproj Transformer as a JSON-friendly dict."""
    ballpark = _is_ballpark(transformer)
    conversion = (not ballpark) and _is_conversion_only(transformer)
    accuracy = 0.0 if conversion else _accuracy(transformer.accuracy)
    area = None
    try:
        if transformer.area_of_use is not None:
            a = transformer.area_of_use
            area = {'name': a.name, 'bounds': [a.west, a.south, a.east, a.north]}
    except Exception:
        area = None
    grids = _transformer_grids(transformer)
    return {
        'name': transformer.name,
        'description': transformer.description,
        'definition': transformer.definition,
        'accuracy_m': accuracy,
        'kind': 'ballpark' if ballpark else ('conversion' if conversion else 'transformation'),
        'is_ballpark': ballpark,
        'grids': grids,
        'grids_available': all(g['available'] for g in grids),
        'area_of_use': area,
    }


def _area_of_interest(gdf: Optional[gpd.GeoDataFrame]) -> Optional[AreaOfInterest]:
    """Data extent in lon/lat as a PROJ AreaOfInterest (None if unknown)."""
    if gdf is None or gdf.empty or gdf.crs is None:
        return None
    try:
        crs = horizontal_crs(gdf.crs)
        positions, geoms = _usable_geometries(gdf)
        if len(positions) == 0:
            return None
        b = shapely.total_bounds(geoms)
        to_geo = _to_geodetic(crs)
        px = np.array([b[0], b[2], b[0], b[2], (b[0] + b[2]) / 2])
        py = np.array([b[1], b[1], b[3], b[3], (b[1] + b[3]) / 2])
        lon, lat = to_geo(px, py)
        if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
            return None
        w, e = float(lon.min()), float(lon.max())
        s, n = float(lat.min()), float(lat.max())
        if not (-180 <= w <= 180 and -180 <= e <= 180 and -90 <= s <= 90 and -90 <= n <= 90):
            return None
        return AreaOfInterest(w, s, e, n)
    except Exception:
        return None


def list_transformations(source_crs, target_crs, *,
                         gdf: Optional[gpd.GeoDataFrame] = None) -> Dict:
    """
    List candidate coordinate operations from ``source_crs`` to ``target_crs``.

    Uses ``pyproj.transformer.TransformerGroup`` with ``always_xy=True`` so
    every listed pipeline works in x/y (lon/lat, easting/northing) order. When
    ``gdf`` is given, its lon/lat extent is passed as the area of interest so
    PROJ ranks (and filters) operations for that area.

    Entries are indexed from 0. Operations whose grids are not installed are
    listed after the usable ones with ``selectable: False``.
    """
    src = CRS.from_user_input(source_crs)
    tgt = CRS.from_user_input(target_crs)
    aoi = _area_of_interest(gdf)
    notes: List[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        group = TransformerGroup(src, tgt, always_xy=True, area_of_interest=aoi)
    for w in caught:
        notes.append(str(w.message))

    entries = []
    for transformer in group.transformers:
        entry = describe_transformer(transformer)
        entry.update({'index': len(entries), 'selectable': True})
        entries.append(entry)
    for op in group.unavailable_operations:
        grids = _grids(op)
        entries.append({
            'index': len(entries),
            'name': op.name,
            'description': op.name,
            'definition': None,
            'accuracy_m': _accuracy(op.accuracy),
            'kind': 'ballpark' if _is_ballpark(op) else 'transformation',
            'is_ballpark': _is_ballpark(op),
            'grids': grids,
            'grids_available': False,
            'missing_grids': [g['name'] for g in grids if not g['available']],
            'area_of_use': ({'name': op.area_of_use.name,
                             'bounds': [op.area_of_use.west, op.area_of_use.south,
                                        op.area_of_use.east, op.area_of_use.north]}
                            if op.area_of_use is not None else None),
            'selectable': False,
        })
    return {
        'source_crs': src.to_string(),
        'target_crs': tgt.to_string(),
        'area_of_interest': ([aoi.west_lon_degree, aoi.south_lat_degree,
                              aoi.east_lon_degree, aoi.north_lat_degree] if aoi else None),
        'best_available': bool(group.best_available),
        'transformations': entries,
        'notes': notes,
    }


def resolve_transformation(source_crs, target_crs, *,
                           transformation: Union[int, str, None] = None,
                           allow_ballpark: bool = True,
                           gdf: Optional[gpd.GeoDataFrame] = None) -> Tuple[Transformer, Dict]:
    """
    Pick the Transformer to use for a reprojection.

    Args:
        source_crs, target_crs: CRS inputs.
        transformation: None for PROJ's best available operation, an int (or
            digit string) indexing :func:`list_transformations`, or a PROJ
            pipeline string (``+proj=pipeline ...``) in x/y axis order.
        allow_ballpark: When False, refuse ballpark-only operations.
        gdf: Optional data used as the area of interest (must match what was
            passed to ``list_transformations`` for indices to line up).

    Returns:
        (transformer, info dict from :func:`describe_transformer` plus
        ``selection``).

    Raises:
        ValueError: with a user-facing message when no acceptable operation
            exists or the selection is invalid.
    """
    src = CRS.from_user_input(source_crs)
    tgt = CRS.from_user_input(target_crs)

    if isinstance(transformation, str) and transformation.strip().lstrip('-').isdigit():
        transformation = int(transformation.strip())

    if transformation is None:
        aoi = _area_of_interest(gdf)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            group = TransformerGroup(src, tgt, always_xy=True, area_of_interest=aoi,
                                     allow_ballpark=allow_ballpark)
        candidates = [t for t in group.transformers
                      if allow_ballpark or not _is_ballpark(t)]
        if not candidates:
            missing = sorted({g.short_name for op in group.unavailable_operations
                              for g in op.grids if not g.available})
            msg = (f"no {'non-ballpark ' if not allow_ballpark else ''}transformation "
                   f"available from {src.name} to {tgt.name}")
            if missing:
                msg += ("; install the missing PROJ grids (e.g. projsync --file NAME) or "
                        f"enable PROJ_NETWORK=ON: {', '.join(missing)}")
            raise ValueError(msg)
        transformer = candidates[0]
        info = describe_transformer(transformer)
        info['selection'] = 'best available' + (' (ballpark excluded)' if not allow_ballpark else '')
        return transformer, info

    if isinstance(transformation, int):
        listing = list_transformations(src, tgt, gdf=gdf)
        entries = listing['transformations']
        if transformation < 0 or transformation >= len(entries):
            raise ValueError(
                f"transformation index {transformation} out of range (0-{len(entries) - 1}); "
                "see 'geolint info INPUT --transformations TARGET_CRS'"
            )
        entry = entries[transformation]
        if not entry['selectable']:
            raise ValueError(
                f"transformation {transformation} ({entry['name']}) needs PROJ grids that "
                f"are not installed: {', '.join(entry.get('missing_grids') or [])}. "
                "Install them (e.g. projsync --file NAME) or set PROJ_NETWORK=ON"
            )
        if entry['is_ballpark'] and not allow_ballpark:
            raise ValueError(
                f"transformation {transformation} ({entry['description']}) is a ballpark "
                "transformation and --no-ballpark was given"
            )
        aoi = _area_of_interest(gdf)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            group = TransformerGroup(src, tgt, always_xy=True, area_of_interest=aoi)
        transformer = group.transformers[transformation]
        info = describe_transformer(transformer)
        info['selection'] = f'index {transformation}'
        return transformer, info

    # PROJ pipeline / operation string.
    text = str(transformation).strip()
    try:
        transformer = Transformer.from_pipeline(text)
    except Exception as e:
        raise ValueError(f"invalid PROJ pipeline: {e}") from e
    if not allow_ballpark and _is_ballpark(transformer):
        raise ValueError("the given pipeline is a ballpark transformation and "
                         "--no-ballpark was given")
    info = describe_transformer(transformer)
    info['selection'] = 'pipeline'
    # A pipeline copied from the listing keeps its name and accuracy.
    try:
        norm = ' '.join(transformer.definition.replace('+', '').split())
        listing = list_transformations(src, tgt, gdf=gdf)
        for entry in listing['transformations']:
            if entry.get('definition') and ' '.join(entry['definition'].split()) == norm:
                if not allow_ballpark and entry['is_ballpark']:
                    raise ValueError("the given pipeline is a ballpark transformation and "
                                     "--no-ballpark was given")
                info.update({k: entry[k] for k in ('name', 'description', 'accuracy_m',
                                                   'kind', 'is_ballpark', 'area_of_use')})
                info['matched_index'] = entry['index']
                break
    except ValueError:
        raise
    except Exception:
        pass
    return transformer, info


def apply_transformer(gdf: gpd.GeoDataFrame, transformer: Transformer,
                      target_crs) -> gpd.GeoDataFrame:
    """
    Transform every geometry with ``transformer`` and tag the result with
    ``target_crs``. Z values are transformed when present.

    Raises:
        ValueError: when the operation yields non-finite coordinates.
    """
    out = gdf.copy()
    geoms = np.asarray(out.geometry.array, dtype=object)
    ok = (~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
          if len(geoms) else np.array([], dtype=bool))

    def _fn(coords):
        if coords.shape[1] == 3:
            xx, yy, zz = transformer.transform(coords[:, 0], coords[:, 1], coords[:, 2],
                                               errcheck=False)
            return np.column_stack([xx, yy, zz])
        xx, yy = transformer.transform(coords[:, 0], coords[:, 1], errcheck=False)
        return np.column_stack([xx, yy])

    new = geoms.copy()
    if ok.any():
        new[ok] = shapely.transform(geoms[ok], _fn, include_z=None)
        xy = shapely.get_coordinates(new[ok])
        bad = ~np.isfinite(xy).all(axis=1)
        if bad.any():
            raise ValueError(
                f"transformation produced {int(bad.sum())} non-finite coordinates "
                "(points outside the operation's domain or missing grids)"
            )
    target = CRS.from_user_input(target_crs)
    out[out.geometry.name] = gpd.GeoSeries(new, index=out.index, crs=target)
    return out.set_crs(target, allow_override=True)


def describe_default_transformation(gdf: gpd.GeoDataFrame, target_crs) -> Optional[Dict]:
    """
    Describe the operation PROJ picks by default (as used by ``GeoDataFrame.to_crs``).

    PROJ may choose a different operation per point when several apply; the
    one reported is the one used for the centre of the data.
    """
    if gdf.crs is None:
        return None
    try:
        transformer = Transformer.from_crs(gdf.crs, CRS.from_user_input(target_crs),
                                           always_xy=True)
        chosen = transformer
        positions, geoms = _usable_geometries(gdf)
        if len(positions):
            b = shapely.total_bounds(geoms)
            transformer.transform((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, errcheck=False)
            try:
                chosen = transformer.get_last_used_operation()
            except Exception:
                chosen = transformer
        info = describe_transformer(chosen)
        info['selection'] = 'PROJ default'
        return info
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CRS details: compound / vertical / dynamic / epoch
# ---------------------------------------------------------------------------

def _crs_ref(crs: Optional[CRS]) -> Optional[Dict]:
    if crs is None:
        return None
    try:
        epsg = crs.to_epsg()
    except Exception:
        epsg = None
    return {'name': crs.name, 'epsg': epsg, 'unit': _unit_name(crs)}


def _datum_json(crs: Optional[CRS]) -> Dict:
    if crs is None:
        return {}
    try:
        data = crs.to_json_dict()
    except Exception:
        return {}
    # Walk into compound / bound wrappers to the horizontal component.
    if data.get('type') == 'BoundCRS':
        data = data.get('source_crs', {})
    if data.get('type') == 'CompoundCRS':
        comps = data.get('components') or []
        data = comps[0] if comps else {}
        if data.get('type') == 'BoundCRS':
            data = data.get('source_crs', {})
    if data.get('type') == 'ProjectedCRS':
        data = data.get('base_crs', {})
    return data


def crs_details(crs, *, coordinate_epoch: Optional[float] = None) -> Dict:
    """
    Extra CRS facts merged into ``get_crs_info`` output.

    Keys: ``is_compound``, ``horizontal_crs``, ``vertical_crs`` (name/epsg/unit
    or None), ``datum``, ``datum_ensemble``, ``datum_ensemble_accuracy_m``,
    ``is_dynamic``, ``frame_reference_epoch``, ``coordinate_epoch`` and
    ``crs_warnings`` (list of strings).
    """
    empty = {
        'is_compound': None, 'horizontal_crs': None, 'vertical_crs': None,
        'datum': None, 'datum_ensemble': None, 'datum_ensemble_accuracy_m': None,
        'is_dynamic': None, 'frame_reference_epoch': None,
        'coordinate_epoch': coordinate_epoch, 'crs_warnings': [],
    }
    if crs is None:
        return empty
    crs = CRS.from_user_input(crs)
    horiz = horizontal_crs(crs)
    vert = _vertical_crs(crs)
    data = _datum_json(crs)
    datum = data.get('datum') or {}
    ensemble = data.get('datum_ensemble') or {}
    is_dynamic = str(datum.get('type', '')).startswith('Dynamic')
    frame_epoch = datum.get('frame_reference_epoch')

    vdatum = {}
    if vert is not None:
        try:
            vdatum = (vert.to_json_dict().get('datum') or {})
        except Exception:
            vdatum = {}
        if str(vdatum.get('type', '')).startswith('Dynamic'):
            is_dynamic = True
            if frame_epoch is None:
                frame_epoch = vdatum.get('frame_reference_epoch')

    if coordinate_epoch is None:
        try:
            raw = crs.to_json_dict()
            coordinate_epoch = raw.get('coordinate_epoch') or raw.get('coordinateEpoch')
        except Exception:
            coordinate_epoch = None

    crs_warnings = []
    if is_dynamic and coordinate_epoch is None:
        crs_warnings.append(
            f"{crs.name} uses a dynamic reference frame but no coordinate epoch is "
            "recorded; positions can drift by centimetres per year, so record the "
            "observation epoch"
        )

    ref_h = _crs_ref(horiz)
    ref_v = _crs_ref(vert)
    if ref_v is not None:
        ref_v['datum'] = vdatum.get('name')
    return {
        'is_compound': bool(crs.is_compound),
        'horizontal_crs': ref_h,
        'vertical_crs': ref_v,
        'datum': datum.get('name') or None,
        'datum_ensemble': ensemble.get('name') or None,
        'datum_ensemble_accuracy_m': _accuracy(ensemble.get('accuracy')) if ensemble else None,
        'is_dynamic': bool(is_dynamic),
        'frame_reference_epoch': frame_epoch,
        'coordinate_epoch': coordinate_epoch,
        'crs_warnings': crs_warnings,
    }


def read_coordinate_epoch(path) -> Optional[float]:
    """
    Read a coordinate epoch from file metadata, when the format stores one.

    Currently supports GeoParquet (``epoch`` in the ``geo`` metadata of the
    primary geometry column). Returns None otherwise or on any error.
    """
    try:
        from pathlib import Path

        p = Path(str(path))
        if p.suffix.lower() not in ('.parquet', '.geoparquet'):
            return None
        import pyarrow.parquet as pq

        meta = pq.read_schema(p).metadata or {}
        geo = meta.get(b'geo')
        if not geo:
            return None
        geo = json.loads(geo)
        primary = geo.get('primary_column')
        col = (geo.get('columns') or {}).get(primary) or {}
        epoch = col.get('epoch')
        return float(epoch) if epoch is not None else None
    except Exception:
        return None

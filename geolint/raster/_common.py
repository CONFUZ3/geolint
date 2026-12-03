"""Shared helpers for the raster package (rasterio is imported lazily)."""

import math
import re
import warnings
from contextlib import contextmanager
from typing import List, Optional

import numpy as np

from geolint.raster import require_rasterio

_NODATA_RE = re.compile(r"<NoDataValue>(.*?)</NoDataValue>")


@contextmanager
def open_raster(path, **kwargs):
    """Open a raster read-only, silencing rasterio's georeferencing warnings."""
    rasterio = require_rasterio()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(str(path), **kwargs) as src:
            yield src


def quiet(func, *args, **kwargs):
    """Call ``func`` with rasterio warnings suppressed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def raw_nodata(path, count: int) -> List[Optional[str]]:
    """
    Return the nodata value GDAL stores for each band, as text.

    rasterio hides nodata values that the band's data type cannot represent
    (for example 300 or -9999 on a uint8 band) by reporting ``None``. To detect
    those, the dataset is described as a VRT in memory (no pixels are copied)
    and the ``<NoDataValue>`` elements are read back verbatim.
    """
    require_rasterio()
    from rasterio.io import MemoryFile
    from rasterio.shutil import copy as rio_copy

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with MemoryFile(ext=".vrt") as mf:
                rio_copy(str(path), mf.name, driver="VRT")
                xml = mf.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - best effort only
        return [None] * count
    # One <VRTRasterBand> per band, each with at most one <NoDataValue>.
    bands = xml.split("<VRTRasterBand")[1:]
    values: List[Optional[str]] = []
    for chunk in bands[:count]:
        m = _NODATA_RE.search(chunk)
        values.append(m.group(1).strip() if m else None)
    values += [None] * (count - len(values))
    return values


def parse_nodata(text) -> Optional[float]:
    """Parse a nodata string ('nan', '-9999', '1e+20') to float, or None."""
    if text is None:
        return None
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def nodata_representable(value: float, dtype: str) -> bool:
    """True when ``value`` can be stored exactly in ``dtype``."""
    dt = np.dtype(dtype)
    if dt.kind == "f":
        if math.isnan(value) or math.isinf(value):
            return True
        return abs(value) <= float(np.finfo(dt).max)
    if dt.kind in ("i", "u"):
        if not math.isfinite(value) or value != int(value):
            return False
        info = np.iinfo(dt)
        return info.min <= int(value) <= info.max
    if dt.kind == "c":
        return True
    if dt.kind == "b":
        return value in (0, 1)
    return True


def same_nodata(a, b) -> bool:
    """NaN-aware nodata equality (None only equals None)."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return float(a) == float(b)


def crs_label(crs) -> Optional[str]:
    """Short human label for a rasterio CRS ('EPSG:4326' or its name)."""
    if crs is None:
        return None
    try:
        epsg = crs.to_epsg()
    except Exception:  # noqa: BLE001
        epsg = None
    if epsg:
        return f"EPSG:{epsg}"
    try:
        from pyproj import CRS as PyCRS

        return PyCRS.from_wkt(crs.to_wkt()).name
    except Exception:  # noqa: BLE001
        return crs.to_string()[:80]


def pyproj_crs(crs):
    """Convert a rasterio CRS to pyproj (preferring the EPSG definition)."""
    from pyproj import CRS as PyCRS

    try:
        epsg = crs.to_epsg()
    except Exception:  # noqa: BLE001
        epsg = None
    if epsg:
        return PyCRS.from_epsg(epsg)
    return PyCRS.from_wkt(crs.to_wkt())


def corner_bounds(transform, width: int, height: int):
    """(minx, miny, maxx, maxy) from the four pixel-grid corners (rotation safe)."""
    xs, ys = [], []
    for col, row in ((0, 0), (width, 0), (0, height), (width, height)):
        x, y = transform * (col, row)
        xs.append(x)
        ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys))


def georeferenced(src) -> bool:
    """True when the dataset has a geotransform, GCPs or RPCs."""
    if not src.transform.is_identity:
        return True
    try:
        if src.gcps[0]:
            return True
    except Exception:  # noqa: BLE001
        pass
    return getattr(src, "rpcs", None) is not None


def effective_crs(src):
    """The dataset CRS, falling back to the GCP CRS."""
    if src.crs is not None:
        return src.crs
    try:
        gcps, gcp_crs = src.gcps
        if gcps and gcp_crs is not None:
            return gcp_crs
    except Exception:  # noqa: BLE001
        pass
    return None


def wgs84_bounds(crs, bounds):
    """Transform native bounds to EPSG:4326, or None when that fails."""
    if crs is None:
        return None
    from rasterio.warp import transform_bounds

    try:
        out = quiet(transform_bounds, crs, "EPSG:4326", *bounds, densify_pts=21)
    except Exception:  # noqa: BLE001
        return None
    if not all(math.isfinite(v) for v in out):
        return None
    return [float(v) for v in out]


def is_local(path) -> bool:
    s = str(path)
    return not (s.startswith("/vsi") or "://" in s)

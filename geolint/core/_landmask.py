"""
Coarse 1-degree global land mask used by the CRS heuristics.

The mask is a 180 x 360 grid (rows from latitude -90 northwards, columns from
longitude -180 eastwards). A cell is ``True`` when any land touches it. It was
rasterised from Natural Earth 1:110m country polygons (public domain,
naturalearthdata.com) and is stored bit-packed, zlib-compressed and base64
encoded so the core install needs no extra data files.
"""

import base64
import zlib
from functools import lru_cache

import numpy as np

_LAND_MASK_B64 = (
    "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"
    "ZE6z7qar/PmDpFQ1WktbKCVen7us1P4CdB/E/w=="
)


@lru_cache(maxsize=1)
def land_mask() -> np.ndarray:
    """Return the decoded (180, 360) boolean land mask."""
    raw = zlib.decompress(base64.b64decode(_LAND_MASK_B64))
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: 180 * 360]
    return bits.reshape(180, 360).astype(bool)


def is_land(lon, lat) -> np.ndarray:
    """
    Vectorised land lookup for lon/lat degrees.

    Non-finite inputs and latitudes outside [-90, 90] return False. Longitudes
    are wrapped into [-180, 180).
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    ok = np.isfinite(lon) & np.isfinite(lat) & (lat >= -90) & (lat <= 90)
    result = np.zeros(lon.shape, dtype=bool)
    if not ok.any():
        return result
    wrapped = ((lon[ok] + 180.0) % 360.0) - 180.0
    col = np.clip(np.floor(wrapped + 180.0).astype(int), 0, 359)
    row = np.clip(np.floor(lat[ok] + 90.0).astype(int), 0, 179)
    result[ok] = land_mask()[row, col]
    return result

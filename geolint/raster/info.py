"""Descriptive raster metadata for ``geolint raster info``."""

import os
from pathlib import Path
from typing import Dict

from geolint.raster._common import (
    corner_bounds,
    crs_label,
    effective_crs,
    georeferenced,
    open_raster,
    parse_nodata,
    raw_nodata,
    wgs84_bounds,
)


def raster_info(path) -> Dict:
    """
    Describe a raster without reading its pixels.

    Returns a JSON-serializable dict with driver, size, bands, dtypes, CRS,
    transform, resolution, bounds (native and WGS84), nodata, block size,
    overviews, compression and COG layout metadata.
    """
    with open_raster(path) as src:
        t = src.transform
        crs = effective_crs(src)
        has_transform = not t.is_identity
        bounds = corner_bounds(t, src.width, src.height) if has_transform else None
        declared = list(src.nodatavals)
        raw = raw_nodata(path, src.count) if any(v is None for v in declared) else []
        nodata = []
        for i, value in enumerate(declared):
            if value is None and raw and raw[i] is not None:
                parsed = parse_nodata(raw[i])
                nodata.append(parsed if parsed is not None else raw[i])
            else:
                nodata.append(value)
        image_structure = src.tags(ns="IMAGE_STRUCTURE") or {}
        overviews = src.overviews(1) if src.count else []
        size = None
        if os.path.isfile(str(path)):
            size = os.path.getsize(str(path))
        info = {
            "file": str(path),
            "file_name": Path(str(path)).name,
            "file_size_bytes": size,
            "driver": src.driver,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtypes": list(src.dtypes),
            "crs": crs_label(crs),
            "crs_wkt": crs.to_wkt() if crs is not None else None,
            "georeferenced": georeferenced(src),
            "transform": [t.a, t.b, t.c, t.d, t.e, t.f] if has_transform else None,
            "resolution": [abs(t.a), abs(t.e)] if has_transform else None,
            "bounds": list(bounds) if bounds else None,
            "bounds_wgs84": wgs84_bounds(crs, bounds) if (bounds and crs is not None) else None,
            "nodata": nodata,
            "block_shapes": [[bw, bh] for bh, bw in src.block_shapes],
            "tiled": bool(src.block_shapes) and src.block_shapes[0][1] != src.width,
            "overviews": list(overviews),
            "compression": src.compression.value if src.compression else None,
            "interleave": src.interleaving.value if src.interleaving else None,
            "layout": image_structure.get("LAYOUT"),
            "color_interp": [ci.name for ci in src.colorinterp],
            "mask_flags": [[f.name for f in flags] for flags in src.mask_flag_enums],
            "descriptions": list(src.descriptions),
        }
    return info


def format_info(info: Dict) -> str:
    """Human-readable multi-line rendering of :func:`raster_info`."""
    def fmt_bounds(b):
        return "(none)" if not b else ", ".join(f"{v:.6g}" for v in b)

    lines = [
        "Raster information:",
        f"  File:         {info['file_name']}",
        f"  Driver:       {info['driver']}",
        f"  Size:         {info['width']} x {info['height']} px, {info['count']} band(s)",
        f"  Data types:   {', '.join(info['dtypes'])}",
        f"  CRS:          {info['crs'] or '(none)'}",
        f"  Transform:    {info['transform'] if info['transform'] else '(none)'}",
        f"  Resolution:   {info['resolution'] if info['resolution'] else '(none)'}",
        f"  Bounds:       {fmt_bounds(info['bounds'])}",
        f"  Bounds WGS84: {fmt_bounds(info['bounds_wgs84'])}",
        f"  Nodata:       {info['nodata']}",
        f"  Block size:   {info['block_shapes'][0] if info['block_shapes'] else '(none)'}"
        f" ({'tiled' if info['tiled'] else 'striped'})",
        f"  Overviews:    {info['overviews'] or '(none)'}",
        f"  Compression:  {info['compression'] or '(none)'}",
        f"  Layout:       {info['layout'] or '(not COG)'}",
    ]
    return "\n".join(lines)

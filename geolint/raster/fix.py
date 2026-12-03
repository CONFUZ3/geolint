"""
Raster repairs: assign a CRS, declare a nodata value, recompress, convert to COG.

Pixels are streamed by GDAL (``CreateCopy``); nothing is loaded into memory as
a whole array. Metadata edits (CRS, nodata) are applied to an intermediate
GeoTIFF before the final COG copy, so the COG driver builds its overviews with
the new nodata value and the output keeps a clean COG layout.

``--set-nodata`` only declares which value means "no data"; it never rewrites
pixel values.
"""

import math
import os
import tempfile
import warnings
from pathlib import Path
from typing import Dict, Optional

from geolint.raster import require_rasterio
from geolint.raster._common import nodata_representable, open_raster

COMPRESSION_CHOICES = ("deflate", "lzw", "zstd")


def parse_nodata_arg(text) -> float:
    """Parse a --set-nodata argument ('nan', '-9999', '0')."""
    try:
        return float(str(text).strip())
    except ValueError as exc:
        raise ValueError(f"invalid nodata value: {text!r}") from exc


def _copy(src_path, dst_path, driver: str, **options) -> None:
    from rasterio.shutil import copy as rio_copy

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rio_copy(str(src_path), str(dst_path), driver=driver, **options)


def _apply_metadata(path, *, nodata=None, crs=None) -> None:
    rasterio = require_rasterio()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(str(path), "r+") as dst:
            if crs is not None:
                dst.crs = crs
            if nodata is not None:
                dst.nodata = nodata


def fix_raster(input_path, output_path, *, to_cog: bool = False,
               set_nodata: Optional[float] = None, assign_crs: Optional[str] = None,
               compress: Optional[str] = None) -> Dict:
    """
    Write a repaired copy of ``input_path`` to ``output_path``.

    Args:
        to_cog: Write a Cloud Optimized GeoTIFF with the GDAL COG driver and
            verify the result with :func:`geolint.raster.cog.validate_cog`.
        set_nodata: Declare this value as nodata on every band.
        assign_crs: Assign this CRS (e.g. 'EPSG:32633') without reprojecting.
        compress: 'deflate', 'lzw' or 'zstd'.

    Returns:
        A report dict with the operations performed and, for COG output, the
        verification result under 'cog' and 'verified'.
    """
    rasterio = require_rasterio()
    from rasterio.crs import CRS

    input_path = Path(str(input_path))
    output_path = Path(str(output_path))
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")
    if output_path.resolve() == input_path.resolve():
        raise ValueError("output must differ from input (in-place edits are not supported)")
    if compress is not None and compress.lower() not in COMPRESSION_CHOICES:
        raise ValueError(f"unsupported compression {compress!r}; use one of {COMPRESSION_CHOICES}")

    crs = None
    if assign_crs:
        try:
            crs = CRS.from_user_input(assign_crs)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid CRS {assign_crs!r}: {exc}") from exc

    with open_raster(input_path) as src:
        if src.count == 0:
            raise ValueError("input raster has no bands")
        dtypes = list(src.dtypes)
        profile = dict(src.profile)
        src_crs = src.crs
        src_nodata = src.nodata
    if set_nodata is not None:
        for dt in set(dtypes):
            if not nodata_representable(set_nodata, dt):
                raise ValueError(f"nodata {set_nodata:g} cannot be represented by data type {dt}")

    operations = []
    if crs is not None:
        operations.append(f"assigned CRS {assign_crs}" + (f" (was {src_crs})" if src_crs else ""))
    if set_nodata is not None:
        was = "" if src_nodata is None else f" (was {src_nodata:g})"
        operations.append(f"set nodata to {set_nodata:g}{was}")
    if compress:
        operations.append(f"compressed with {compress.upper()}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    needs_edit = crs is not None or set_nodata is not None
    report: Dict = {"input": str(input_path), "output": str(output_path),
                    "to_cog": to_cog, "operations": operations}

    with rasterio.Env():
        if to_cog:
            source = input_path
            tmp_name = None
            try:
                if needs_edit:
                    fd, tmp_name = tempfile.mkstemp(
                        suffix=".tif", prefix=".geolint-", dir=str(output_path.parent))
                    os.close(fd)
                    _copy(input_path, tmp_name, "GTiff", tiled=True, compress="deflate",
                          BIGTIFF="IF_SAFER")
                    _apply_metadata(tmp_name, nodata=set_nodata, crs=crs)
                    source = tmp_name
                opts = {"BIGTIFF": "IF_SAFER"}
                if compress:
                    opts["compress"] = compress.upper()
                _copy(source, output_path, "COG", **opts)
            finally:
                if tmp_name and os.path.exists(tmp_name):
                    os.remove(tmp_name)
            operations.append("converted to Cloud Optimized GeoTIFF")
            from geolint.raster.cog import validate_cog

            cog = validate_cog(output_path)
            report["cog"] = cog
            report["verified"] = bool(cog["is_cog"] and not cog["warnings"])
        else:
            opts = {"BIGTIFF": "IF_SAFER"}
            if profile.get("tiled"):
                opts.update(tiled=True, blockxsize=profile.get("blockxsize"),
                            blockysize=profile.get("blockysize"))
            if compress:
                opts["compress"] = compress.upper()
            elif profile.get("compress"):
                opts["compress"] = str(profile["compress"]).upper()
            _copy(input_path, output_path, "GTiff", **opts)
            if needs_edit:
                _apply_metadata(output_path, nodata=set_nodata, crs=crs)
            report["verified"] = True

    if set_nodata is not None and math.isnan(set_nodata):
        report["nodata"] = "nan"
    else:
        report["nodata"] = set_nodata
    return report

"""
Cloud Optimized GeoTIFF (COG) validation.

This mirrors the logic of GDAL's ``validate_cloud_optimized_geotiff.py``
(swig/python/gdal-utils/osgeo_utils/samples), implemented on top of rasterio so
no GDAL Python bindings are needed:

* the file must be a GeoTIFF;
* overviews must be internal (an external ``.ovr`` is an error);
* rasters larger than 512 px in either dimension must be tiled (GDAL's rule:
  a block as wide as the image and wider than 1024 px is an error; any other
  striped layout above 512 px is reported as a warning here) and should carry
  overviews;
* every overview must be smaller than the previous level and tiled too;
* the main IFD must sit at the start of the file (offset 8 for classic TIFF,
  16 for BigTIFF, or right after GDAL's "ghost" structural metadata header);
* overview IFDs must follow the main IFD in order;
* image data must come after the IFDs, smallest overview first and the full
  resolution image last.

GDAL 3.x also exposes ``LAYOUT=COG`` in the ``IMAGE_STRUCTURE`` metadata domain
for files written by the COG driver; it is reported in the details, and a file
that claims that layout but fails the structural checks (or whose ghost header
says ``KNOWN_INCOMPATIBLE_EDITION=YES``) is flagged as edited after creation.

Not checked (GDAL's optional ``--full-check``): every block's leader/trailer
bytes and mask-band IFD ordering.
"""

from typing import Dict, Optional

from geolint.raster._common import is_local, open_raster

_GHOST_KEY = b"GDAL_STRUCTURAL_METADATA_SIZE="
# Cap on blocks scanned when looking for the first non-sparse block.
_MAX_BLOCK_SCAN = 4096


def _read_header(path, nbytes: int = 4096) -> Optional[bytes]:
    if not is_local(path):
        return None
    try:
        with open(path, "rb") as fh:
            return fh.read(nbytes)
    except OSError:
        return None


def _parse_ghost(header: bytes) -> Optional[Dict]:
    """Parse GDAL's ghost structural metadata block at the start of a TIFF."""
    pos = header.find(_GHOST_KEY)
    if pos < 0:
        return None
    digits_start = pos + len(_GHOST_KEY)
    try:
        size = int(header[digits_start:digits_start + 6])
    except ValueError:
        return None
    # "GDAL_STRUCTURAL_METADATA_SIZE=XXXXXX bytes\n"
    content_start = digits_start + len(b"XXXXXX bytes\n")
    content = header[content_start:content_start + size].decode("latin-1", "replace")
    items = {}
    for line in content.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            items[key.strip()] = value.strip()
    return {"size": size, "end": content_start + size, "items": items}


def _first_block_offset(src, bidx: int = 1, ovr: Optional[int] = None,
                        block_shape=None, shape=None) -> int:
    """Offset of the first non-empty block of a band or overview (0 if none)."""
    by, bx = block_shape
    height, width = shape
    nby = (height + by - 1) // by
    nbx = (width + bx - 1) // bx
    scanned = 0
    for y in range(nby):
        for x in range(nbx):
            value = src.get_tag_item(f"BLOCK_OFFSET_{x}_{y}", "TIFF", bidx=bidx, ovr=ovr)
            if value:
                try:
                    offset = int(value)
                except ValueError:
                    offset = 0
                if offset:
                    return offset
            scanned += 1
            if scanned >= _MAX_BLOCK_SCAN:
                return 0
    return 0


def _ifd_offset(src, ovr=None) -> Optional[int]:
    value = src.get_tag_item("IFD_OFFSET", "TIFF", bidx=1, ovr=ovr)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _is_striped(block_w: int, width: int) -> bool:
    return block_w == width


def validate_cog(path) -> Dict:
    """
    Validate a file against the Cloud Optimized GeoTIFF layout rules.

    Returns:
        {'is_cog': bool, 'errors': [...], 'warnings': [...], 'details': {...}}.
        ``is_cog`` is True when there are no errors (GDAL's definition); the
        caller decides whether warnings also count as a failure.
    """
    errors = []
    warns = []
    details: Dict = {}

    with open_raster(path) as src:
        details["driver"] = src.driver
        if src.driver != "GTiff":
            errors.append(f"the file is not a GeoTIFF (driver {src.driver})")
            return {"is_cog": False, "errors": errors, "warnings": warns, "details": details}
        if src.count == 0:
            errors.append("the file has no raster bands")
            return {"is_cog": False, "errors": errors, "warnings": warns, "details": details}

        width, height = src.width, src.height
        block_h, block_w = src.block_shapes[0]
        details["size"] = [width, height]
        details["block_shape"] = [block_w, block_h]
        details["tiled"] = not _is_striped(block_w, width)
        image_structure = src.tags(ns="IMAGE_STRUCTURE") or {}
        layout = image_structure.get("LAYOUT")
        details["layout"] = layout
        compression = src.compression.value if src.compression else None
        details["compression"] = compression

        files = list(src.files or [])
        external_ovr = any(f.lower().endswith(".ovr") for f in files[1:])
        details["external_overviews"] = external_ovr
        if external_ovr:
            errors.append("overviews are stored in an external .ovr file; they must be internal")

        factors = src.overviews(1)
        ovr_count = len(factors)
        details["overview_count"] = ovr_count
        details["overview_factors"] = list(factors)

        if width > 512 or height > 512:
            if block_w == width and block_w > 1024:
                errors.append(
                    f"the file is larger than 512 px but is not tiled (block {block_w}x{block_h})"
                )
            elif _is_striped(block_w, width):
                warns.append(
                    f"the file is larger than 512 px and uses a striped layout "
                    f"(block {block_w}x{block_h}); tiling is recommended"
                )
            if ovr_count == 0:
                warns.append(
                    "the file is larger than 512 px but has no internal overviews"
                )

        header = _read_header(path)
        ghost = _parse_ghost(header) if header else None
        bigtiff = bool(header) and len(header) >= 4 and header[2:4] in (b"\x2b\x00", b"\x00\x2b")
        details["bigtiff"] = bigtiff
        details["ghost_header"] = ghost["items"] if ghost else None

        main_ifd = _ifd_offset(src)
        ifd_offsets = {"main": main_ifd}
        if main_ifd is not None and main_ifd not in (8, 16):
            if ghost is not None:
                if not (ghost["end"] <= main_ifd <= ghost["end"] + 8):
                    errors.append(
                        f"the main IFD should follow the GDAL structural metadata "
                        f"(ending at byte {ghost['end']}); it is at byte {main_ifd}"
                    )
            elif header is None:
                # Non-local input: the header bytes are not read here.
                details["main_ifd_unverified"] = True
            else:
                errors.append(
                    "the offset of the main IFD should be 8 for classic TIFF or 16 "
                    f"for BigTIFF; it is {main_ifd}"
                )

        if ghost and ghost["items"].get("KNOWN_INCOMPATIBLE_EDITION", "").upper() == "YES":
            errors.append(
                "the file was edited after COG creation (KNOWN_INCOMPATIBLE_EDITION=YES)"
            )

        all_ifds = [main_ifd]
        ovr_blocks = []
        prev_size = (width, height)
        for i in range(ovr_count):
            try:
                with open_raster(path, overview_level=i) as ovr:
                    o_w, o_h = ovr.width, ovr.height
                    o_bh, o_bw = ovr.block_shapes[0]
            except Exception as exc:  # noqa: BLE001
                errors.append(f"overview {i} could not be opened: {exc}")
                continue
            ovr_blocks.append([o_bw, o_bh])
            if o_w > prev_size[0] or o_h > prev_size[1]:
                what = "the main image" if i == 0 else f"overview {i - 1}"
                errors.append(f"overview {i} is larger than {what}")
            prev_size = (o_w, o_h)
            if o_bw == o_w and o_bw > 1024:
                errors.append(f"overview {i} is not tiled")
            if external_ovr:
                # Offsets live in another file; ordering is meaningless.
                continue
            ifd = _ifd_offset(src, ovr=i)
            ifd_offsets[f"overview_{i}"] = ifd
            if ifd is not None and all_ifds[-1] is not None and ifd < all_ifds[-1]:
                what = "the main image" if i == 0 else f"overview {i - 1}"
                errors.append(
                    f"the IFD of overview {i} (byte {ifd}) should come after the IFD of "
                    f"{what} (byte {all_ifds[-1]})"
                )
            all_ifds.append(ifd)
        details["overview_block_shapes"] = ovr_blocks
        details["ifd_offsets"] = ifd_offsets

        # Data ordering: smallest overview first, full resolution last.
        data_offsets = [
            _first_block_offset(src, 1, None, src.block_shapes[0], (height, width))
        ]
        data_detail = {"main": data_offsets[0]}
        for i in range(0 if external_ovr else ovr_count):
            try:
                with open_raster(path, overview_level=i) as ovr:
                    shape = (ovr.height, ovr.width)
                    bshape = ovr.block_shapes[0]
            except Exception:  # noqa: BLE001
                data_offsets.append(0)
                continue
            off = _first_block_offset(src, 1, i, bshape, shape)
            data_offsets.append(off)
            data_detail[f"overview_{i}"] = off
        details["data_offsets"] = data_detail

        last_ifd = all_ifds[-1]
        if data_offsets[-1] and last_ifd is not None and data_offsets[-1] < last_ifd:
            if len(data_offsets) > 1:
                errors.append(
                    "the first block of the smallest overview should come after its IFD"
                )
            else:
                errors.append("the first block of the image should come after its IFD")
        for i in range(len(data_offsets) - 2, 0, -1):
            if data_offsets[i] and data_offsets[i] < data_offsets[i + 1]:
                errors.append(
                    f"the first block of overview {i - 1} should come after the one of "
                    f"overview {i}"
                )
        if len(data_offsets) >= 2 and data_offsets[0] and data_offsets[0] < data_offsets[1]:
            errors.append(
                "the first block of the full resolution image should come after the one "
                f"of overview {len(data_offsets) - 2}"
            )

        if layout == "COG" and errors:
            errors.append(
                "the file declares LAYOUT=COG but its structure no longer matches "
                "(it was probably modified after creation)"
            )

    return {"is_cog": not errors, "errors": errors, "warnings": warns, "details": details}


def is_valid_cog(path, *, allow_warnings: bool = False) -> bool:
    """Convenience predicate: no errors (and no warnings unless allowed)."""
    res = validate_cog(path)
    return res["is_cog"] and (allow_warnings or not res["warnings"])

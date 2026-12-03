"""
Fixtures for the raster test package.

Every raster is generated with rasterio into ``tmp_path``. The whole package is
skipped when rasterio (the optional ``raster`` extra) is not installed.
"""

import importlib.util
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

if importlib.util.find_spec("rasterio") is None:  # pragma: no cover
    collect_ignore_glob = ["test_*.py"]

REPO_ROOT = Path(__file__).resolve().parents[2]

UTM_ORIGIN = (500000.0, 4000000.0)  # inside UTM zone 33N


def write_tif(path, data, *, crs="EPSG:32633", transform=None, nodata=None,
              driver="GTiff", **profile):
    """Write ``data`` (2D or 3D array) to ``path`` and return the path."""
    import rasterio
    from rasterio.transform import from_origin

    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    count, height, width = arr.shape
    if transform is None and crs is not None:
        transform = from_origin(UTM_ORIGIN[0], UTM_ORIGIN[1], 10, 10)
    kwargs = dict(driver=driver, width=width, height=height, count=count,
                  dtype=arr.dtype.name)
    if crs is not None:
        kwargs["crs"] = crs
    if transform is not None:
        kwargs["transform"] = transform
    if nodata is not None:
        kwargs["nodata"] = nodata
    kwargs.update(profile)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(str(path), "w", **kwargs) as dst:
            dst.write(arr)
    return Path(path)


def gradient(height=64, width=64, dtype="float32"):
    y, x = np.mgrid[0:height, 0:width]
    return (x + y * 2).astype(dtype)


@pytest.fixture
def good_tif(tmp_path):
    """Small, compressed, georeferenced float raster with nodata: passes everything."""
    data = gradient()
    data[0, 0] = -9999
    return write_tif(tmp_path / "good.tif", data, nodata=-9999, compress="deflate")


@pytest.fixture
def no_crs_tif(tmp_path):
    from rasterio.transform import from_origin

    return write_tif(tmp_path / "nocrs.tif", gradient(), crs=None,
                     transform=from_origin(0, 64, 1, 1), nodata=-9999, compress="deflate")


@pytest.fixture
def no_georef_tif(tmp_path):
    return write_tif(tmp_path / "nogeoref.tif", gradient(), crs=None, transform=None,
                     nodata=-9999, compress="deflate")


@pytest.fixture
def no_nodata_tif(tmp_path):
    return write_tif(tmp_path / "nonodata.tif", gradient(dtype="uint16"), compress="deflate")


@pytest.fixture
def striped_tif(tmp_path):
    """1024 x 1024 striped GeoTIFF without overviews (not a COG)."""
    return write_tif(tmp_path / "striped.tif", gradient(1024, 1024, "uint16") + 1, nodata=0)


@pytest.fixture
def cog_tif(tmp_path):
    """A real COG written by the GDAL COG driver."""
    return write_tif(tmp_path / "cog.tif", gradient(1024, 1024, "uint16") + 1, nodata=0,
                     driver="COG", compress="deflate")


@pytest.fixture
def late_overviews_tif(tmp_path):
    """Tiled GeoTIFF whose overviews were appended after the main image data."""
    import rasterio
    from rasterio.enums import Resampling

    path = write_tif(tmp_path / "late.tif", gradient(1024, 1024, "uint16") + 1, nodata=0,
                     tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    with rasterio.open(str(path), "r+") as dst:
        dst.build_overviews([2, 4], Resampling.average)
    return path


@pytest.fixture
def external_ovr_tif(tmp_path):
    import rasterio
    from rasterio.enums import Resampling

    path = write_tif(tmp_path / "ext.tif", gradient(1024, 1024, "uint16") + 1, nodata=0,
                     tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    with rasterio.Env(TIFF_USE_OVR=True):
        with rasterio.open(str(path), "r+") as dst:
            dst.build_overviews([2, 4], Resampling.average)
    assert (tmp_path / "ext.tif.ovr").exists()
    return path


@pytest.fixture
def misaligned_pair(tmp_path):
    """Two rasters on the same CRS/resolution whose grids are offset by 3.5 m."""
    from rasterio.transform import from_origin

    a = write_tif(tmp_path / "a.tif", gradient(), nodata=-9999, compress="deflate")
    b = write_tif(tmp_path / "b.tif", gradient(),
                  transform=from_origin(UTM_ORIGIN[0] + 643.5, UTM_ORIGIN[1], 10, 10),
                  nodata=-9999, compress="deflate")
    return a, b


@pytest.fixture
def aligned_pair(tmp_path):
    from rasterio.transform import from_origin

    a = write_tif(tmp_path / "a.tif", gradient(), nodata=-9999, compress="deflate")
    b = write_tif(tmp_path / "b.tif", gradient(),
                  transform=from_origin(UTM_ORIGIN[0] + 640, UTM_ORIGIN[1] - 320, 10, 10),
                  nodata=-9999, compress="deflate")
    return a, b


def patch_nodata(path, old: bytes, new: bytes):
    """Rewrite the GDAL_NODATA TIFF tag text in place (same length only)."""
    assert len(old) == len(new)
    raw = Path(path).read_bytes()
    assert raw.count(old + b"\x00") == 1
    Path(path).write_bytes(raw.replace(old + b"\x00", new + b"\x00"))
    return path


def run_cli(*args, cwd=None):
    """Run ``python -m geolint.cli.main`` importing this worktree's package."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "geolint.cli.main", *map(str, args)],
        capture_output=True, text=True, cwd=str(cwd) if cwd else None, env=env,
    )

"""
Raster support for GeoLint (GeoTIFF, Cloud Optimized GeoTIFF and other GDAL rasters).

Everything in this package depends on ``rasterio``, which ships in the optional
``raster`` extra (``pip install "geolint[raster]"``). The modules here import
rasterio lazily, so importing ``geolint.raster`` (for example to register the
CLI subcommand) never fails on a core install. Commands that need rasterio call
:func:`require_rasterio` and report a clear install hint when it is missing.

Modules:
    checks  per-file raster checks, statistics and multi-file consistency
    cog     Cloud Optimized GeoTIFF structural validation
    fix     metadata repairs and COG conversion
    info    descriptive metadata (``geolint raster info``)
    cli     the ``geolint raster`` subcommand
"""

RASTER_INSTALL_HINT = (
    "Raster support requires rasterio, which is not installed.\n"
    'Install it with:  pip install "geolint[raster]"'
)


class RasterDependencyError(RuntimeError):
    """Raised when a raster feature is used without rasterio installed."""


def rasterio_available() -> bool:
    """True when rasterio can be imported."""
    import importlib.util

    return importlib.util.find_spec("rasterio") is not None


def require_rasterio():
    """Import and return the rasterio module, or raise RasterDependencyError."""
    try:
        import rasterio
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise RasterDependencyError(RASTER_INSTALL_HINT) from exc
    return rasterio


__all__ = [
    "RASTER_INSTALL_HINT",
    "RasterDependencyError",
    "rasterio_available",
    "require_rasterio",
]

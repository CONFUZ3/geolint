"""Cloud Optimized GeoTIFF validation and raster fixes."""

import math

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from geolint.raster.checks import validate_raster  # noqa: E402
from geolint.raster.cog import _parse_ghost, is_valid_cog, validate_cog  # noqa: E402
from geolint.raster.fix import fix_raster, parse_nodata_arg  # noqa: E402
from geolint.raster.info import raster_info  # noqa: E402
from tests.raster.conftest import gradient, write_tif  # noqa: E402


class TestValidateCog:
    def test_real_cog_is_valid(self, cog_tif):
        res = validate_cog(cog_tif)
        assert res["is_cog"] is True
        assert res["errors"] == [] and res["warnings"] == []
        d = res["details"]
        assert d["layout"] == "COG"
        assert d["tiled"] is True
        assert d["overview_count"] >= 1
        assert d["ghost_header"]["LAYOUT"] == "IFDS_BEFORE_DATA"
        # IFDs first (main, then overviews), data afterwards in reverse order.
        ifds = list(d["ifd_offsets"].values())
        assert ifds == sorted(ifds)
        assert d["data_offsets"]["main"] > d["data_offsets"]["overview_0"]
        assert is_valid_cog(cog_tif)

    def test_cog_passes_raster_cog_check(self, cog_tif):
        report = validate_raster(cog_tif, require_cog=True)
        cog = [r for r in report["checks"] if r["check_id"] == "raster_cog"][0]
        assert cog["status"] == "pass"
        assert "LAYOUT=COG" in cog["message"]
        unc = [r for r in report["checks"] if r["check_id"] == "raster_cog_uncompressed"][0]
        assert unc["status"] == "pass"

    def test_striped_without_overviews(self, striped_tif):
        res = validate_cog(striped_tif)
        # GDAL treats these as warnings (1024 px wide strips are tolerated).
        assert res["errors"] == []
        assert any("striped" in w for w in res["warnings"])
        assert any("overviews" in w for w in res["warnings"])
        assert res["details"]["tiled"] is False
        assert not is_valid_cog(striped_tif)
        assert is_valid_cog(striped_tif, allow_warnings=True)
        report = validate_raster(striped_tif)
        failed = {r["check_id"] for r in report["checks"] if r["status"] == "fail"}
        assert {"raster_cog", "raster_cog_uncompressed"} <= failed

    def test_wide_strips_are_an_error(self, tmp_path):
        p = write_tif(tmp_path / "wide.tif", np.ones((8, 2048), "uint8"), nodata=0)
        res = validate_cog(p)
        assert any("not tiled" in e for e in res["errors"])
        assert res["is_cog"] is False

    def test_overviews_after_data_break_ordering(self, late_overviews_tif):
        res = validate_cog(late_overviews_tif)
        assert res["is_cog"] is False
        assert any("full resolution image should come after" in e for e in res["errors"])

    def test_external_overviews(self, external_ovr_tif):
        res = validate_cog(external_ovr_tif)
        assert any("external .ovr" in e for e in res["errors"])
        assert res["details"]["external_overviews"] is True

    def test_small_untiled_tiff_is_acceptable(self, good_tif):
        res = validate_cog(good_tif)
        assert res["is_cog"] is True and res["warnings"] == []

    def test_non_geotiff(self, tmp_path):
        p = write_tif(tmp_path / "x.png", gradient(dtype="uint8"), driver="PNG", crs=None)
        res = validate_cog(p)
        assert res["is_cog"] is False
        assert "not a GeoTIFF" in res["errors"][0]

    def test_parse_ghost(self):
        header = (b"II*\x00\xc0\x00\x00\x00GDAL_STRUCTURAL_METADATA_SIZE=000030 bytes\n"
                  b"LAYOUT=IFDS_BEFORE_DATA\nA=B\n  ")
        ghost = _parse_ghost(header)
        assert ghost["size"] == 30
        assert ghost["items"]["LAYOUT"] == "IFDS_BEFORE_DATA"
        assert ghost["end"] == 8 + 43 + 30
        assert _parse_ghost(b"II*\x00\x08\x00\x00\x00") is None

    def test_main_ifd_offset_rule(self, tmp_path, cog_tif):
        # Corrupt the ghost header size so the main IFD no longer follows it.
        raw = bytearray(cog_tif.read_bytes())
        pos = raw.find(b"GDAL_STRUCTURAL_METADATA_SIZE=") + len("GDAL_STRUCTURAL_METADATA_SIZE=")
        raw[pos:pos + 6] = b"000010"
        bad = tmp_path / "badghost.tif"
        bad.write_bytes(bytes(raw))
        res = validate_cog(bad)
        assert any("main IFD should follow" in e for e in res["errors"])


class TestFix:
    def test_to_cog_from_striped(self, striped_tif, tmp_path):
        out = tmp_path / "out" / "cog.tif"
        report = fix_raster(striped_tif, out, to_cog=True, compress="deflate")
        assert report["verified"] is True
        assert validate_cog(out)["is_cog"]
        info = raster_info(out)
        assert info["layout"] == "COG"
        assert info["compression"] == "DEFLATE"
        with rasterio.open(striped_tif) as a, rasterio.open(out) as b:
            assert np.array_equal(a.read(1), b.read(1))
            assert a.crs == b.crs and a.transform == b.transform

    def test_to_cog_with_metadata_edits(self, no_crs_tif, tmp_path):
        out = tmp_path / "fixed.tif"
        report = fix_raster(no_crs_tif, out, to_cog=True, set_nodata=-1.0,
                            assign_crs="EPSG:3857", compress="zstd")
        assert report["verified"]
        assert any("assigned CRS" in op for op in report["operations"])
        with rasterio.open(out) as dst:
            assert dst.crs.to_epsg() == 3857
            assert dst.nodata == -1
            assert dst.compression.value == "ZSTD"
        # No temporary files left next to the output.
        assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".geolint-")) == []
        failed = {r["check_id"] for r in validate_raster(out, require_cog=True)["checks"]
                  if r["status"] == "fail"}
        assert "raster_crs_missing" not in failed and "raster_cog" not in failed

    def test_plain_gtiff_fix(self, no_nodata_tif, tmp_path):
        out = tmp_path / "nd.tif"
        report = fix_raster(no_nodata_tif, out, set_nodata=0, compress="lzw")
        assert report["to_cog"] is False
        with rasterio.open(out) as dst:
            assert dst.nodata == 0
            assert dst.compression.value == "LZW"

    def test_set_nan_nodata(self, good_tif, tmp_path):
        out = tmp_path / "nan.tif"
        fix_raster(good_tif, out, set_nodata=float("nan"))
        with rasterio.open(out) as dst:
            assert math.isnan(dst.nodata)

    def test_rejects_unrepresentable_nodata(self, no_nodata_tif, tmp_path):
        with pytest.raises(ValueError, match="cannot be represented"):
            fix_raster(no_nodata_tif, tmp_path / "x.tif", set_nodata=-5)
        assert not (tmp_path / "x.tif").exists()

    def test_rejects_bad_crs_and_in_place(self, good_tif, tmp_path):
        with pytest.raises(ValueError, match="invalid CRS"):
            fix_raster(good_tif, tmp_path / "x.tif", assign_crs="EPSG:999999999")
        with pytest.raises(ValueError, match="differ from input"):
            fix_raster(good_tif, good_tif, set_nodata=0)

    def test_parse_nodata_arg(self):
        assert parse_nodata_arg("-9999") == -9999
        assert math.isnan(parse_nodata_arg("nan"))
        with pytest.raises(ValueError):
            parse_nodata_arg("abc")

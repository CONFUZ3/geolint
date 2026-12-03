"""Per-file raster checks, statistics, findings integration and consistency."""

import math

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from rasterio.transform import Affine, from_origin  # noqa: E402

from geolint.core.config import DEFAULT_SEVERITIES, Config, default_config  # noqa: E402
from geolint.core.findings import collect_findings, exit_code  # noqa: E402
from geolint.raster import RasterDependencyError, require_rasterio  # noqa: E402
from geolint.raster._common import nodata_representable  # noqa: E402
from geolint.raster.checks import (  # noqa: E402
    RASTER_CHECK_IDS,
    check_consistency,
    validate_raster,
)
from geolint.raster.info import raster_info  # noqa: E402
from tests.raster.conftest import gradient, patch_nodata, write_tif  # noqa: E402


def results(report, check_id):
    return [r for r in report["checks"] if r["check_id"] == check_id]


def status(report, check_id):
    found = results(report, check_id)
    assert found, f"{check_id} missing from report"
    statuses = {r["status"] for r in found}
    return "fail" if "fail" in statuses else statuses.pop()


def failed_ids(report):
    return {r["check_id"] for r in report["checks"] if r["status"] == "fail"}


def config_with(severities=None, thresholds=None):
    sev = dict(DEFAULT_SEVERITIES)
    sev.update(severities or {})
    return Config(severities=sev, thresholds=dict(thresholds or {}), source="test")


class TestRegistry:
    def test_every_check_id_has_a_default_severity(self):
        for cid in RASTER_CHECK_IDS:
            assert cid in DEFAULT_SEVERITIES, cid

    def test_documented_defaults(self):
        assert DEFAULT_SEVERITIES["raster_crs_missing"] == "error"
        assert DEFAULT_SEVERITIES["raster_rotated"] == "warning"
        assert DEFAULT_SEVERITIES["raster_nodata_conflict"] == "info"
        assert DEFAULT_SEVERITIES["raster_cog"] == "warning"

    def test_require_rasterio_message(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "rasterio", None)
        with pytest.raises(RasterDependencyError, match="geolint\\[raster\\]"):
            require_rasterio()


class TestGoodRaster:
    def test_clean_raster_has_no_failures(self, good_tif):
        report = validate_raster(good_tif)
        assert report["status"] == "ok"
        assert failed_ids(report) == set()
        assert report["summary"]["fail"] == 0
        assert collect_findings({"raster": {"files": [report]}}) == []

    def test_result_shape(self, good_tif):
        report = validate_raster(good_tif)
        for r in report["checks"]:
            assert set(r) >= {"check_id", "title", "status", "severity", "message", "details"}
            assert r["status"] in {"pass", "fail", "skip", "error"}

    def test_statistics(self, good_tif):
        stats = validate_raster(good_tif)["statistics"]
        assert len(stats) == 1
        s = stats[0]
        data = gradient()[1:, :].ravel().tolist() + gradient()[0, 1:].tolist()
        assert s["valid_count"] == 64 * 64 - 1
        assert s["nodata_count"] == 1
        assert s["min"] == pytest.approx(min(data))
        assert s["max"] == pytest.approx(max(data))
        assert s["mean"] == pytest.approx(np.mean(data), rel=1e-6)
        assert s["std"] == pytest.approx(np.std(data), rel=1e-6)
        assert s["sampled"] is False

    def test_statistics_are_decimated_for_big_rasters(self, good_tif):
        cfg = config_with(thresholds={"raster_stats_max_pixels": 100})
        s = validate_raster(good_tif, cfg)["statistics"][0]
        assert s["sampled"] is True
        assert s["pixel_count"] <= 100
        assert s["read_shape"][0] < 64

    def test_unreadable_file(self, tmp_path):
        bad = tmp_path / "bad.tif"
        bad.write_bytes(b"not a tiff at all")
        report = validate_raster(bad)
        assert report["status"] == "error"
        assert failed_ids(report) == {"raster_unreadable"}
        findings = collect_findings({"raster": {"files": [report]}})
        assert findings[0]["severity"] == "error"
        assert exit_code(findings) == 1


class TestGeoref:
    def test_crs_missing(self, no_crs_tif):
        report = validate_raster(no_crs_tif)
        assert status(report, "raster_crs_missing") == "fail"
        assert status(report, "raster_georef_missing") == "pass"
        assert status(report, "raster_extent_outside_crs") == "skip"

    def test_georef_missing(self, no_georef_tif):
        report = validate_raster(no_georef_tif)
        assert status(report, "raster_georef_missing") == "fail"
        assert status(report, "raster_crs_missing") == "fail"
        assert status(report, "raster_rotated") == "skip"
        assert status(report, "raster_pixel_not_square") == "skip"

    def test_rotated(self, tmp_path):
        t = Affine(10, 2, 500000, 2, -10, 4000000)
        p = write_tif(tmp_path / "rot.tif", gradient(), transform=t, nodata=-9999,
                      compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_rotated") == "fail"
        assert "rotated" in results(report, "raster_rotated")[0]["message"]

    def test_south_up(self, tmp_path):
        t = Affine(10, 0, 500000, 0, 10, 4000000)
        p = write_tif(tmp_path / "south.tif", gradient(), transform=t, nodata=-9999,
                      compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_rotated") == "fail"
        assert "south-up" in results(report, "raster_rotated")[0]["message"]

    def test_pixel_not_square(self, tmp_path):
        t = Affine(10, 0, 500000, 0, -20, 4000000)
        p = write_tif(tmp_path / "rect.tif", gradient(), transform=t, nodata=-9999,
                      compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_pixel_not_square") == "fail"
        findings = collect_findings({"raster": {"files": [report]}})
        assert [f["severity"] for f in findings if f["check_id"] == "raster_pixel_not_square"] \
            == ["info"]

    def test_extent_outside_crs(self, tmp_path):
        p = write_tif(tmp_path / "lon360.tif", gradient(), crs="EPSG:4326",
                      transform=from_origin(200, 10, 0.1, 0.1), nodata=-9999,
                      compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_extent_outside_crs") == "fail"
        assert "longitude" in results(report, "raster_extent_outside_crs")[0]["message"]

    def test_extent_inside_crs(self, good_tif):
        report = validate_raster(good_tif)
        assert status(report, "raster_extent_outside_crs") == "pass"

    def test_extent_far_outside_utm_zone(self, tmp_path):
        # UTM 33N origin 3,000 km east of the false easting: far outside 12E..18E.
        p = write_tif(tmp_path / "far.tif", gradient(), nodata=-9999, compress="deflate",
                      transform=from_origin(3_500_000, 4_000_000, 10, 10))
        assert status(validate_raster(p), "raster_extent_outside_crs") == "fail"


class TestNodata:
    def test_nodata_missing(self, no_nodata_tif):
        report = validate_raster(no_nodata_tif)
        assert status(report, "raster_nodata_missing") == "fail"
        assert results(report, "raster_nodata_missing")[0]["severity"] == "warning"

    def test_nodata_missing_suggests_edge_fill(self, tmp_path):
        data = gradient(dtype="int16") + 1
        data[:4, :] = 0
        data[-4:, :] = 0
        data[:, :4] = 0
        data[:, -4:] = 0
        p = write_tif(tmp_path / "fill.tif", data, compress="deflate")
        res = results(validate_raster(p), "raster_nodata_missing")[0]
        assert res["status"] == "fail"
        assert "--set-nodata 0" in res["message"]

    def test_alpha_band_counts_as_nodata(self, tmp_path):
        rgb = np.stack([gradient(dtype="uint8")] * 3 + [np.full((64, 64), 255, "uint8")])
        p = write_tif(tmp_path / "rgba.tif", rgb, photometric="RGB", alpha="YES",
                      compress="deflate")
        with rasterio.open(p) as src:
            assert src.colorinterp[3].name == "alpha"
        report = validate_raster(p)
        assert status(report, "raster_nodata_missing") == "pass"
        assert len(report["statistics"]) == 3  # alpha band skipped

    @pytest.mark.parametrize("old,new,dtype", [
        (b"255", b"300", "uint8"),
        (b"-99", b"1.5", "int16"),
    ])
    def test_nodata_out_of_range(self, tmp_path, old, new, dtype):
        data = (gradient() % 100).astype(dtype)
        p = write_tif(tmp_path / "oor.tif", data, nodata=float(old), compress="deflate")
        patch_nodata(p, old, new)
        report = validate_raster(p)
        assert status(report, "raster_nodata_out_of_range") == "fail"
        assert new.decode() in results(report, "raster_nodata_out_of_range")[0]["message"]
        # A hidden, unrepresentable nodata is not "missing".
        assert status(report, "raster_nodata_missing") == "pass"
        info = raster_info(p)
        assert info["nodata"] == [float(new)]

    def test_nodata_representable_helper(self):
        assert nodata_representable(0, "uint8")
        assert not nodata_representable(-1, "uint8")
        assert not nodata_representable(256, "uint8")
        assert not nodata_representable(1.5, "int32")
        assert not nodata_representable(float("nan"), "int16")
        assert nodata_representable(float("nan"), "float32")
        assert not nodata_representable(1e39, "float32")
        assert nodata_representable(-3.4028234663852886e38, "float32")

    def test_all_nodata(self, tmp_path):
        p = write_tif(tmp_path / "allnd.tif", np.full((32, 32), -9999, "float32"),
                      nodata=-9999, compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_all_nodata") == "fail"
        assert status(report, "raster_empty_band") == "pass"
        assert status(report, "raster_constant_band") == "skip"
        assert report["statistics"][0]["min"] is None

    def test_empty_band_all_nan(self, tmp_path):
        p = write_tif(tmp_path / "nan.tif", np.full((16, 16), np.nan, "float32"),
                      compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_empty_band") == "fail"
        assert status(report, "raster_all_nodata") == "pass"
        assert status(report, "raster_nan_without_nodata") == "fail"

    def test_empty_band_fully_masked(self, tmp_path):
        p = write_tif(tmp_path / "masked.tif", gradient(dtype="uint8"), compress="deflate")
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(p, "r+") as dst:
                dst.write_mask(np.zeros((64, 64), dtype="uint8"))
        report = validate_raster(p)
        assert status(report, "raster_empty_band") == "fail"
        assert "masked" in results(report, "raster_empty_band")[0]["message"]

    def test_constant_band(self, tmp_path):
        p = write_tif(tmp_path / "const.tif", np.full((16, 16), 7, "uint8"), nodata=0,
                      compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_constant_band") == "fail"
        assert results(report, "raster_constant_band")[0]["severity"] == "info"

    def test_nan_without_nan_nodata(self, tmp_path):
        data = gradient()
        data[5, 5] = np.nan
        p = write_tif(tmp_path / "nan1.tif", data, nodata=-9999, compress="deflate")
        report = validate_raster(p)
        res = results(report, "raster_nan_without_nodata")[0]
        assert res["status"] == "fail" and res["count"] == 1
        assert report["statistics"][0]["nan_count"] == 1
        assert math.isfinite(report["statistics"][0]["mean"])

    def test_nan_nodata_is_fine(self, tmp_path):
        data = gradient()
        data[5, 5] = np.nan
        p = write_tif(tmp_path / "nan2.tif", data, nodata=float("nan"), compress="deflate")
        report = validate_raster(p)
        assert status(report, "raster_nan_without_nodata") == "pass"
        assert status(report, "raster_nodata_missing") == "pass"
        assert report["statistics"][0]["valid_count"] == 64 * 64 - 1

    def test_nodata_conflict_edge_fill(self, tmp_path):
        data = gradient(dtype="int16") + 1
        data[:3, :] = 0
        data[-3:, :] = 0
        data[:, :3] = 0
        data[:, -3:] = 0
        p = write_tif(tmp_path / "conflict.tif", data, nodata=-9999, compress="deflate")
        res = results(validate_raster(p), "raster_nodata_conflict")[0]
        assert res["status"] == "fail"
        assert "differs from nodata" in res["message"]

    def test_nodata_conflict_mask_disagreement(self, tmp_path):
        data = gradient(dtype="int16") + 1
        data[:, :10] = -1  # nodata-valued pixels
        p = write_tif(tmp_path / "maskconf.tif", data, nodata=-1, compress="deflate")
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(p, "r+") as dst:
                dst.write_mask(np.full((64, 64), 255, dtype="uint8"))  # says all valid
        res = results(validate_raster(p), "raster_nodata_conflict")[0]
        assert res["status"] == "fail"
        assert "disagree" in res["message"]

    def test_no_conflict_when_fill_matches_nodata(self, tmp_path):
        data = gradient(dtype="int16") + 1
        data[:3, :] = 0
        data[-3:, :] = 0
        p = write_tif(tmp_path / "ok.tif", data, nodata=0, compress="deflate")
        assert status(validate_raster(p), "raster_nodata_conflict") == "pass"


class TestMultiband:
    def test_per_band_results(self, tmp_path):
        bands = np.stack([gradient(), np.full((64, 64), 3, "float32")])
        p = write_tif(tmp_path / "two.tif", bands, nodata=-9999, compress="deflate")
        report = validate_raster(p)
        const = results(report, "raster_constant_band")
        assert [(r["band"], r["status"]) for r in const] == [(1, "pass"), (2, "fail")]
        findings = collect_findings({"raster": {"files": [report]}})
        fps = {f["fingerprint"] for f in findings}
        assert any(fp.endswith(":band2") for fp in fps)


class TestFindingsIntegration:
    def test_severity_override_and_off(self, no_nodata_tif):
        cfg = config_with({"raster_nodata_missing": "error", "raster_cog_uncompressed": "off"})
        report = validate_raster(no_nodata_tif, cfg)
        findings = collect_findings({"raster": {"files": [report]}}, cfg)
        by_id = {f["check_id"]: f for f in findings}
        assert by_id["raster_nodata_missing"]["severity"] == "error"
        assert exit_code(findings) == 1

        cfg_off = config_with({"raster_nodata_missing": "off"})
        report = validate_raster(no_nodata_tif, cfg_off)
        findings = collect_findings({"raster": {"files": [report]}}, cfg_off)
        assert "raster_nodata_missing" not in {f["check_id"] for f in findings}
        assert exit_code(findings) == 0

    def test_findings_carry_file_and_stable_fingerprint(self, no_nodata_tif):
        r1 = validate_raster(no_nodata_tif)
        r2 = validate_raster(no_nodata_tif)
        f1 = collect_findings({"raster": {"files": [r1]}})
        f2 = collect_findings({"raster": {"files": [r2]}})
        assert [f["fingerprint"] for f in f1] == [f["fingerprint"] for f in f2]
        assert all(f["file"] == str(no_nodata_tif) for f in f1)

    def test_vector_reports_unaffected(self):
        assert collect_findings({"geometry_validation": {}}, default_config()) == []

    def test_require_cog_escalates(self, striped_tif):
        normal = results(validate_raster(striped_tif), "raster_cog")[0]
        strict = results(validate_raster(striped_tif, require_cog=True), "raster_cog")[0]
        assert normal["status"] == strict["status"] == "fail"
        assert normal["severity"] == "warning"
        assert strict["severity"] == "error"

    def test_cog_checks_can_be_disabled(self, striped_tif):
        report = validate_raster(striped_tif, cog=False)
        assert not results(report, "raster_cog")

    def test_non_tiff_skips_cog(self, tmp_path):
        p = write_tif(tmp_path / "img.png", gradient(dtype="uint8"), driver="PNG", crs=None)
        report = validate_raster(p)
        assert status(report, "raster_cog") == "skip"
        report = validate_raster(p, require_cog=True)
        assert status(report, "raster_cog") == "fail"


class TestConsistency:
    def test_aligned_pair_is_consistent(self, aligned_pair):
        out = check_consistency(aligned_pair)
        assert out["consistent"] is True
        assert all(r["status"] == "pass" for r in out["checks"])

    def test_misaligned_grid(self, misaligned_pair):
        out = check_consistency(misaligned_pair)
        assert out["consistent"] is False
        fails = [r for r in out["checks"] if r["status"] == "fail"]
        assert [r["check_id"] for r in fails] == ["raster_consistency_alignment"]
        assert fails[0]["file"] == str(misaligned_pair[1])
        assert fails[0]["details"]["offset_pixels"][0] == pytest.approx(0.35)

    def test_alignment_tolerance_threshold(self, misaligned_pair):
        cfg = config_with(thresholds={"raster_alignment_tolerance": 0.5})
        assert check_consistency(misaligned_pair, cfg)["consistent"] is True

    def test_all_mismatches_reported_per_file(self, tmp_path):
        a = write_tif(tmp_path / "a.tif", gradient(), nodata=-9999, compress="deflate")
        b = write_tif(tmp_path / "b.tif", np.stack([gradient(dtype="int16")] * 2),
                      crs="EPSG:32634", transform=from_origin(500000, 4000000, 20, 20),
                      nodata=-1, compress="deflate")
        c = write_tif(tmp_path / "c.tif", gradient(), nodata=-9999, compress="deflate",
                      transform=from_origin(500000, 4000000, 10.5, 10.5))
        out = check_consistency([a, b, c])
        fails = {(r["check_id"], r["file"]) for r in out["checks"] if r["status"] == "fail"}
        for aspect in ("crs", "resolution", "dtype", "band_count", "nodata"):
            assert (f"raster_consistency_{aspect}", str(b)) in fails
        assert ("raster_consistency_resolution", str(c)) in fails
        assert ("raster_consistency_crs", str(c)) not in fails
        findings = collect_findings({"raster": {"files": [], "consistency": out}})
        assert {f["file"] for f in findings} == {str(b), str(c)}
        assert {f["severity"] for f in findings if f["check_id"] == "raster_consistency_nodata"} \
            == {"warning"}

    def test_single_file_has_nothing_to_compare(self, good_tif):
        out = check_consistency([good_tif])
        assert out["consistent"] is True and out["checks"] == []

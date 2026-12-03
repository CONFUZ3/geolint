"""End-to-end tests for ``geolint raster`` (validate / info / fix) via subprocess."""

import argparse
import json

import pytest

rasterio = pytest.importorskip("rasterio")

from tests.raster.conftest import REPO_ROOT, run_cli  # noqa: E402


def validate(*args, cwd):
    return run_cli("raster", "validate", *args, cwd=cwd)


class TestValidateCli:
    def test_clean_raster_exit_zero_json(self, good_tif, tmp_path):
        r = validate(good_tif, "--json", cwd=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        data = json.loads(r.stdout)
        assert data["findings"] == []
        assert data["summary"]["total"] == 0
        fr = data["raster"]["files"][0]
        assert fr["status"] == "ok"
        assert fr["statistics"][0]["band"] == 1

    def test_text_output(self, no_nodata_tif, tmp_path):
        r = validate(no_nodata_tif, cwd=tmp_path)
        assert r.returncode == 0  # warning only
        assert "raster_nodata_missing" in r.stdout
        assert "band 1: min=" in r.stdout
        assert "Findings: 0 error, 1 warning" in r.stdout

    def test_error_exit_code(self, no_crs_tif, tmp_path):
        r = validate(no_crs_tif, "--json", cwd=tmp_path)
        assert r.returncode == 1
        ids = {f["check_id"] for f in json.loads(r.stdout)["findings"]}
        assert "raster_crs_missing" in ids

    def test_strict_fails_on_warnings(self, no_nodata_tif, tmp_path):
        assert validate(no_nodata_tif, cwd=tmp_path).returncode == 0
        assert validate(no_nodata_tif, "--strict", cwd=tmp_path).returncode == 1

    def test_require_cog(self, striped_tif, cog_tif, tmp_path):
        assert validate(striped_tif, cwd=tmp_path).returncode == 0
        r = validate(striped_tif, "--require-cog", "--json", cwd=tmp_path)
        assert r.returncode == 1
        sev = {f["check_id"]: f["severity"] for f in json.loads(r.stdout)["findings"]}
        assert sev["raster_cog"] == "error"
        assert validate(cog_tif, "--require-cog", cwd=tmp_path).returncode == 0

    def test_config_severity_override(self, no_nodata_tif, tmp_path):
        cfg = tmp_path / "geolint.toml"
        cfg.write_text('[severity]\nraster_nodata_missing = "error"\n')
        r = validate(no_nodata_tif, "--config", cfg, "--json", cwd=tmp_path)
        assert r.returncode == 1
        sev = {f["check_id"]: f["severity"] for f in json.loads(r.stdout)["findings"]}
        assert sev["raster_nodata_missing"] == "error"

    def test_config_auto_discovered_and_off(self, no_crs_tif, tmp_path):
        (tmp_path / "geolint.toml").write_text(
            '[severity]\nraster_crs_missing = "off"\nraster_extent_outside_crs = "off"\n')
        r = validate(no_crs_tif, "--json", cwd=tmp_path)
        assert r.returncode == 0, r.stdout
        data = json.loads(r.stdout)
        assert data["config"].endswith("geolint.toml")
        assert "raster_crs_missing" not in {f["check_id"] for f in data["findings"]}

    def test_threshold_from_config(self, good_tif, tmp_path):
        (tmp_path / "geolint.toml").write_text("[thresholds]\nraster_stats_max_pixels = 50\n")
        data = json.loads(validate(good_tif, "--json", cwd=tmp_path).stdout)
        assert data["raster"]["files"][0]["statistics"][0]["sampled"] is True

    def test_sarif(self, no_crs_tif, no_nodata_tif, tmp_path):
        out = tmp_path / "reports" / "raster.sarif"
        r = validate(no_crs_tif, no_nodata_tif, "--sarif", out, cwd=tmp_path)
        assert r.returncode == 1
        sarif = json.loads(out.read_text())
        assert sarif["version"] == "2.1.0"
        run = sarif["runs"][0]
        uris = {res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
                for res in run["results"]}
        assert uris == {str(no_crs_tif), str(no_nodata_tif)}
        rule_ids = [rule["id"] for rule in run["tool"]["driver"]["rules"]]
        assert "raster_crs_missing" in rule_ids
        assert len(rule_ids) == len(set(rule_ids))

    def test_baseline_round_trip(self, no_crs_tif, tmp_path):
        base = tmp_path / "baseline.json"
        r = validate(no_crs_tif, "--write-baseline", base, cwd=tmp_path)
        assert r.returncode == 0 and base.exists()
        r = validate(no_crs_tif, "--baseline", base, "--json", cwd=tmp_path)
        assert r.returncode == 0, r.stdout
        data = json.loads(r.stdout)
        assert data["findings"] == [] and data["suppressed"] > 0

    def test_consistency(self, misaligned_pair, tmp_path):
        a, b = misaligned_pair
        r = validate(a, b, "--consistency", "--json", cwd=tmp_path)
        assert r.returncode == 1
        data = json.loads(r.stdout)
        assert data["raster"]["consistency"]["consistent"] is False
        f = [f for f in data["findings"] if f["check_id"] == "raster_consistency_alignment"]
        assert f and f[0]["file"] == str(b)
        r = validate(a, b, "--consistency", cwd=tmp_path)
        assert "INCONSISTENT" in r.stdout

    def test_consistency_ok(self, aligned_pair, tmp_path):
        r = validate(*aligned_pair, "--consistency", cwd=tmp_path)
        assert r.returncode == 0, r.stdout
        assert "CONSISTENT" in r.stdout

    def test_missing_file(self, tmp_path):
        r = validate(tmp_path / "nope.tif", cwd=tmp_path)
        assert r.returncode == 1
        assert "input not found" in r.stdout

    def test_unreadable_file(self, tmp_path):
        bad = tmp_path / "bad.tif"
        bad.write_bytes(b"garbage")
        r = validate(bad, "--json", cwd=tmp_path)
        assert r.returncode == 1
        ids = [f["check_id"] for f in json.loads(r.stdout)["findings"]]
        assert ids == ["raster_unreadable"]

    def test_no_subcommand_prints_help(self, tmp_path):
        r = run_cli("raster", cwd=tmp_path)
        assert r.returncode == 1
        assert "validate" in r.stdout


class TestInfoCli:
    def test_info_json(self, cog_tif, tmp_path):
        r = run_cli("raster", "info", cog_tif, "--json", cwd=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        info = json.loads(r.stdout)
        for key in ("driver", "width", "height", "count", "dtypes", "crs", "transform",
                    "resolution", "bounds", "bounds_wgs84", "nodata", "block_shapes",
                    "overviews", "compression", "layout"):
            assert key in info, key
        assert info["crs"] == "EPSG:32633"
        assert info["resolution"] == [10.0, 10.0]
        assert info["layout"] == "COG"
        assert info["overviews"]
        w, s, e, n = info["bounds_wgs84"]
        assert 14 < w < e < 16 and 35 < s < n < 37

    def test_info_text_and_no_crs(self, no_georef_tif, tmp_path):
        r = run_cli("raster", "info", no_georef_tif, cwd=tmp_path)
        assert r.returncode == 0
        assert "CRS:          (none)" in r.stdout
        assert "Bounds WGS84: (none)" in r.stdout

    def test_info_missing(self, tmp_path):
        assert run_cli("raster", "info", tmp_path / "x.tif", cwd=tmp_path).returncode == 1


class TestFixCli:
    def test_fix_to_cog_then_validate(self, striped_tif, tmp_path):
        out = tmp_path / "out.tif"
        r = run_cli("raster", "fix", striped_tif, "-o", out, "--to-cog", "--compress",
                    "deflate", "--set-nodata", "0", cwd=tmp_path)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "COG verification: passed" in r.stdout
        assert "set nodata to 0" in r.stdout
        v = validate(out, "--require-cog", "--strict", cwd=tmp_path)
        assert v.returncode == 0, v.stdout

    def test_fix_negative_nodata_rejected_for_unsigned(self, striped_tif, tmp_path):
        out = tmp_path / "neg.tif"
        r = run_cli("raster", "fix", striped_tif, "-o", out, "--set-nodata", "-1",
                    cwd=tmp_path)
        assert r.returncode == 1
        assert "cannot be represented" in r.stdout
        assert not out.exists()

    def test_fix_json_and_require_cog(self, no_crs_tif, tmp_path):
        out = tmp_path / "fixed.tif"
        r = run_cli("raster", "fix", no_crs_tif, "-o", out, "--to-cog", "--assign-crs",
                    "EPSG:32633", "--set-nodata", "-9999", "--json", cwd=tmp_path)
        assert r.returncode == 0, r.stdout
        report = json.loads(r.stdout)
        assert report["verified"] is True
        assert report["cog"]["is_cog"] is True
        v = validate(out, "--require-cog", "--json", cwd=tmp_path)
        ids = {f["check_id"] for f in json.loads(v.stdout)["findings"]}
        assert "raster_cog" not in ids and "raster_crs_missing" not in ids

    def test_fix_errors(self, good_tif, tmp_path):
        r = run_cli("raster", "fix", good_tif, "-o", tmp_path / "x.tif", "--assign-crs",
                    "NOT_A_CRS", cwd=tmp_path)
        assert r.returncode == 1 and "Fix failed" in r.stdout
        r = run_cli("raster", "fix", tmp_path / "missing.tif", "-o", tmp_path / "y.tif",
                    cwd=tmp_path)
        assert r.returncode == 1
        r = run_cli("raster", "fix", good_tif, "-o", tmp_path / "z.tif", "--compress", "jpeg",
                    cwd=tmp_path)
        assert r.returncode == 2  # argparse choice error


class TestOptionalDependency:
    def test_core_cli_does_not_import_rasterio(self, tmp_path):
        import os
        import subprocess
        import sys

        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        code = ("import sys, geolint.cli.main, geolint.raster.cli; "
                "print('rasterio' in sys.modules)")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=env, cwd=str(tmp_path))
        assert r.stdout.strip() == "False", r.stderr

    def test_missing_rasterio_message(self, monkeypatch, capsys):
        from geolint.raster import cli

        monkeypatch.setattr(cli, "rasterio_available", lambda: False)
        for fn in (cli.cmd_validate, cli.cmd_info, cli.cmd_fix):
            assert fn(argparse.Namespace()) == 1
        assert 'pip install "geolint[raster]"' in capsys.readouterr().out

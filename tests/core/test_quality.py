"""Tests for geolint.core.quality (ISO 19157 completeness and positional accuracy)."""

import json
import math

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from geolint.core.quality import (
    completeness,
    format_quality_text,
    nssda_horizontal_accuracy,
    positional_accuracy,
    quality_report,
    to_metric_crs,
)

UTM = "EPSG:32633"
X0, Y0 = 500000.0, 5000000.0


def _pts(coords, crs=UTM, **cols):
    return gpd.GeoDataFrame(cols, geometry=[Point(x, y) for x, y in coords], crs=crs)


def _grid(n=4, spacing=100.0):
    return [(X0 + i * spacing, Y0 + j * spacing) for i in range(n) for j in range(n)]


# ---------------------------------------------------------------------------
# NSSDA known answers
# ---------------------------------------------------------------------------

class TestNssda:
    def test_circular_case(self):
        r = nssda_horizontal_accuracy(1.0, 1.0)
        assert r["accuracy_95"] == pytest.approx(1.7308 * math.sqrt(2))
        assert r["accuracy_95"] == pytest.approx(2.44773, abs=1e-5)
        assert r["method"].startswith("circular")

    def test_elliptical_case(self):
        r = nssda_horizontal_accuracy(3.0, 4.0)
        assert r["accuracy_95"] == pytest.approx(2.4477 * 0.5 * 7.0)
        assert r["accuracy_95"] == pytest.approx(8.56695, abs=1e-5)
        assert r["rmse_ratio"] == pytest.approx(0.75)
        assert r["approximation_valid"]

    def test_ratio_outside_range_flagged(self):
        r = nssda_horizontal_accuracy(1.0, 0.1)
        assert not r["approximation_valid"]
        assert r["accuracy_95"] == pytest.approx(2.4477 * 0.5 * 1.1)

    def test_formulas_agree_near_equality(self):
        a = nssda_horizontal_accuracy(1.0, 1.0)["accuracy_95"]
        b = nssda_horizontal_accuracy(1.0, 0.995)["accuracy_95"]
        assert a == pytest.approx(b, rel=0.01)

    def test_zero_error(self):
        assert nssda_horizontal_accuracy(0.0, 0.0)["accuracy_95"] == 0.0


# ---------------------------------------------------------------------------
# Positional accuracy
# ---------------------------------------------------------------------------

class TestPositionalAccuracy:
    def test_known_rmse_3_4_5(self):
        ctrl = _pts([(X0, Y0), (X0 + 100, Y0), (X0, Y0 + 100), (X0 + 100, Y0 + 100)])
        offsets = [(3, 4), (-3, -4), (3, -4), (-3, 4)]
        ds = _pts([(x + dx, y + dy) for (x, y), (dx, dy) in zip(ctrl.geometry.apply(
            lambda p: (p.x, p.y)), offsets)])
        r = positional_accuracy(ds, ctrl, match_tolerance=10)
        assert r["matched_count"] == 4
        assert r["rmse_x"] == pytest.approx(3.0)
        assert r["rmse_y"] == pytest.approx(4.0)
        assert r["rmse_r"] == pytest.approx(5.0)
        assert r["max_error"] == pytest.approx(5.0)
        assert r["mean_dx"] == pytest.approx(0.0)
        assert r["nssda"]["accuracy_95"] == pytest.approx(8.56695, abs=1e-5)
        assert r["crs"]["reprojected"] is False
        assert any("at least 20" in n for n in r["notes"])

    def test_known_rmse_mixed_errors(self):
        # dx = 1, 2, 3 ; dy = 0 -> RMSE_x = sqrt(14/3), RMSE_y = 0
        ctrl = _pts([(X0, Y0), (X0 + 100, Y0), (X0 + 200, Y0)])
        ds = _pts([(X0 + 1, Y0), (X0 + 102, Y0), (X0 + 203, Y0)])
        r = positional_accuracy(ds, ctrl)
        assert r["rmse_x"] == pytest.approx(math.sqrt(14 / 3))
        assert r["rmse_x"] == pytest.approx(2.160247, abs=1e-6)
        assert r["rmse_y"] == pytest.approx(0.0)
        assert r["rmse_r"] == pytest.approx(2.160247, abs=1e-6)
        assert r["max_error"] == pytest.approx(3.0)
        assert r["mean_dx"] == pytest.approx(2.0)
        assert not r["nssda"]["approximation_valid"]
        assert any("outside the NSSDA" in n for n in r["notes"])

    def test_circular_known_answer_with_twenty_points(self):
        ctrl_xy = _grid(5)[:20]
        signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)] * 5
        ds = _pts([(x + 2 * sx, y + 2 * sy) for (x, y), (sx, sy) in zip(ctrl_xy, signs)])
        r = positional_accuracy(ds, _pts(ctrl_xy))
        assert r["rmse_x"] == pytest.approx(2.0)
        assert r["rmse_y"] == pytest.approx(2.0)
        assert r["rmse_r"] == pytest.approx(2 * math.sqrt(2))
        assert r["nssda"]["accuracy_95"] == pytest.approx(1.7308 * 2 * math.sqrt(2))
        assert not any("at least 20" in n for n in r["notes"])

    def test_nearest_vertex_of_lines(self):
        ctrl = _pts([(X0, Y0), (X0 + 50, Y0 + 50)])
        ds = gpd.GeoDataFrame(geometry=[
            LineString([(X0 + 1, Y0), (X0 + 20, Y0)]),
            box(X0 + 50, Y0 + 51, X0 + 60, Y0 + 60),
        ], crs=UTM)
        r = positional_accuracy(ds, ctrl, match_tolerance=5)
        assert r["matched_count"] == 2
        assert r["rmse_x"] == pytest.approx(math.sqrt(0.5))
        assert r["rmse_y"] == pytest.approx(math.sqrt(0.5))
        assert {w["dataset_index"] for w in r["worst"]} == {0, 1}

    def test_tolerance_excludes_far_points(self):
        ctrl = _pts([(X0, Y0), (X0 + 1000, Y0)])
        ds = _pts([(X0 + 1, Y0)])
        r = positional_accuracy(ds, ctrl, match_tolerance=5)
        assert r["matched_count"] == 1
        assert r["unmatched_reasons"] == {"beyond match tolerance": 1}
        assert r["sample_unmatched_indices"] == [1]

    def test_match_by_key(self):
        ctrl = _pts([(X0, Y0), (X0 + 10, Y0), (X0 + 20, Y0), (X0 + 30, Y0)],
                    cid=["a", "b", "c", None])
        # Feature 'a' lies nearer to control 'b' spatially; key matching must win.
        ds = _pts([(X0 + 9, Y0), (X0 + 12, Y0), (X0 + 20, Y0), (X0 + 20, Y0)],
                  cid=["a", "b", "x", "x"])
        r = positional_accuracy(ds, ctrl, key="cid")
        assert r["matched_count"] == 2
        assert r["rmse_x"] == pytest.approx(math.sqrt((81 + 4) / 2))
        assert r["unmatched_reasons"] == {"key not found in dataset": 1, "null key": 1}

    def test_duplicate_key_in_dataset_is_unmatched(self):
        ctrl = _pts([(X0, Y0)], cid=["a"])
        ds = _pts([(X0, Y0), (X0 + 1, Y0)], cid=["a", "a"])
        r = positional_accuracy(ds, ctrl, key="cid")
        assert r["matched_count"] == 0
        assert r["rmse_r"] is None
        assert r["unmatched_reasons"] == {"duplicate key in dataset": 1}

    def test_geographic_input_reprojected_to_utm(self):
        ctrl = _pts([(X0, Y0), (X0 + 100, Y0), (X0, Y0 + 100), (X0 + 100, Y0 + 100)])
        offsets = [(3, 4), (-3, -4), (3, -4), (-3, 4)]
        ds = _pts([(p.x + dx, p.y + dy) for p, (dx, dy) in zip(ctrl.geometry, offsets)])
        r = positional_accuracy(ds.to_crs(4326), ctrl.to_crs(4326))
        assert r["crs"]["reprojected"] is True
        assert r["crs"]["working"] == "EPSG:32633"
        assert any("reprojected" in n for n in r["notes"])
        assert r["rmse_x"] == pytest.approx(3.0, abs=1e-4)
        assert r["rmse_y"] == pytest.approx(4.0, abs=1e-4)

    def test_dataset_in_other_crs_is_aligned(self):
        ctrl = _pts([(X0, Y0), (X0 + 100, Y0)])
        ds = _pts([(X0 + 1, Y0), (X0 + 101, Y0)]).to_crs(3857)
        r = positional_accuracy(ds, ctrl)
        assert r["rmse_x"] == pytest.approx(1.0, abs=1e-6)

    def test_non_point_control_rejected(self):
        ctrl = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=UTM)
        with pytest.raises(ValueError, match="Point"):
            positional_accuracy(_pts([(0, 0)]), ctrl)

    def test_empty_dataset(self):
        ctrl = _pts([(X0, Y0)])
        empty = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=UTM), crs=UTM)
        r = positional_accuracy(empty, ctrl)
        assert r["matched_count"] == 0
        assert r["nssda"] is None

    def test_no_crs_assumes_metres(self):
        ctrl = gpd.GeoDataFrame(geometry=[Point(0, 0)])
        ds = gpd.GeoDataFrame(geometry=[Point(2, 0)])
        r = positional_accuracy(ds, ctrl)
        assert r["rmse_x"] == pytest.approx(2.0)
        assert any("assumed" in n for n in r["notes"])


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------

class TestCompleteness:
    def test_by_key_with_duplicates_and_nulls(self):
        ref = _pts(_grid(2) + [(X0, Y0)], k=[1, 2, 3, 4, None])
        ds = _pts(_grid(2) + [(X0, Y0), (X0, Y0)], k=[1, 2, 2, 5, 1, None])
        r = completeness(ds, ref, key="k")
        # Pairs: 1-1, 2-2. Ref 3, 4, null omitted. Ds second 2, 5, second 1, null excess.
        assert r["matched"] == 2
        assert r["omission"]["count"] == 3
        assert r["omission"]["rate"] == pytest.approx(3 / 5)
        assert r["commission"]["count"] == 4
        assert r["commission"]["rate"] == pytest.approx(4 / 5)
        assert r["completeness_rate"] == pytest.approx(2 / 5)
        assert r["null_keys"] == {"reference": 1, "dataset": 1}
        assert r["duplicate_key_rows"]["dataset"] == 4
        assert sorted(r["omission"]["sample_keys"], key=str) == [3, 4, None]

    def test_spatial_exact_default(self):
        ref = _pts(_grid(2))
        ds = _pts(_grid(2)[:3] + [(X0 + 5000, Y0)])
        r = completeness(ds, ref)
        assert r["method"] == "spatial"
        assert r["match_tolerance"] == 0.0
        assert r["matched"] == 3
        assert r["omission"]["count"] == 1
        assert r["omission"]["sample_reference_indices"] == [3]
        assert r["commission"]["sample_dataset_indices"] == [3]
        assert r["omission"]["rate"] == pytest.approx(0.25)

    def test_spatial_tolerance_and_one_to_one(self):
        ref = _pts([(X0, Y0), (X0 + 100, Y0)])
        # Two dataset points near the first reference point; only one may match.
        ds = _pts([(X0 + 0.5, Y0), (X0 + 0.2, Y0), (X0 + 101, Y0)])
        r = completeness(ds, ref, match_tolerance=2)
        assert r["matched"] == 2
        assert r["commission"]["count"] == 1
        assert r["commission"]["sample_dataset_indices"] == [0]  # 0.2 is closer
        assert r["match_distance"]["max"] == pytest.approx(1.0)

    def test_polygons_use_hausdorff(self):
        ref = gpd.GeoDataFrame(geometry=[box(X0, Y0, X0 + 10, Y0 + 10)], crs=UTM)
        ds = gpd.GeoDataFrame(geometry=[box(X0, Y0, X0 + 13, Y0 + 10)], crs=UTM)
        assert completeness(ds, ref, match_tolerance=2)["matched"] == 0
        assert completeness(ds, ref, match_tolerance=3)["matched"] == 1

    def test_geographic_tolerance_in_metres(self):
        ref = _pts([(X0, Y0)]).to_crs(4326)
        ds = _pts([(X0 + 5, Y0)]).to_crs(4326)
        assert completeness(ds, ref, match_tolerance=4)["matched"] == 0
        r = completeness(ds, ref, match_tolerance=6)
        assert r["matched"] == 1
        assert r["crs"]["working"] == "EPSG:32633"

    def test_empty_reference(self):
        empty = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=UTM), crs=UTM)
        r = completeness(_pts([(X0, Y0)]), empty)
        assert r["omission"]["rate"] is None
        assert r["commission"]["count"] == 1

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="not found"):
            completeness(_pts([(0, 0)], k=[1]), _pts([(0, 0)]), key="k")


class TestQualityReport:
    def test_combined_report_and_text(self):
        ctrl = _pts([(X0, Y0), (X0 + 100, Y0)])
        ds = _pts([(X0 + 1, Y0), (X0 + 101, Y0)])
        r = quality_report(ds, reference=ctrl, control_points=ctrl, match_tolerance=2)
        json.dumps(r)
        assert r["completeness"]["matched"] == 2
        assert r["positional_accuracy"]["rmse_x"] == pytest.approx(1.0)
        text = format_quality_text(r)
        assert "Omission" in text and "RMSE_r" in text and "NSSDA" in text

    def test_requires_something_to_compare(self):
        with pytest.raises(ValueError):
            quality_report(_pts([(0, 0)]))

    def test_to_metric_crs_keeps_projected(self):
        a = _pts([(X0, Y0)])
        out, others, info = to_metric_crs(a, [a.to_crs(3857)])
        assert info["working"] == "EPSG:32633"
        assert others[0].crs == a.crs
        assert out.geometry.iloc[0].x == pytest.approx(X0)

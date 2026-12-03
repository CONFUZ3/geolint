"""Tests for geolint.core.diff (feature-level dataset comparison)."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from geolint.core.diff import (
    build_changes_layer,
    diff_datasets,
    dtype_kind,
    format_diff_text,
    json_safe,
    values_equal,
    write_vector_layer,
)


def _gdf(data, geoms, crs="EPSG:3857"):
    return gpd.GeoDataFrame(data, geometry=geoms, crs=crs)


@pytest.fixture
def old_new():
    old = _gdf(
        {"id": [1, 2, 3, 4], "name": ["a", "b", "c", "d"], "pop": [10, 20, 30, 40]},
        [Point(0, 0), Point(1, 1), box(0, 0, 1, 1), Point(3, 3)],
    )
    new = _gdf(
        {"id": [1, 2, 3, 5], "name": ["a", "B", "c", "e"], "pop": [10, 20, 31, 50]},
        [Point(0, 0), Point(1, 1), box(0, 0, 2, 1), Point(9, 9)],
    )
    return old, new


class TestKeyMatching:
    def test_classification(self, old_new):
        old, new = old_new
        r = diff_datasets(old, new, key="id")
        s = r.report["summary"]
        assert s == {
            "added": 1, "removed": 1, "modified": 2, "unchanged": 1,
            "geometry_changed": 0, "attributes_changed": 1, "both_changed": 1,
            "geometry_within_tolerance": 0,
        }
        assert r.added == [3]
        assert r.removed == [3]
        assert r.has_changes
        assert r.report["matching"]["matched_by_key"] == 3

    def test_changed_column_values_sampled(self, old_new):
        old, new = old_new
        r = diff_datasets(old, new, key="id")
        mods = {m["key"]: m for m in r.report["samples"]["modified"]}
        assert mods[2]["change"] == "attributes"
        assert mods[2]["changed_columns"] == {"name": {"old": "b", "new": "B"}}
        assert mods[3]["change"] == "both"
        assert mods[3]["changed_columns"] == {"pop": {"old": 30, "new": 31}}
        assert mods[3]["geometry_shift"] == pytest.approx(1.0)
        assert r.report["column_change_counts"] == {"name": 1, "pop": 1}

    def test_identical_has_no_changes(self, old_new):
        old, _ = old_new
        r = diff_datasets(old, old.copy(), key="id")
        assert not r.has_changes
        assert r.report["summary"]["unchanged"] == 4
        assert r.report["feature_count_delta"] == 0

    def test_missing_key_raises(self, old_new):
        old, new = old_new
        with pytest.raises(ValueError, match="not found in new"):
            diff_datasets(old, new.drop(columns="id"), key="id")

    def test_null_and_duplicate_keys_reported_and_fallback(self):
        old = _gdf({"id": [1, 2, 2, None], "v": [1, 2, 3, 4]},
                   [Point(0, 0), Point(1, 1), Point(2, 2), Point(5, 5)])
        new = _gdf({"id": [1, 2, 2, None], "v": [1, 3, 2, 4]},
                   [Point(0, 0), Point(2, 2), Point(1, 1), Point(5, 5)])
        r = diff_datasets(old, new, key="id")
        ki = r.report["key_issues"]
        assert ki["null_keys"] == {"old": 1, "new": 1}
        assert ki["duplicate_keys"]["old"]["rows"] == 2
        assert ki["duplicate_keys"]["old"]["sample_keys"] == [2.0]
        assert ki["set_aside"] == {"old": 3, "new": 3}
        assert ki["matched_by_geometry_fallback"] == 3
        # Duplicates resolved by geometry: rows are swapped but identical.
        assert not r.has_changes
        assert r.report["warnings"]

    def test_key_unique_on_one_side_duplicated_on_other(self):
        old = _gdf({"id": [1, 2]}, [Point(0, 0), Point(1, 1)])
        new = _gdf({"id": [1, 2, 2]}, [Point(0, 0), Point(1, 1), Point(7, 7)])
        r = diff_datasets(old, new, key="id")
        assert r.report["key_issues"]["ambiguous_rows"]["old"] == 1
        assert r.report["summary"]["added"] == 1
        assert r.added == [2]
        assert r.report["summary"]["unchanged"] == 2

    def test_numeric_vs_text_keys(self):
        old = _gdf({"id": [1, 2]}, [Point(0, 0), Point(1, 1)])
        new = _gdf({"id": ["1", "2"]}, [Point(0, 0), Point(1, 1)])
        r = diff_datasets(old, new, key="id")
        assert r.report["summary"]["unchanged"] == 2
        assert any("compared as text" in w for w in r.report["warnings"])

    def test_geom_tolerance_hides_small_shift_with_key(self):
        old = _gdf({"id": [1]}, [Point(0, 0)])
        new = _gdf({"id": [1]}, [Point(0.001, 0)])
        assert diff_datasets(old, new, key="id").report["summary"]["geometry_changed"] == 1
        r = diff_datasets(old, new, key="id", geom_tolerance=0.01)
        assert r.report["summary"]["unchanged"] == 1
        assert r.report["summary"]["geometry_within_tolerance"] == 1


class TestGeometryMatching:
    def test_exact_match_is_order_independent(self):
        ring = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
        rotated_reversed = [(1, 1), (1, 0), (0, 0), (0, 1), (1, 1)]
        old = _gdf({"n": ["a", "b"]}, [Polygon(ring), LineString([(5, 5), (6, 6)])])
        new = _gdf({"n": ["b", "a"]},
                   [LineString([(5, 5), (6, 6)]), Polygon(rotated_reversed)])
        r = diff_datasets(old, new)
        assert r.report["matching"]["matched_geometry_exact"] == 2
        assert not r.has_changes

    def test_duplicate_geometries_pair_by_attributes(self):
        old = _gdf({"n": ["x", "y"]}, [Point(0, 0), Point(0, 0)])
        new = _gdf({"n": ["y", "x"]}, [Point(0, 0), Point(0, 0)])
        r = diff_datasets(old, new)
        assert r.report["summary"]["unchanged"] == 2

    def test_tolerance_matching_uses_hausdorff(self):
        old = _gdf({"n": ["a", "b"]}, [box(0, 0, 10, 10), Point(100, 100)])
        new = _gdf({"n": ["a", "b"]}, [box(0.2, 0, 10.2, 10), Point(100.5, 100)])
        # Exact only: everything looks added/removed.
        r0 = diff_datasets(old, new)
        assert r0.report["summary"]["added"] == 2 and r0.report["summary"]["removed"] == 2
        r = diff_datasets(old, new, geom_tolerance=0.3)
        assert r.report["matching"]["matched_geometry_tolerance"] == 1
        assert r.report["summary"]["unchanged"] == 1
        assert r.report["summary"]["added"] == 1
        r2 = diff_datasets(old, new, geom_tolerance=1.0)
        assert r2.report["summary"]["unchanged"] == 2

    def test_tolerance_matching_is_one_to_one_closest_first(self):
        old = _gdf({"n": [1, 2]}, [Point(0, 0), Point(1, 0)])
        new = _gdf({"n": [2, 1]}, [Point(1.1, 0), Point(0.1, 0)])
        r = diff_datasets(old, new, geom_tolerance=0.5)
        assert sorted(r.unchanged) == [(0, 1), (1, 0)]

    def test_attribute_only_change_without_key(self):
        old = _gdf({"n": ["a"]}, [Point(0, 0)])
        new = _gdf({"n": ["b"]}, [Point(0, 0)])
        r = diff_datasets(old, new)
        assert r.report["summary"]["attributes_changed"] == 1
        assert r.modified[0]["changed_columns"] == ["n"]

    def test_null_and_empty_geometries(self):
        old = _gdf({"n": ["a", "b", "c"]}, [None, Point(), Point(0, 0)])
        new = _gdf({"n": ["a", "b", "c"]}, [None, Point(), Point(0, 0)])
        r = diff_datasets(old, new, geom_tolerance=1)
        assert r.report["summary"]["unchanged"] == 3
        old2 = _gdf({"id": [1]}, [None])
        new2 = _gdf({"id": [1]}, [Point(1, 1)])
        r2 = diff_datasets(old2, new2, key="id", geom_tolerance=1)
        assert r2.report["summary"]["geometry_changed"] == 1

    def test_multipart(self):
        from shapely.geometry import MultiPoint
        old = _gdf({"n": [1]}, [MultiPoint([(0, 0), (1, 1)])])
        new = _gdf({"n": [1]}, [MultiPoint([(1, 1), (0, 0)])])
        assert not diff_datasets(old, new).has_changes


class TestSchemaAndCrs:
    def test_schema_changes(self):
        old = _gdf({"a": [1], "b": ["x"], "c": [1]}, [Point(0, 0)])
        new = _gdf({"a": [1], "c": ["1"], "d": [2.0]}, [Point(0, 0)])
        r = diff_datasets(old, new)
        sch = r.report["schema"]
        assert [c["name"] for c in sch["added"]] == ["d"]
        assert [c["name"] for c in sch["removed"]] == ["b"]
        assert [c["name"] for c in sch["type_changed"]] == ["c"]
        assert sch["changed"] and r.has_changes

    def test_storage_width_change_is_informational(self):
        old = _gdf({"a": np.array([1], dtype="int32")}, [Point(0, 0)])
        new = _gdf({"a": np.array([1], dtype="int64")}, [Point(0, 0)])
        r = diff_datasets(old, new)
        assert r.report["schema"]["type_changed"] == []
        assert r.report["schema"]["storage_changed"][0]["name"] == "a"
        assert not r.has_changes

    def test_ignore_columns(self):
        old = _gdf({"a": [1], "ts": ["2020"]}, [Point(0, 0)])
        new = _gdf({"a": [1], "ts": ["2021"], "extra": [1]}, [Point(0, 0)])
        r = diff_datasets(old, new, ignore_columns=["ts", "extra"])
        assert not r.has_changes
        assert r.report["schema"]["ignored"] == ["extra", "ts"]

    def test_crs_change_reprojects_new(self):
        old = _gdf({"id": [1]}, [Point(10, 50)], crs="EPSG:4326")
        new = old.to_crs("EPSG:3857")
        r = diff_datasets(old, new, key="id", geom_tolerance=1e-7)
        crs = r.report["crs"]
        assert crs["changed"] and crs["reprojected"]
        assert "reprojected" in crs["note"]
        assert r.report["summary"]["unchanged"] == 1
        assert r.has_changes  # the CRS itself changed

    def test_missing_crs_on_one_side(self):
        old = _gdf({"id": [1]}, [Point(0, 0)])
        new = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(0, 0)])
        r = diff_datasets(old, new, key="id")
        assert r.report["crs"]["changed"]
        assert r.report["summary"]["unchanged"] == 1

    def test_empty_datasets(self):
        empty = gpd.GeoDataFrame({"id": pd.Series([], dtype="int64")},
                                 geometry=gpd.GeoSeries([], crs=3857), crs=3857)
        r = diff_datasets(empty, empty.copy())
        assert not r.has_changes
        some = _gdf({"id": [1, 2]}, [Point(0, 0), Point(1, 1)])
        r2 = diff_datasets(empty, some, key="id")
        assert r2.report["summary"]["added"] == 2
        assert r2.report["feature_count_delta"] == 2
        assert len(r2.changes_layer()) == 2

    def test_negative_tolerance_rejected(self, old_new):
        with pytest.raises(ValueError):
            diff_datasets(*old_new, geom_tolerance=-1)


class TestChangesLayer:
    def test_layer_contents(self, old_new):
        old, new = old_new
        r = diff_datasets(old, new, key="id")
        layer = build_changes_layer(r)
        assert sorted(layer["change_type"]) == ["added", "modified", "modified", "removed"]
        removed = layer[layer["change_type"] == "removed"].iloc[0]
        assert removed.geometry.equals(Point(3, 3))  # old geometry
        assert removed["id"] == 4
        added = layer[layer["change_type"] == "added"].iloc[0]
        assert added.geometry.equals(Point(9, 9))
        both = layer[layer["change_detail"] == "both"].iloc[0]
        assert both["changed_columns"] == "pop"
        assert layer.crs == old.crs

    @pytest.mark.parametrize("suffix", [".gpkg", ".geojson"])
    def test_write_round_trip(self, old_new, tmp_path, suffix):
        old, new = old_new
        r = diff_datasets(old, new, key="id")
        path = write_vector_layer(r.changes_layer(), tmp_path / f"changes{suffix}")
        back = gpd.read_file(path)
        assert len(back) == 4
        assert "change_type" in back.columns

    @pytest.mark.parametrize("suffix", [".gpkg", ".geojson"])
    def test_write_empty_layer(self, old_new, tmp_path, suffix):
        old, _ = old_new
        r = diff_datasets(old, old.copy())
        path = write_vector_layer(r.changes_layer(), tmp_path / f"none{suffix}")
        assert path.exists()
        assert len(gpd.read_file(path)) == 0

    def test_meta_column_collision(self):
        old = _gdf({"change_type": ["x"]}, [Point(0, 0)])
        new = _gdf({"change_type": ["y"]}, [Point(0, 0)])
        layer = diff_datasets(old, new).changes_layer()
        assert layer["change_type"].iloc[0] == "modified"
        assert layer["change_type_1"].iloc[0] == "y"


class TestHelpers:
    def test_report_is_json_serialisable(self, old_new):
        r = diff_datasets(*old_new, key="id")
        json.dumps(r.report)
        text = format_diff_text(r.report)
        assert "Added: 1" in text and "CHANGED" in text

    def test_values_equal_nulls(self):
        eq = values_equal([1, None, np.nan, "a", pd.NA], [1.0, None, None, "b", 1])
        assert eq.tolist() == [True, True, True, False, False]

    def test_json_safe(self):
        assert json_safe(np.int64(3)) == 3
        assert json_safe(np.float32(1.5)) == 1.5
        assert json_safe(float("nan")) is None
        assert json_safe(pd.Timestamp("2020-01-01")).startswith("2020-01-01")
        assert json_safe(Point(1, 2)) == "POINT (1 2)"

    def test_dtype_kind(self):
        assert dtype_kind(np.dtype("int32")) == dtype_kind(np.dtype("int64")) == "integer"
        assert dtype_kind(np.dtype("float64")) == "float"
        assert dtype_kind(np.dtype("O")) == "text"

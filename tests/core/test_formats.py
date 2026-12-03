"""
Tests for the extended file formats in geolint.core.io and load_dataset:
FlatGeobuf, KML/KMZ, CSV (WKT), File Geodatabase, GML, DXF, MapInfo TAB, GPX.
"""

import shutil
import warnings
import zipfile

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

from geolint.core.io import (
    FORMAT_EXTENSIONS,
    SUPPORTED_INPUT_FORMATS,
    SUPPORTED_OUTPUT_FORMATS,
    is_extended_input,
    list_formats,
    resolve_format,
    save_dataset,
)
from geolint.core.validation import load_dataset, load_layers, run_validation

NEW_FORMATS = ["fgb", "kml", "csv", "gdb", "gml", "dxf", "tab"]

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


@pytest.fixture
def polys():
    """Projected polygons with int, str and float attributes."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2, 3],
            "name": ["alpha", "beta", "gamma"],
            "val": [1.5, 2.5, 3.25],
        },
        geometry=[
            Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]),
            Polygon([(200, 200), (300, 200), (300, 300), (200, 300)]),
            Polygon([(500, 0), (600, 0), (550, 80)]),
        ],
        crs="EPSG:3857",
    )


def _same_shapes(a: gpd.GeoSeries, b: gpd.GeoSeries, tol: float) -> bool:
    """Topological equality within a small area tolerance, row by row."""
    for ga, gb in zip(a, b):
        if ga is None or gb is None:
            if not (ga is None and gb is None):
                return False
            continue
        if ga.symmetric_difference(gb).area > tol:
            return False
        if ga.geom_type.startswith(("Point", "Line")) and ga.distance(gb) > tol:
            return False
    return True


def _sorted_by(gdf, col):
    return gdf.sort_values(col).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Registry / resolution
# --------------------------------------------------------------------------- #

class TestRegistry:
    def test_new_formats_registered(self):
        for fmt in NEW_FORMATS:
            assert fmt in SUPPORTED_OUTPUT_FORMATS
            assert fmt in FORMAT_EXTENSIONS
        # The original four stay unchanged.
        assert FORMAT_EXTENSIONS["shp"] == ".zip"
        assert {"gpkg", "geojson", "shp", "parquet"} <= SUPPORTED_OUTPUT_FORMATS

    @pytest.mark.parametrize("name,expected", [
        ("out.fgb", "fgb"), ("out.kml", "kml"), ("out.csv", "csv"),
        ("out.gdb", "gdb"), ("out.gml", "gml"), ("out.dxf", "dxf"),
        ("out.tab", "tab"), ("out.zip", "shp"), ("out.gpkg", "gpkg"),
        ("out.unknown", "gpkg"),
    ])
    def test_resolve_by_suffix(self, name, expected):
        assert resolve_format(name) == expected

    @pytest.mark.parametrize("alias,expected", [
        ("FlatGeobuf", "fgb"), ("filegdb", "gdb"), ("openfilegdb", "gdb"),
        ("mapinfo", "tab"), ("KML", "kml"),
    ])
    def test_aliases(self, alias, expected):
        assert resolve_format("x", alias) == expected

    def test_postgis_target_resolves(self):
        assert resolve_format("postgresql://u:p@h/db") == "postgis"
        assert resolve_format("postgres://u@h/db") == "postgis"

    def test_unknown_explicit_format_raises(self):
        with pytest.raises(ValueError):
            resolve_format("x.fgb", "nope")

    def test_list_formats(self):
        formats = list_formats()
        assert set(formats) == {"input", "output", "sources"}
        assert set(formats["output"]) == SUPPORTED_OUTPUT_FORMATS
        for ext in (".fgb", ".gml", ".gpx", ".dxf", ".tab", ".gdb", ".gdb.zip", ".kmz"):
            assert ext in formats["input"]
        assert "postgresql://" in formats["sources"]
        assert formats["input"] == SUPPORTED_INPUT_FORMATS

    def test_is_extended_input(self):
        assert is_extended_input("a.fgb")
        assert is_extended_input("A.GDB")
        assert is_extended_input("data.gdb.zip")
        assert not is_extended_input("data.zip")
        assert not is_extended_input("x.gpkg")


# --------------------------------------------------------------------------- #
# Output round trips
# --------------------------------------------------------------------------- #

class TestRoundTrip:
    @pytest.mark.parametrize("fmt", ["fgb", "gdb", "gml", "tab"])
    def test_full_fidelity_formats(self, tmp_path, polys, fmt):
        out = save_dataset(polys, tmp_path / f"out{FORMAT_EXTENSIONS[fmt]}")
        assert out.exists()
        back = load_dataset(out)
        assert len(back) == 3
        assert back.crs is not None and back.crs.to_epsg() == 3857
        back = _sorted_by(back, "id")
        assert back["id"].astype(int).tolist() == [1, 2, 3]
        assert back["name"].tolist() == ["alpha", "beta", "gamma"]
        assert back["val"].astype(float).tolist() == pytest.approx([1.5, 2.5, 3.25])
        assert _same_shapes(back.geometry, polys.geometry, tol=1e-3)

    def test_fgb_keeps_integer_dtype(self, tmp_path, polys):
        back = load_dataset(save_dataset(polys, tmp_path / "o.fgb"))
        assert pd.api.types.is_integer_dtype(back["id"])

    def test_gdb_int64_not_downcast_to_float(self, tmp_path, polys):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = save_dataset(polys, tmp_path / "o.gdb")
        back = load_dataset(out)
        assert pd.api.types.is_integer_dtype(back["id"])

    def test_gdb_is_directory_with_sanitized_layer(self, tmp_path, polys):
        import pyogrio
        out = save_dataset(polys, tmp_path / "2024 data-v1.gdb")
        assert out.is_dir()
        layers = [str(r[0]) for r in pyogrio.list_layers(out)]
        assert layers == ["L_2024_data_v1"]

    def test_gdb_rewrite_keeps_other_layers(self, tmp_path, polys):
        import pyogrio
        path = tmp_path / "x.gdb"
        polys.to_file(path, layer="other", driver="OpenFileGDB")
        save_dataset(polys, path)
        save_dataset(polys.iloc[:1], path)
        layers = sorted(str(r[0]) for r in pyogrio.list_layers(path))
        assert layers == ["other", "x"]
        assert len(gpd.read_file(path, layer="x")) == 1
        assert len(gpd.read_file(path, layer="other")) == 3

    def test_tab_precision_preserved(self, tmp_path):
        gdf = gpd.GeoDataFrame(
            {"id": [1]},
            geometry=[Point(523456.123456, 4178901.654321)],
            crs="EPSG:32633",
        )
        back = load_dataset(save_dataset(gdf, tmp_path / "p.tab"))
        assert back.geometry.iloc[0].distance(gdf.geometry.iloc[0]) < 1e-3

    def test_tab_single_point_bounds(self, tmp_path):
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(10, 20)], crs="EPSG:4326")
        back = load_dataset(save_dataset(gdf, tmp_path / "p.tab"))
        assert back.geometry.iloc[0].distance(Point(10, 20)) < 1e-6

    def test_kml_reprojects_and_notes(self, tmp_path, polys):
        notes = []
        out = save_dataset(polys, tmp_path / "o.kml", notes=notes)
        assert any("reprojected from EPSG:3857 to EPSG:4326" in n for n in notes)
        back = load_dataset(out)
        assert back.crs.to_epsg() == 4326
        assert len(back) == 3
        expected = polys.to_crs(4326).geometry
        assert _same_shapes(back.geometry, expected, tol=1e-12)
        # The KML driver maps 'name' to the KML <name> element.
        assert back["Name"].tolist() == ["alpha", "beta", "gamma"]
        assert back["val"].astype(float).tolist() == pytest.approx([1.5, 2.5, 3.25])

    def test_kml_already_wgs84_no_reprojection_note(self, tmp_path, polys):
        notes = []
        save_dataset(polys.to_crs(4326), tmp_path / "o.kml", notes=notes)
        assert not any("reprojected" in n for n in notes)

    def test_kml_without_crs_notes_assumption(self, tmp_path):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(1, 2)], crs=None)
        notes = []
        save_dataset(gdf, tmp_path / "o.kml", notes=notes)
        assert any("no CRS" in n for n in notes)

    def test_csv_wkt_round_trip_with_types_and_crs(self, tmp_path, polys):
        notes = []
        out = save_dataset(polys, tmp_path / "o.csv", notes=notes)
        assert out.with_suffix(".prj").exists()
        header = out.read_text().splitlines()[0]
        assert header.startswith("WKT")
        assert any("WKT" in n for n in notes)
        back = load_dataset(out)
        assert back.crs.to_epsg() == 3857
        assert back["id"].tolist() == [1, 2, 3]
        assert pd.api.types.is_integer_dtype(back["id"])
        assert back["val"].tolist() == pytest.approx([1.5, 2.5, 3.25])
        assert _same_shapes(back.geometry, polys.geometry, tol=1e-9)

    def test_csv_without_prj_has_no_crs(self, tmp_path, polys):
        out = save_dataset(polys, tmp_path / "o.csv")
        out.with_suffix(".prj").unlink()
        back = load_dataset(out)
        assert back.crs is None
        report, _ = run_validation(out)
        assert "No CRS information found" in report["warnings"]

    def test_csv_existing_wkt_column_is_replaced(self, tmp_path):
        gdf = gpd.GeoDataFrame({"WKT": ["junk"], "a": [1]}, geometry=[Point(1, 1)],
                               crs="EPSG:4326")
        notes = []
        back = load_dataset(save_dataset(gdf, tmp_path / "o.csv", notes=notes))
        assert any("'WKT' was dropped" in n for n in notes)
        assert back.geometry.iloc[0].equals(Point(1, 1))

    def test_csv_lonlat_input_still_preferred(self, tmp_path):
        p = tmp_path / "pts.csv"
        p.write_text("name,lon,lat,geometry\na,1,2,POINT (9 9)\n")
        back = load_dataset(p)
        assert back.geometry.iloc[0].equals(Point(1, 2))
        assert back.crs.to_epsg() == 4326

    def test_csv_invalid_wkt_raises(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("WKT,a\nNOT WKT,1\n")
        with pytest.raises(ValueError, match="WKT"):
            load_dataset(p)

    def test_csv_empty_wkt_cell_is_null_geometry(self, tmp_path):
        p = tmp_path / "nulls.csv"
        p.write_text('WKT,a\n"POINT (1 2)",1\n,2\n')
        back = load_dataset(p)
        assert back.geometry.isna().tolist() == [False, True]

    def test_dxf_geometry_only_with_warning(self, tmp_path, polys):
        notes = []
        out = save_dataset(polys, tmp_path / "o.dxf", notes=notes)
        assert any(n.startswith("Warning: DXF output keeps geometry only") and
                   "id, name, val" in n for n in notes)
        assert any("CRS" in n for n in notes)
        back = load_dataset(out)
        assert len(back) == 3
        assert "name" not in back.columns
        assert _same_shapes(back.geometry, polys.geometry, tol=1e-6)

    def test_dxf_geometry_only_input_has_no_attribute_warning(self, tmp_path):
        gdf = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs=None)
        notes = []
        save_dataset(gdf, tmp_path / "o.dxf", notes=notes)
        assert notes == []

    def test_dxf_skips_null_geometries(self, tmp_path):
        gdf = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(0, 0), None])
        notes = []
        back = load_dataset(save_dataset(gdf, tmp_path / "o.dxf", notes=notes))
        assert len(back) == 1
        assert any("null or empty" in n for n in notes)

    def test_dxf_all_null_geometries_raises(self, tmp_path):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[None])
        with pytest.raises(ValueError, match="empty"):
            save_dataset(gdf, tmp_path / "o.dxf")

    def test_fgb_null_geometry_disables_spatial_index(self, tmp_path):
        gdf = gpd.GeoDataFrame({"a": [1, 2, 3]}, geometry=[Point(0, 0), None, Point(1, 1)],
                               crs="EPSG:4326")
        notes = []
        back = load_dataset(save_dataset(gdf, tmp_path / "o.fgb", notes=notes))
        assert back.geometry.isna().sum() == 1
        assert any("spatial index" in n for n in notes)

    @pytest.mark.parametrize("fmt", ["gml", "tab", "csv", "gdb", "kml"])
    def test_null_geometry_rows_survive(self, tmp_path, fmt):
        gdf = gpd.GeoDataFrame({"a": [1, 2, 3]}, geometry=[Point(0, 0), None, Point(1, 1)],
                               crs="EPSG:4326")
        back = load_dataset(save_dataset(gdf, tmp_path / f"o{FORMAT_EXTENSIONS[fmt]}"))
        assert len(back) == 3
        assert int(back.geometry.isna().sum()) == 1

    def test_gdb_mixed_single_and_multi_promoted(self, tmp_path):
        tri = Polygon([(0, 0), (1, 0), (1, 1)])
        gdf = gpd.GeoDataFrame(
            {"a": [1, 2]},
            geometry=[tri, MultiPolygon([tri, Polygon([(5, 5), (6, 5), (6, 6)])])],
            crs="EPSG:4326",
        )
        back = load_dataset(save_dataset(gdf, tmp_path / "o.gdb"))
        assert set(back.geom_type) == {"MultiPolygon"}
        assert _same_shapes(back.geometry, gdf.geometry, tol=1e-9)

    def test_gdb_rejects_mixed_dimensions(self, tmp_path):
        gdf = gpd.GeoDataFrame(
            {"a": [1, 2]},
            geometry=[Point(0, 0), LineString([(0, 0), (1, 1)])],
            crs="EPSG:4326",
        )
        with pytest.raises(ValueError, match="single geometry type"):
            save_dataset(gdf, tmp_path / "o.gdb")

    @pytest.mark.parametrize("fmt", ["fgb", "kml", "csv", "gml", "tab"])
    def test_mixed_geometry_types(self, tmp_path, fmt):
        gdf = gpd.GeoDataFrame(
            {"a": [1, 2]},
            geometry=[LineString([(0, 0), (1, 1)]), Point(3, 3)],
            crs="EPSG:4326",
        )
        back = load_dataset(save_dataset(gdf, tmp_path / f"m{FORMAT_EXTENSIONS[fmt]}"))
        assert sorted(back.geom_type) == ["LineString", "Point"]

    @pytest.mark.parametrize("fmt", NEW_FORMATS)
    def test_overwrite_existing_output(self, tmp_path, polys, fmt):
        target = tmp_path / f"o{FORMAT_EXTENSIONS[fmt]}"
        save_dataset(polys, target)
        out = save_dataset(polys.iloc[:2], target)
        assert len(load_dataset(out)) == 2

    @pytest.mark.parametrize("fmt", NEW_FORMATS)
    def test_explicit_format_fixes_extension(self, tmp_path, polys, fmt):
        out = save_dataset(polys, tmp_path / "result.data", fmt)
        assert out.suffix == FORMAT_EXTENSIONS[fmt]
        assert out.exists()

    @pytest.mark.parametrize("fmt", NEW_FORMATS)
    def test_empty_dataset_rejected(self, tmp_path, fmt):
        empty = gpd.GeoDataFrame({"a": []}, geometry=[], crs="EPSG:4326")
        with pytest.raises(ValueError):
            save_dataset(empty, tmp_path / f"e{FORMAT_EXTENSIONS[fmt]}")

    def test_creates_parent_directories(self, tmp_path, polys):
        out = save_dataset(polys, tmp_path / "a" / "b" / "o.fgb")
        assert out.exists()

    def test_shapefile_zip_path_unchanged(self, tmp_path, polys):
        out = save_dataset(polys, tmp_path / "o.shp")
        assert out.suffix == ".zip"
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
        assert "data.shp" in names and "data.dbf" in names
        assert len(load_dataset(out)) == 3

    def test_notes_none_is_fine(self, tmp_path, polys):
        assert save_dataset(polys, tmp_path / "o.kml", notes=None).exists()


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

def _write_gpx(path, tracks=True, waypoints=True):
    parts = ['<?xml version="1.0"?>',
             '<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">']
    if waypoints:
        parts.append('<wpt lat="10.0" lon="20.0"><name>w1</name></wpt>')
    if tracks:
        parts.append('<trk><name>t1</name><trkseg>'
                     '<trkpt lat="1.0" lon="2.0"/><trkpt lat="1.5" lon="2.5"/>'
                     '<trkpt lat="2.0" lon="3.0"/></trkseg></trk>')
    parts.append("</gpx>")
    path.write_text("\n".join(parts))
    return path


class TestInputs:
    def test_gpx_prefers_tracks(self, tmp_path):
        gdf = load_dataset(_write_gpx(tmp_path / "a.gpx"))
        assert len(gdf) == 1
        assert gdf.geom_type.iloc[0] == "MultiLineString"
        assert gdf.crs.to_epsg() == 4326

    def test_gpx_waypoints_only(self, tmp_path):
        gdf = load_dataset(_write_gpx(tmp_path / "a.gpx", tracks=False))
        assert gdf.geom_type.tolist() == ["Point"]
        assert gdf.geometry.iloc[0].equals(Point(20, 10))

    def test_gpx_explicit_layer(self, tmp_path):
        gdf = load_dataset(_write_gpx(tmp_path / "a.gpx"), layer="track_points")
        assert len(gdf) == 3

    def test_gpx_run_validation(self, tmp_path):
        report, gdf = run_validation(_write_gpx(tmp_path / "a.gpx"))
        assert report["validation"]["loaded_successfully"] is True
        assert report["validation"]["feature_count"] == 1

    def test_unknown_layer_raises_value_error(self, tmp_path, polys):
        out = save_dataset(polys, tmp_path / "o.gdb")
        with pytest.raises(ValueError):
            load_dataset(out, layer="does_not_exist")

    def test_layer_option_for_gpkg(self, tmp_path, polys):
        path = tmp_path / "multi.gpkg"
        polys.to_file(path, layer="one", driver="GPKG")
        polys.iloc[:1].to_file(path, layer="two", driver="GPKG")
        assert len(load_dataset(path, layer="two")) == 1

    def test_kmz_input(self, tmp_path, polys):
        kmz = tmp_path / "o.kmz"
        polys.to_crs(4326).to_file(kmz, driver="LIBKML")
        gdf = load_dataset(kmz)
        assert len(gdf) == 3
        assert gdf.crs.to_epsg() == 4326

    def test_gdb_zip_input(self, tmp_path, polys):
        gdb = save_dataset(polys, tmp_path / "src.gdb")
        archive = shutil.make_archive(str(tmp_path / "packed.gdb"), "zip",
                                      root_dir=tmp_path, base_dir="src.gdb")
        assert archive.endswith(".gdb.zip")
        gdf = load_dataset(archive)
        assert len(gdf) == 3
        assert gdb.exists()

    def test_plain_zip_with_gdb_inside(self, tmp_path, polys):
        save_dataset(polys, tmp_path / "src.gdb")
        archive = shutil.make_archive(str(tmp_path / "bundle"), "zip",
                                      root_dir=tmp_path, base_dir="src.gdb")
        gdf = load_dataset(archive)
        assert len(gdf) == 3

    def test_zip_without_shp_or_gdb_still_errors(self, tmp_path):
        z = tmp_path / "x.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("readme.txt", "hi")
        with pytest.raises(ValueError, match="No .shp"):
            load_dataset(z)

    def test_gdb_multilayer_load_layers(self, tmp_path, polys):
        path = tmp_path / "multi.gdb"
        polys.to_file(path, layer="a", driver="OpenFileGDB")
        polys.iloc[:2].to_file(path, layer="b", driver="OpenFileGDB")
        layers = load_layers(path)
        assert sorted(layers) == ["a", "b"]
        assert len(layers["b"]) == 2

    @pytest.mark.parametrize("fmt", ["fgb", "gml", "tab", "dxf", "gdb"])
    def test_run_validation_on_new_inputs(self, tmp_path, polys, fmt):
        out = save_dataset(polys, tmp_path / f"o{FORMAT_EXTENSIONS[fmt]}")
        report, gdf = run_validation(out)
        assert report["validation"]["loaded_successfully"] is True
        assert report["validation"]["feature_count"] == 3
        assert report["errors"] == []

    def test_corrupt_fgb_reports_error(self, tmp_path):
        bad = tmp_path / "bad.fgb"
        bad.write_bytes(b"not a flatgeobuf")
        report, gdf = run_validation(bad)
        assert report["validation"]["status"] == "error"
        assert gdf.empty

    def test_missing_extended_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_dataset(tmp_path / "nope.fgb")

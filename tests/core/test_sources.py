"""
Tests for geolint.core.sources: credential redaction, PostGIS and OGC
(WFS / OGC API Features) connectors.

OGC tests run against a local http.server (tests/ogc_test_server.py) in a
separate process; no external network is used.

PostGIS integration tests need a live server and are skipped unless
GEOLINT_TEST_PG_URI is set, e.g.
    GEOLINT_TEST_PG_URI=postgresql://postgres:pw@127.0.0.1:54329/geolint_test
The database must have the postgis extension available.
"""

import json
import os
import uuid

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

from geolint.core import sources
from geolint.core.io import resolve_format, save_dataset
from geolint.core.sources import (
    DEFAULT_MAX_FEATURES,
    LOAD_NOTES_ATTR,
    is_ogc_uri,
    is_postgis_uri,
    is_source_uri,
    looks_like_oapif_items,
    maybe_load_source,
    oapif_from_items_url,
    parse_pg_uri,
    redact,
    source_display_name,
    split_table_name,
)
from geolint.core.validation import is_remote, load_dataset, run_validation
from tests.ogc_test_server import start_server

PG_URI = os.environ.get("GEOLINT_TEST_PG_URI")
needs_pg = pytest.mark.skipif(not PG_URI, reason="GEOLINT_TEST_PG_URI not set")


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #

class TestRedact:
    @pytest.mark.parametrize("text,secret", [
        ("postgresql://user:hunter2@db.example.com:5432/gis", "hunter2"),
        ("postgres://me:p%40ss@localhost/db?table=x", "p%40ss"),
        ("postgresql+psycopg2://a:b-c_d@h/db", "b-c_d"),
        ("PG:dbname=gis host=h user=u password=topsecret", "topsecret"),
        ("https://u:tok3n@example.com/wfs", "tok3n"),
        ("WFS:https://api.example.com/wfs?PASSWORD=abc123&x=1", "abc123"),
        ("error at postgresql://u:zzz@h/db: boom", "zzz"),
    ])
    def test_secret_removed(self, text, secret):
        out = redact(text)
        assert secret not in out
        assert "***" in out

    def test_user_and_host_kept(self):
        out = redact("postgresql://alice:pw@db.example.com:5432/gis")
        assert out == "postgresql://alice:***@db.example.com:5432/gis"

    def test_no_credentials_unchanged(self):
        for text in ("postgresql://db/gis", "https://example.com:8080/a/b",
                     "/data/file.gpkg", "plain message"):
            assert redact(text) == text

    def test_none_and_exceptions(self):
        assert redact(None) == ""
        assert "pw" not in redact(ValueError("postgresql://u:pw@h/db failed"))


class TestClassification:
    def test_postgis_uri(self):
        assert is_postgis_uri("postgresql://u@h/db")
        assert is_postgis_uri("postgres://u@h/db")
        assert is_postgis_uri("POSTGRESQL://u@h/db")
        assert is_postgis_uri("postgresql+psycopg2://u@h/db")
        assert not is_postgis_uri("/tmp/postgresql.gpkg")
        assert not is_postgis_uri(None)

    def test_ogc_uri(self):
        assert is_ogc_uri("WFS:https://x/wfs")
        assert is_ogc_uri("oapif:https://x")
        assert not is_ogc_uri("https://x/wfs")
        assert is_source_uri("WFS:https://x") and is_source_uri("postgres://h/db")

    def test_is_remote_covers_sources(self):
        assert is_remote("postgresql://u:p@h/db")
        assert is_remote("WFS:https://x/wfs")
        assert is_remote("OAPIF:https://x")
        assert not is_remote("data/file.fgb")

    @pytest.mark.parametrize("url,expected", [
        ("https://x/collections/roads/items", True),
        ("https://x/ogc/collections/roads/items/?limit=5", True),
        ("http://x/collections/roads/items?f=json", True),
        ("https://x/collections/roads", False),
        ("https://x/collections/roads/items/12", False),
        ("s3://b/collections/roads/items", False),
        ("OAPIF:https://x/collections/roads/items", False),
    ])
    def test_oapif_items_detection(self, url, expected):
        assert looks_like_oapif_items(url) is expected

    def test_oapif_from_items_url(self):
        conn, coll, notes = oapif_from_items_url(
            "https://x.org/api/collections/lakes/items?limit=10&bbox=1,2,3,4")
        assert conn == "OAPIF:https://x.org/api/collections/lakes"
        assert coll == "lakes"
        assert notes and "bbox" in notes[0]
        _, _, notes = oapif_from_items_url("https://x/collections/a/items?f=json&limit=3")
        assert notes == []


class TestPgParsing:
    def test_parse_strips_table_and_sql(self):
        conn, table, sql = parse_pg_uri(
            "postgres://u:p@h:5433/db?table=public.roads&sslmode=disable")
        assert conn == "postgresql://u:p@h:5433/db?sslmode=disable"
        assert table == "public.roads"
        assert sql is None
        _, table, sql = parse_pg_uri("postgresql://h/db?sql=select%201")
        assert table is None and sql == "select 1"

    @pytest.mark.parametrize("name,expected", [
        ("roads", (None, "roads")),
        ("public.roads", ("public", "roads")),
        ('"My Schema"."Odd.Name"', ("My Schema", "Odd.Name")),
        ('"quo""te"', (None, 'quo"te')),
    ])
    def test_split_table_name(self, name, expected):
        assert split_table_name(name) == expected

    @pytest.mark.parametrize("bad", ["", "a.b.c", 'bad"name'])
    def test_split_table_name_invalid(self, bad):
        with pytest.raises(ValueError):
            split_table_name(bad)

    def test_display_names(self):
        uri = "postgresql://u:secret@h/db"
        assert source_display_name(uri, table="s.t") == "s.t"
        assert source_display_name(uri + "?table=x") == "x"
        assert source_display_name(uri, sql="select 1") == "sql-query"
        assert "secret" not in source_display_name(uri)
        assert source_display_name("https://h/collections/lakes/items") == "lakes"
        assert source_display_name("WFS:https://h/wfs", layer="ns:roads") == "ns:roads"

    def test_postgis_needs_table_or_sql(self):
        with pytest.raises(ValueError, match="--table"):
            load_dataset("postgresql://u:p@127.0.0.1:1/db")

    def test_postgis_table_and_sql_exclusive(self):
        with pytest.raises(ValueError, match="not both"):
            load_dataset("postgresql://u:p@127.0.0.1:1/db", table="a", sql="select 1")

    def test_table_on_non_postgis_input_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="postgresql://"):
            maybe_load_source(str(tmp_path / "x.gpkg"), table="a")

    def test_local_path_is_not_a_source(self, tmp_path):
        assert maybe_load_source(str(tmp_path / "x.gpkg")) is None

    def test_missing_extras_message(self, monkeypatch):
        monkeypatch.setattr(sources, "_pg_driver", lambda: None)
        with pytest.raises(ImportError, match=r"geolint\[postgis\]"):
            load_dataset("postgresql://u:p@h/db", table="t")

    def test_write_needs_table(self):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs=4326)
        with pytest.raises(ValueError, match="--output-table"):
            save_dataset(gdf, "postgresql://u:p@127.0.0.1:1/db")

    def test_write_rejects_bad_if_exists(self):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs=4326)
        with pytest.raises(ValueError, match="if_exists"):
            save_dataset(gdf, "postgresql://u:p@127.0.0.1:1/db", table="t",
                         if_exists="truncate")

    def test_unreachable_server_is_redacted(self):
        uri = "postgresql://alice:VerySecret123@127.0.0.1:1/db"
        report, gdf = run_validation(uri, table="roads")
        assert gdf.empty
        assert report["validation"]["status"] == "error"
        dumped = json.dumps(report, default=str)
        assert "VerySecret123" not in dumped
        assert report["file_path"] == "postgresql://alice:***@127.0.0.1:1/db"
        assert report["file_name"] == "roads"
        assert "PostGIS read failed" in report["errors"][0]

    def test_unreachable_server_write_is_redacted(self):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs=4326)
        with pytest.raises(ConnectionError) as info:
            save_dataset(gdf, "postgresql://alice:VerySecret123@127.0.0.1:1/db", table="t")
        assert "VerySecret123" not in str(info.value)


# --------------------------------------------------------------------------- #
# OGC services against a local server
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def ogc_base():
    proc, base = start_server(25)
    try:
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=10)


class TestOgc:
    def test_oapif_requires_layer_when_many(self, ogc_base):
        with pytest.raises(ValueError, match="--source-layer: pts, pts2"):
            load_dataset(f"OAPIF:{ogc_base}")

    def test_oapif_reads_collection(self, ogc_base):
        gdf = load_dataset(f"OAPIF:{ogc_base}", layer="pts")
        assert len(gdf) == 25  # follows 'next' paging links
        assert gdf.crs.to_epsg() == 4326
        assert set(gdf.columns) >= {"name", "val", "geometry"}
        assert LOAD_NOTES_ATTR not in gdf.attrs

    def test_oapif_lowercase_prefix(self, ogc_base):
        assert len(load_dataset(f"oapif:{ogc_base}", layer="pts2")) == 25

    def test_oapif_max_features_cap(self, ogc_base):
        gdf = load_dataset(f"OAPIF:{ogc_base}", layer="pts", max_features=7)
        assert len(gdf) == 7
        assert "Feature cap reached" in gdf.attrs[LOAD_NOTES_ATTR][0]

    def test_oapif_cap_not_hit_no_note(self, ogc_base):
        gdf = load_dataset(f"OAPIF:{ogc_base}", layer="pts", max_features=25)
        assert len(gdf) == 25
        assert LOAD_NOTES_ATTR not in gdf.attrs

    def test_oapif_cap_zero_disables(self, ogc_base):
        assert len(load_dataset(f"OAPIF:{ogc_base}", layer="pts", max_features=0)) == 25

    def test_negative_cap_rejected(self, ogc_base):
        with pytest.raises(ValueError):
            load_dataset(f"OAPIF:{ogc_base}", layer="pts", max_features=-1)

    def test_default_cap_value(self):
        assert DEFAULT_MAX_FEATURES == 100_000

    def test_unknown_layer(self, ogc_base):
        with pytest.raises(ValueError, match="not found"):
            load_dataset(f"OAPIF:{ogc_base}", layer="nope")

    def test_items_url_auto_detected(self, ogc_base):
        gdf = load_dataset(f"{ogc_base}/collections/pts2/items")
        assert len(gdf) == 25
        assert gdf.crs.to_epsg() == 4326

    def test_items_url_ignored_params_noted(self, ogc_base):
        gdf = load_dataset(f"{ogc_base}/collections/pts/items?bbox=0,0,1,1&limit=5",
                           max_features=3)
        notes = gdf.attrs[LOAD_NOTES_ATTR]
        assert any("bbox" in n for n in notes)
        assert any("Feature cap reached" in n for n in notes)

    def test_probe_rejects_non_geojson(self, ogc_base):
        assert sources.probe_geojson(f"{ogc_base}/collections/pts/items") is True
        assert sources.probe_geojson(f"{ogc_base}/not-geojson/collections/x/items") is False
        assert sources.probe_geojson(f"{ogc_base}/missing/collections/x/items") is False

    def test_non_geojson_items_url_falls_back(self, ogc_base):
        # Not OAPIF: handed to the generic remote reader, which fails to parse it.
        assert maybe_load_source(f"{ogc_base}/not-geojson/collections/x/items") is None

    def test_run_validation_oapif(self, ogc_base):
        report, gdf = run_validation(f"OAPIF:{ogc_base}", layer="pts", max_features=10)
        assert report["validation"]["feature_count"] == 10
        assert report["file_name"] == "pts"
        assert any("Feature cap reached" in w for w in report["warnings"])

    def test_wfs_short_typename(self, ogc_base):
        gdf = load_dataset(f"WFS:{ogc_base}/wfs", layer="roads")
        assert len(gdf) == 2
        assert gdf.crs.to_epsg() == 4326
        assert gdf["name"].tolist() == ["a", "b"]
        assert gdf.geometry.iloc[0].equals(LineString([(0, 0), (1, 1)]))

    def test_wfs_single_layer_default(self, ogc_base):
        gdf = load_dataset(f"WFS:{ogc_base}/wfs")
        assert len(gdf) == 2

    def test_wfs_full_typename_and_cap(self, ogc_base):
        gdf = load_dataset(f"WFS:{ogc_base}/wfs", layer="geolint:roads", max_features=1)
        assert len(gdf) == 1
        assert "Feature cap reached" in gdf.attrs[LOAD_NOTES_ATTR][0]

    def test_unreachable_service(self):
        with pytest.raises(ConnectionError):
            load_dataset("OAPIF:http://127.0.0.1:1", layer="x")

    def test_unreachable_service_in_run_validation(self):
        report, gdf = run_validation("WFS:http://user:pw123@127.0.0.1:1/wfs")
        assert gdf.empty
        assert report["validation"]["status"] == "error"
        assert "pw123" not in json.dumps(report, default=str)


# --------------------------------------------------------------------------- #
# PostGIS integration (live server)
# --------------------------------------------------------------------------- #

def _pg_password():
    from sqlalchemy.engine import make_url
    return make_url(parse_pg_uri(PG_URI)[0]).password


@pytest.fixture
def pg_table():
    """Unique table name in a dedicated schema; dropped after the test."""
    sqlalchemy = pytest.importorskip("sqlalchemy")
    schema = "geolint_test"
    name = f"t_{uuid.uuid4().hex[:10]}"
    engine = sources._engine(parse_pg_uri(PG_URI)[0])
    with engine.begin() as conn:
        conn.execute(sqlalchemy.text("CREATE EXTENSION IF NOT EXISTS postgis"))
        conn.execute(sqlalchemy.text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
    try:
        yield schema, name, engine
    finally:
        with engine.begin() as conn:
            conn.execute(sqlalchemy.text(f'DROP TABLE IF EXISTS {schema}."{name}"'))
            conn.execute(sqlalchemy.text(f'DROP TABLE IF EXISTS public."{name}"'))
        engine.dispose()


@pytest.fixture
def polys():
    return gpd.GeoDataFrame(
        {"id": [1, 2], "name": ["a", "b"], "val": [1.5, 2.5]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                  Polygon([(2, 2), (3, 2), (3, 3), (2, 3)])],
        crs="EPSG:3857",
    )


@needs_pg
class TestPostgisIntegration:
    def test_write_then_read_table(self, pg_table, polys):
        schema, name, _ = pg_table
        notes = []
        target = save_dataset(polys, PG_URI, table=f"{schema}.{name}", notes=notes)
        assert f"{schema}.{name}" in target
        secret = _pg_password()
        if secret:
            assert secret not in target and ":***@" in target
        gdf = load_dataset(PG_URI, table=f"{schema}.{name}")
        assert len(gdf) == 2
        assert gdf.crs.to_epsg() == 3857
        assert sorted(gdf["name"]) == ["a", "b"]
        gdf = gdf.sort_values("id").reset_index(drop=True)
        assert all(gdf.geometry.geom_equals(polys.geometry))

    def test_table_in_uri_query(self, pg_table, polys):
        schema, name, _ = pg_table
        save_dataset(polys, f"{PG_URI}?table={schema}.{name}")
        sep = "&" if "?" in PG_URI else "?"
        assert len(load_dataset(f"{PG_URI}{sep}table={schema}.{name}")) == 2

    def test_unqualified_table_uses_search_path(self, pg_table, polys):
        _, name, _ = pg_table
        save_dataset(polys, PG_URI, table=name)
        assert len(load_dataset(PG_URI, table=name)) == 2
        assert len(load_dataset(PG_URI, table=f"public.{name}")) == 2

    def test_geometry_column_detected(self, pg_table):
        sqlalchemy = pytest.importorskip("sqlalchemy")
        schema, name, engine = pg_table
        with engine.begin() as conn:
            conn.execute(sqlalchemy.text(
                f'CREATE TABLE {schema}."{name}" (gid serial primary key, label text, '
                "shape geometry(LineString, 4326))"))
            conn.execute(sqlalchemy.text(
                f'INSERT INTO {schema}."{name}" (label, shape) VALUES '
                "('x', ST_GeomFromText('LINESTRING(0 0, 1 1)', 4326)), "
                "('y', NULL)"))
        gdf = load_dataset(PG_URI, table=f"{schema}.{name}")
        assert gdf.geometry.name == "shape"
        assert gdf.crs.to_epsg() == 4326
        assert len(gdf) == 2
        assert int(gdf.geometry.isna().sum()) == 1

    def test_sql_query(self, pg_table, polys):
        schema, name, _ = pg_table
        save_dataset(polys, PG_URI, table=f"{schema}.{name}")
        gdf = load_dataset(
            PG_URI,
            sql=f"SELECT name, ST_Centroid(geometry) AS c FROM {schema}.\"{name}\" "
                "WHERE name LIKE 'b%';",
        )
        assert gdf.geometry.name == "c"
        assert len(gdf) == 1
        assert gdf.geometry.iloc[0].equals(Point(2.5, 2.5))
        assert gdf.crs.to_epsg() == 3857

    def test_sql_geography_column(self):
        gdf = load_dataset(PG_URI, sql="SELECT 1 AS id, ST_GeogFromText('POINT(1 2)') AS gg")
        assert gdf.geometry.name == "gg"
        assert gdf.geometry.iloc[0].equals(Point(1, 2))
        assert gdf.crs.to_epsg() == 4326

    def test_sql_without_geometry(self):
        with pytest.raises(ValueError, match="no geometry column"):
            load_dataset(PG_URI, sql="SELECT 1 AS x")

    def test_missing_table(self):
        report, gdf = run_validation(PG_URI, table="geolint_test.does_not_exist")
        assert gdf.empty
        assert "No geometry column registered" in report["errors"][0]

    def test_max_features(self, pg_table, polys):
        schema, name, _ = pg_table
        save_dataset(polys, PG_URI, table=f"{schema}.{name}")
        report, gdf = run_validation(PG_URI, table=f"{schema}.{name}", max_features=1)
        assert len(gdf) == 1
        assert any("Feature cap reached" in w for w in report["warnings"])

    def test_if_exists_modes(self, pg_table, polys):
        schema, name, _ = pg_table
        table = f"{schema}.{name}"
        save_dataset(polys, PG_URI, table=table)
        with pytest.raises(ValueError, match="already exists"):
            save_dataset(polys, PG_URI, table=table)
        save_dataset(polys, PG_URI, table=table, if_exists="append")
        assert len(load_dataset(PG_URI, table=table)) == 4
        save_dataset(polys.iloc[:1], PG_URI, table=table, if_exists="replace")
        assert len(load_dataset(PG_URI, table=table)) == 1

    def test_mixed_geometry_and_no_crs(self, pg_table):
        schema, name, _ = pg_table
        gdf = gpd.GeoDataFrame(
            {"a": [1, 2]}, geometry=[Point(0, 0), LineString([(0, 0), (1, 1)])])
        notes = []
        save_dataset(gdf, PG_URI, table=f"{schema}.{name}", notes=notes)
        assert any("no CRS" in n for n in notes)
        back = load_dataset(PG_URI, table=f"{schema}.{name}")
        assert sorted(back.geom_type) == ["LineString", "Point"]

    def test_run_validation_report_has_no_password(self, pg_table, polys):
        schema, name, _ = pg_table
        save_dataset(polys, PG_URI, table=f"{schema}.{name}")
        report, gdf = run_validation(PG_URI, table=f"{schema}.{name}")
        assert report["validation"]["loaded_successfully"] is True
        assert report["file_name"] == f"{schema}.{name}"
        secret = _pg_password()
        if secret:
            assert secret not in json.dumps(report, default=str)

    def test_wrong_password_redacted(self):
        from sqlalchemy.engine import make_url
        url = make_url(parse_pg_uri(PG_URI)[0]).set(password="Definitely-Wrong-77")
        uri = url.render_as_string(hide_password=False)
        report, gdf = run_validation(uri, table="x")
        assert gdf.empty
        dumped = json.dumps(report, default=str)
        assert "Definitely-Wrong-77" not in dumped
        assert report["errors"]

    def test_resolve_format_postgis(self):
        assert resolve_format(PG_URI) == "postgis"

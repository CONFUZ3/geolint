"""
Tests for the safe expression language and contract rules
(cross-field rules, lookups, coded domains, dates, text length).
"""

import json
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from geolint.core.attributes import (
    ExpressionError,
    check_column_extensions,
    check_cross_field_rules,
    evaluate_expression,
    load_lookup_values,
    normalize_value,
    parse_dates,
    parse_expression,
    referenced_columns,
)
from geolint.core.config import load_config
from geolint.core.contracts import check_schema_contract
from geolint.core.findings import collect_findings
from geolint.core.validation import run_validation


def _gdf(data, n=None):
    n = n or len(next(iter(data.values())))
    return gpd.GeoDataFrame(data, geometry=[Point(i, i) for i in range(n)], crs="EPSG:4326")


@pytest.fixture
def roads():
    return _gdf({
        'type': ['road', 'road', 'river', None, 'road'],
        'width': [3.0, 0.0, None, 1.0, None],
        'lanes': ['2', 'x', None, '1', '4'],
        'speed': [50, 30, 0, 80, 120],
    })


def _ev(expr, gdf):
    return evaluate_expression(expr, pd.DataFrame(gdf)).tolist()


# ---------------------------------------------------------------------------
# Expression language
# ---------------------------------------------------------------------------

class TestExpressionEvaluation:
    def test_equality_and_string_literals(self, roads):
        assert _ev("type == 'road'", roads) == [True, True, False, False, True]
        assert _ev('type == "river"', roads) == [False, False, True, False, False]

    def test_comparisons_with_nulls_are_false(self, roads):
        assert _ev("width > 0", roads) == [True, False, False, True, False]
        assert _ev("width <= 0", roads) == [False, True, False, False, False]

    def test_and_or_not(self, roads):
        assert _ev("type == 'road' and width > 0", roads) == [True, False, False, False, False]
        assert _ev("type == 'river' or speed > 100", roads) == [False, False, True, False, True]
        assert _ev("not speed > 60", roads) == [True, True, True, False, False]
        assert _ev("type == 'road' && speed >= 50", roads) == [True, False, False, False, True]
        assert _ev("~(speed < 60) | type is null", roads) == [False, False, False, True, True]

    def test_precedence_and_parentheses(self, roads):
        # and binds tighter than or
        assert _ev("speed > 100 or speed < 40 and type == 'road'", roads) == \
            [False, True, False, False, True]
        assert _ev("(speed > 100 or speed < 40) and type == 'road'", roads) == \
            [False, True, False, False, True]
        assert _ev("speed < 40 or speed > 100 and type == 'river'", roads) == \
            [False, True, True, False, False]
        assert _ev("(speed < 40 or speed > 100) and type == 'river'", roads) == \
            [False, False, True, False, False]

    def test_in_and_not_in(self, roads):
        assert _ev("type in ['road', 'river']", roads) == [True, True, True, False, True]
        assert _ev("type not in ['road']", roads) == [False, False, True, True, False]
        assert _ev("type in ('river', null)", roads) == [False, False, True, True, False]
        assert _ev("speed in [30, 80]", roads) == [False, True, False, True, False]

    def test_is_null_variants(self, roads):
        assert _ev("width is null", roads) == [False, False, True, False, True]
        assert _ev("width is not null", roads) == [True, True, False, True, False]
        assert _ev("width not null", roads) == [True, True, False, True, False]
        assert _ev("width == null", roads) == [False, False, True, False, True]
        assert _ev("width != None", roads) == [True, True, False, True, False]

    def test_arithmetic_between_columns_and_literals(self, roads):
        assert _ev("speed / 10 >= 5", roads) == [True, False, False, True, True]
        assert _ev("speed - width * 10 > 25", roads) == [False, True, False, True, False]
        assert _ev("speed % 20 == 0", roads) == [False, False, True, True, True]
        assert _ev("-speed < -60", roads) == [False, False, False, True, True]

    def test_text_column_coerced_against_numbers(self, roads):
        # 'x' cannot be parsed -> null -> comparison False
        assert _ev("lanes >= 2", roads) == [True, False, False, False, True]
        assert _ev("width * 2 > lanes", roads) == [True, False, False, True, False]

    def test_boolean_column_and_literals(self):
        g = _gdf({'flag': [True, False, None], 'n': [1, 0, 2]})
        assert _ev("flag", g) == [True, False, False]
        assert _ev("flag == true", g) == [True, False, False]
        assert _ev("true", g) == [True, True, True]
        assert _ev("n", g) == [True, False, True]

    def test_backtick_column_names(self):
        g = _gdf({'road type': ['a', 'b'], 'café': [1, 2]})
        assert _ev("`road type` == 'a'", g) == [True, False]
        assert _ev("café > 1", g) == [False, True]

    def test_datetime_column_against_string(self):
        g = _gdf({'d': pd.to_datetime(['2020-01-01', '2024-06-01'])})
        assert _ev("d > '2021-01-01'", g) == [False, True]

    def test_mixed_object_column_does_not_crash(self):
        g = _gdf({'v': pd.Series([1, 'a', None, 3.5], dtype=object)})
        assert _ev("v > 2", g) == [False, False, False, True]

    def test_scientific_and_escaped_strings(self):
        g = _gdf({'s': ["it's", 'b'], 'x': [1e3, 5]})
        assert _ev("s == 'it\\'s'", g) == [True, False]
        assert _ev("x >= 1e3", g) == [True, False]

    def test_empty_frame(self):
        g = gpd.GeoDataFrame({'a': pd.Series([], dtype=float)}, geometry=[], crs="EPSG:4326")
        assert _ev("a > 1", g) == []

    def test_referenced_columns(self):
        node = parse_expression("a > b + 1 and c in [1] or d is null and not e")
        assert referenced_columns(node) == ['a', 'b', 'c', 'd', 'e']


class TestExpressionSafety:
    @pytest.mark.parametrize("expr", [
        "__import__('os').system('x')",
        "__import__('os')",
        "open('/etc/passwd')",
        "width.__class__",
        "lambda: 1",
        "[x for x in width]",
        "width; import os",
        "eval('1')",
        "width[0]",
        "{'a': 1}",
        "width @ 2",
    ])
    def test_rejects_code(self, roads, expr):
        with pytest.raises(ExpressionError):
            evaluate_expression(expr, pd.DataFrame(roads))

    def test_import_payload_never_executes(self, roads, monkeypatch):
        import os
        called = []
        monkeypatch.setattr(os, "system", lambda *a: called.append(a) or 0)
        with pytest.raises(ExpressionError):
            evaluate_expression("__import__('os').system('touch pwned')", pd.DataFrame(roads))
        assert called == []

    def test_dunder_name_is_just_an_unknown_column(self, roads):
        with pytest.raises(ExpressionError, match="unknown column"):
            evaluate_expression("__import__ == 1", pd.DataFrame(roads))

    @pytest.mark.parametrize("expr,match", [
        ("width >", "expected"),
        ("width > 1 2", "unexpected token"),
        ("(width > 1", "expected"),
        ("a < b < c", "chained"),
        ("type in 'road'", "list"),
        ("type in [width]", "literals"),
        ("width is 3", "null"),
        ("", "expected"),
    ])
    def test_syntax_errors(self, roads, expr, match):
        with pytest.raises(ExpressionError, match=match):
            evaluate_expression(expr, pd.DataFrame(roads))

    def test_unknown_column_message_lists_names(self, roads):
        with pytest.raises(ExpressionError) as exc:
            evaluate_expression("wdth > 0", pd.DataFrame(roads))
        assert "'wdth'" in str(exc.value)
        assert "width" in str(exc.value)

    def test_length_and_depth_limits(self, roads):
        with pytest.raises(ExpressionError, match="longer"):
            evaluate_expression("speed > 1 and " * 400 + "speed > 1", pd.DataFrame(roads))
        with pytest.raises(ExpressionError, match="deeply"):
            evaluate_expression("not " * 200 + "speed > 1", pd.DataFrame(roads))
        with pytest.raises(ExpressionError, match="deeply"):
            evaluate_expression("(" * 100 + "speed" + ")" * 100, pd.DataFrame(roads))

    def test_non_string_expression(self, roads):
        with pytest.raises(ExpressionError):
            evaluate_expression(42, pd.DataFrame(roads))


# ---------------------------------------------------------------------------
# Cross-field rules
# ---------------------------------------------------------------------------

class TestCrossFieldRules:
    def test_when_then_violation_count_and_sample(self, roads):
        v = check_cross_field_rules(roads, [
            {'name': 'road_width', 'when': "type == 'road'", 'then': "width > 0"},
        ])
        assert len(v) == 1
        assert v[0]['rule'] == 'rule'
        assert v[0]['column'] == 'road_width'
        assert v[0]['count'] == 2
        assert v[0]['sample'] == [1, 4]
        assert "road_width" in v[0]['message']

    def test_rule_without_when_applies_to_all_rows(self, roads):
        v = check_cross_field_rules(roads, [{'name': 'speed_cap', 'then': "speed <= 100"}])
        assert v[0]['count'] == 1 and v[0]['sample'] == [4]

    def test_passing_rule_yields_nothing(self, roads):
        assert check_cross_field_rules(roads, [{'name': 'ok', 'then': "speed >= 0"}]) == []

    def test_custom_message_and_severity(self, roads):
        v = check_cross_field_rules(roads, [{
            'name': 'r', 'then': "speed < 100", 'message': 'too fast', 'severity': 'Warning'}])
        assert v[0]['message'] == 'too fast (1 rows)'
        assert v[0]['severity'] == 'warning'

    def test_unknown_column_is_contract_error(self, roads):
        v = check_cross_field_rules(roads, [{'name': 'bad', 'when': "kind == 'x'", 'then': "speed > 0"}])
        assert v[0]['severity'] == 'error'
        assert "invalid contract rule 'bad'" in v[0]['message']
        assert "'kind'" in v[0]['message']

    def test_invalid_severity_and_missing_then(self, roads):
        v = check_cross_field_rules(roads, [
            {'name': 'a', 'then': "speed > 0", 'severity': 'fatal'},
            {'name': 'b', 'when': "speed > 0"},
            "not a table",
        ])
        assert len(v) == 3
        assert all(x['severity'] == 'error' for x in v)
        assert "severity" in v[0]['message']
        assert "missing 'then'" in v[1]['message']

    def test_unnamed_rules_get_positional_names(self, roads):
        v = check_cross_field_rules(roads, [{'then': 'speed > 1000'}])
        assert v[0]['column'] == 'rule1'

    def test_null_geometry_and_empty_frame(self):
        g = gpd.GeoDataFrame({'a': [1, None]}, geometry=[None, Point(0, 0)], crs="EPSG:4326")
        v = check_cross_field_rules(g, [{'name': 'r', 'then': 'a is not null'}])
        assert v[0]['sample'] == [1]
        empty = gpd.GeoDataFrame({'a': pd.Series([], dtype=float)}, geometry=[], crs="EPSG:4326")
        assert check_cross_field_rules(empty, [{'name': 'r', 'then': 'a > 0'}]) == []

    def test_findings_use_rule_id_and_per_rule_severity(self, roads, tmp_path):
        path = tmp_path / "roads.geojson"
        roads.to_file(path, driver="GeoJSON")
        cfg = tmp_path / "geolint.toml"
        cfg.write_text(
            "[[contract.rules]]\n"
            "name = \"road_width\"\n"
            "when = \"type == 'road'\"\n"
            "then = \"width > 0\"\n"
            "severity = \"warning\"\n"
            "[[contract.rules]]\n"
            "name = \"speed_cap\"\n"
            "then = \"speed <= 100\"\n",
            encoding="utf-8",
        )
        report, _ = run_validation(path, config=load_config(cfg))
        by_id = {f['check_id']: f for f in report['findings']}
        assert by_id['contract.rule.road_width']['severity'] == 'warning'
        assert by_id['contract.rule.road_width']['count'] == 2
        assert by_id['contract.rule.road_width']['locations'] == [1, 4]
        assert by_id['contract.rule.speed_cap']['severity'] == 'error'

    def test_rule_severity_off_suppresses_finding(self, roads):
        report = {'contract': check_cross_field_rules(
            roads, [{'name': 'r', 'then': 'speed < 100', 'severity': 'off'}])}
        assert [f for f in collect_findings(report) if f['check_id'].startswith('contract.')] == []


# ---------------------------------------------------------------------------
# Lookups and coded domains
# ---------------------------------------------------------------------------

class TestLookupAndDomain:
    def test_csv_lookup_relative_to_base_dir(self, tmp_path):
        (tmp_path / "codes.csv").write_text("code,label\nA1,x\nB2,y\n", encoding="utf-8")
        g = _gdf({'code': ['A1', 'B2', 'Z9', None]})
        v = check_schema_contract(
            g, {'columns': [{'name': 'code', 'lookup': 'codes.csv', 'lookup_column': 'code'}]},
            base_dir=tmp_path)
        assert len(v) == 1
        assert v[0]['rule'] == 'lookup' and v[0]['count'] == 1 and v[0]['sample'] == [2]
        assert v[0]['sample_values'] == ['Z9']

    def test_csv_lookup_defaults_to_first_column(self, tmp_path):
        (tmp_path / "codes.csv").write_text("code\n1\n2\n", encoding="utf-8")
        g = _gdf({'code': [1, 2, 3]})
        v = check_column_extensions(g['code'], 'code', {'lookup': 'codes.csv'}, base_dir=tmp_path)
        assert v[0]['count'] == 1 and v[0]['sample'] == [2]

    def test_numeric_normalisation(self, tmp_path):
        (tmp_path / "codes.json").write_text(json.dumps([1, 2.0, "3"]), encoding="utf-8")
        g = _gdf({'code': [1.0, 2, 3, 4]})
        v = check_column_extensions(g['code'], 'code', {'lookup': 'codes.json'}, base_dir=tmp_path)
        assert v[0]['count'] == 1 and v[0]['sample'] == [3]

    def test_json_lookup_variants(self, tmp_path):
        (tmp_path / "objs.json").write_text(json.dumps([{'code': 'a'}, {'code': 'b'}]), encoding="utf-8")
        (tmp_path / "map.json").write_text(json.dumps({'a': 'Alpha', 'b': 'Beta'}), encoding="utf-8")
        (tmp_path / "wrapped.json").write_text(json.dumps({'code': ['a', 'b']}), encoding="utf-8")
        for name in ('objs.json', 'map.json', 'wrapped.json'):
            assert load_lookup_values(name, 'code', tmp_path) == {'a', 'b'}

    def test_lookup_relative_to_config_file(self, tmp_path):
        sub = tmp_path / "cfg"
        sub.mkdir()
        (sub / "codes.csv").write_text("code\nA\n", encoding="utf-8")
        (sub / "geolint.toml").write_text(
            "[[contract.columns]]\nname = \"code\"\nlookup = \"codes.csv\"\nlookup_column = \"code\"\n",
            encoding="utf-8")
        data = tmp_path / "d.geojson"
        _gdf({'code': ['A', 'B']}).to_file(data, driver="GeoJSON")
        report, _ = run_validation(data, config=load_config(sub / "geolint.toml"))
        ids = [f['check_id'] for f in report['findings']]
        assert 'contract.lookup.code' in ids

    def test_missing_lookup_file_and_column(self, tmp_path):
        (tmp_path / "codes.csv").write_text("other\nA\n", encoding="utf-8")
        g = _gdf({'code': ['A']})
        v = check_column_extensions(g['code'], 'code', {'lookup': 'nope.csv'}, base_dir=tmp_path)
        assert "not found" in v[0]['message'] and v[0]['severity'] == 'error'
        v = check_column_extensions(g['code'], 'code',
                                    {'lookup': 'codes.csv', 'lookup_column': 'code'}, base_dir=tmp_path)
        assert "no column 'code'" in v[0]['message']
        (tmp_path / "codes.xml").write_text("<x/>", encoding="utf-8")
        v = check_column_extensions(g['code'], 'code', {'lookup': 'codes.xml'}, base_dir=tmp_path)
        assert "unsupported" in v[0]['message']

    def test_inline_domain_from_toml(self, tmp_path):
        cfg = tmp_path / "geolint.toml"
        cfg.write_text(
            "[[contract.columns]]\nname = \"landuse\"\n"
            "domain = {1 = \"Residential\", 2 = \"Commercial\"}\n", encoding="utf-8")
        contract = load_config(cfg).contract
        g = _gdf({'landuse': [1, 2, 3, None]})
        v = check_schema_contract(g, contract)
        assert v[0]['rule'] == 'domain' and v[0]['count'] == 1 and v[0]['sample'] == [2]

    def test_domain_as_list_and_strings(self):
        g = _gdf({'c': ['R', 'C', 'X']})
        v = check_column_extensions(g['c'], 'c', {'domain': ['R', 'C']})
        assert v[0]['count'] == 1

    def test_enum_still_works(self):
        g = _gdf({'c': ['a', 'b', 'z']})
        v = check_schema_contract(g, {'columns': [{'name': 'c', 'enum': ['a', 'b']}]})
        assert [x['rule'] for x in v] == ['enum']

    def test_normalize_value(self):
        assert normalize_value(1) == normalize_value(1.0) == normalize_value('1') == '1'
        assert normalize_value(np.int64(7)) == '7'
        assert normalize_value(1.5) == '1.5'
        assert normalize_value(None) is None and normalize_value(float('nan')) is None
        assert normalize_value(True) == 'true'


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

class TestDates:
    def test_date_format_unparseable(self):
        g = _gdf({'d': ['01/02/2020', '2020-01-02', None, '  ', '31/12/1999']})
        v = check_column_extensions(g['d'], 'd', {'date_format': '%d/%m/%Y'})
        assert len(v) == 1
        assert v[0]['rule'] == 'date_format' and v[0]['count'] == 1 and v[0]['sample'] == [1]

    def test_iso_default_and_range(self):
        g = _gdf({'d': ['2020-01-01', '1890-05-05', '2030-01-01T10:00:00', 'nonsense']})
        v = {x['rule']: x for x in check_column_extensions(
            g['d'], 'd', {'min_date': '1900-01-01', 'max_date': '2025-12-31'})}
        assert v['date_format']['sample'] == [3]
        assert v['date_range']['count'] == 2 and v['date_range']['sample'] == [1, 2]

    def test_not_future_with_fixed_now(self):
        g = _gdf({'d': ['2020-01-01', '2099-01-01']})
        v = check_column_extensions(g['d'], 'd', {'not_future': True},
                                    now=pd.Timestamp('2026-01-01'))
        assert v[0]['rule'] == 'not_future' and v[0]['sample'] == [1]

    def test_not_future_uses_clock(self):
        g = _gdf({'d': ['2000-01-01', '2999-01-01']})
        v = check_column_extensions(g['d'], 'd', {'not_future': True})
        assert v[0]['count'] == 1

    def test_datetime_dtype_columns(self):
        g = _gdf({'d': pd.to_datetime(['2020-01-01', '1800-01-01', None])})
        v = check_column_extensions(g['d'], 'd', {'min_date': '1900-01-01', 'date_format': '%Y'})
        assert [x['rule'] for x in v] == ['date_range']
        assert v[0]['sample'] == [1]

    def test_tz_aware_columns_and_strings(self):
        g = _gdf({'d': pd.to_datetime(['2020-01-01T00:00:00+05:00', '2020-01-02T00:00:00+00:00'],
                                      utc=True)})
        v = check_column_extensions(g['d'], 'd', {'max_date': '2020-01-01T12:00:00'})
        assert v[0]['sample'] == [1]
        s = _gdf({'d': ['2020-01-01T00:00:00+05:00', '2020-01-02T00:00:00-03:00']})
        parsed, bad, aware = parse_dates(s['d'])
        assert aware and not bad.any()
        assert parsed.iloc[0] == pd.Timestamp('2019-12-31T19:00:00')

    def test_python_date_objects(self):
        g = _gdf({'d': pd.Series([date(2020, 1, 1), date(1700, 1, 1), None], dtype=object)})
        v = check_column_extensions(g['d'], 'd', {'min_date': date(1800, 1, 1)})
        assert v[0]['sample'] == [1]

    def test_invalid_bound(self):
        g = _gdf({'d': ['2020-01-01']})
        v = check_column_extensions(g['d'], 'd', {'min_date': 'not a date'})
        assert v[0]['rule'] == 'date_range' and v[0]['severity'] == 'error'

    def test_all_null_column(self):
        g = _gdf({'d': [None, None]})
        assert check_column_extensions(g['d'], 'd', {'date_format': '%Y', 'not_future': True}) == []


class TestMaxLength:
    def test_max_length(self):
        g = _gdf({'s': ['abc', 'abcdef', None, 'é' * 5]})
        v = check_column_extensions(g['s'], 's', {'max_length': 4})
        assert v[0]['rule'] == 'max_length' and v[0]['count'] == 2 and v[0]['sample'] == [1, 3]
        assert check_column_extensions(g['s'], 's', {'max_length': 10}) == []

    def test_contract_finding_ids(self):
        g = _gdf({'s': ['abcdef'], 'd': ['bad']})
        report = {'contract': check_schema_contract(g, {'columns': [
            {'name': 's', 'max_length': 2}, {'name': 'd', 'date_format': '%Y'}]})}
        ids = sorted(f['check_id'] for f in collect_findings(report))
        assert ids == ['contract.date_format.d', 'contract.max_length.s']

    def test_missing_column_reports_once(self):
        g = _gdf({'a': [1]})
        v = check_schema_contract(g, {'columns': [{'name': 'zz', 'max_length': 3, 'lookup': 'x.csv'}]})
        assert len(v) == 1 and v[0]['rule'] == 'column'

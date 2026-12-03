"""
Attribute validation and shapefile attribute fidelity.

This module holds the attribute-level features that go beyond the basic
contract checks in :mod:`geolint.core.contracts`:

- A small, safe expression language used by cross-field contract rules
  (``[[contract.rules]]`` with ``when`` / ``then``). Expressions are tokenized
  and parsed into a tiny AST that is evaluated against pandas Series. Nothing is
  ever passed to ``eval``, ``exec`` or ``DataFrame.query``.
- Extended per-column contract rules: external lookup tables, coded value
  domains, date/time validation and text length limits.
- The ``field_length_limits`` and ``text_encoding`` checks that run inside
  ``run_checks`` (attributes group).
- Shapefile encoding inspection (``.cpg`` sidecar and DBF language driver byte)
  and the deterministic 10-character DBF field-name map used when exporting.
"""

import json
import math
import re
import zipfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd

_MAX_SAMPLE = 20

# Shapefile / DBF limits.
DBF_MAX_TEXT_BYTES = 254
DBF_MAX_NUMERIC_DIGITS = 18
DBF_MAX_FIELD_NAME = 10

_VALID_SEVERITIES = {'error', 'warning', 'info', 'off'}


def _violation(rule, column, message, count=0, sample=None, **extra):
    out = {
        'rule': rule,
        'column': column,
        'message': message,
        'count': int(count),
        'sample': [int(i) for i in (sample or [])][:_MAX_SAMPLE],
    }
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def _positions(mask) -> List[int]:
    arr = np.asarray(mask, dtype=bool)
    return [int(i) for i in np.flatnonzero(arr)[:_MAX_SAMPLE]]


def _attr_columns(gdf: gpd.GeoDataFrame) -> list:
    try:
        geom_col = gdf.geometry.name
    except Exception:  # noqa: BLE001 - frames without an active geometry
        geom_col = None
    return [c for c in gdf.columns if c != geom_col]


def _is_text_series(series: pd.Series) -> bool:
    dtype = series.dtype
    return pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


# ---------------------------------------------------------------------------
# Safe expression language
# ---------------------------------------------------------------------------

class ExpressionError(ValueError):
    """Raised for syntax errors, unknown columns or unsupported constructs."""


_MAX_EXPRESSION_LENGTH = 4000
_MAX_DEPTH = 64

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
   |(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
   |(?P<str>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
   |(?P<bq>`[^`]+`)
   |(?P<name>[^\W\d]\w*)
   |(?P<op>==|!=|<>|<=|>=|&&|\|\||[<>=+\-*/%()\[\],&|~!])
    """,
    re.VERBOSE | re.UNICODE,
)

_KEYWORDS = {'and', 'or', 'not', 'in', 'is', 'null', 'none', 'true', 'false'}
_ESCAPES = {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\', "'": "'", '"': '"'}


def _unescape(body: str) -> str:
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == '\\' and i + 1 < len(body):
            nxt = body[i + 1]
            out.append(_ESCAPES.get(nxt, '\\' + nxt))
            i += 2
            continue
        out.append(ch)
        i += 1
    return ''.join(out)


def _tokenize(text: str) -> List[Tuple[str, Any, int]]:
    if not isinstance(text, str):
        raise ExpressionError(f"expression must be a string, got {type(text).__name__}")
    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise ExpressionError(f"expression longer than {_MAX_EXPRESSION_LENGTH} characters")
    tokens = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise ExpressionError(f"unexpected character {text[pos]!r} at position {pos}")
        kind = m.lastgroup
        raw = m.group()
        if kind == 'num':
            value = float(raw) if any(c in raw for c in '.eE') else int(raw)
            tokens.append(('num', value, pos))
        elif kind == 'str':
            tokens.append(('str', _unescape(raw[1:-1]), pos))
        elif kind == 'bq':
            tokens.append(('col', raw[1:-1], pos))
        elif kind == 'name':
            low = raw.lower()
            if low in _KEYWORDS:
                tokens.append(('kw', low, pos))
            else:
                tokens.append(('col', raw, pos))
        elif kind == 'op':
            op = {'&&': '&', '||': '|', '<>': '!=', '=': '==', '!': '~'}.get(raw, raw)
            tokens.append(('op', op, pos))
        pos = m.end()
    tokens.append(('end', None, len(text)))
    return tokens


class _Parser:
    """Recursive-descent parser producing a tuple-based AST."""

    def __init__(self, text: str):
        self.text = text
        self.tokens = _tokenize(text)
        self.i = 0
        self.depth = 0

    # token helpers -------------------------------------------------------
    def _peek(self, offset=0):
        return self.tokens[min(self.i + offset, len(self.tokens) - 1)]

    def _next(self):
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _is(self, kind, value=None, offset=0):
        tok = self._peek(offset)
        return tok[0] == kind and (value is None or tok[1] == value)

    def _expect(self, kind, value=None):
        tok = self._peek()
        if not self._is(kind, value):
            self._fail(f"expected {value or kind}", tok)
        return self._next()

    def _fail(self, message, tok=None):
        tok = tok or self._peek()
        found = 'end of expression' if tok[0] == 'end' else repr(tok[1])
        raise ExpressionError(f"{message} but found {found} at position {tok[2]}")

    def _enter(self):
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise ExpressionError("expression nested too deeply")

    def _leave(self):
        self.depth -= 1

    # grammar -------------------------------------------------------------
    def parse(self):
        node = self._or()
        if not self._is('end'):
            self._fail("unexpected token")
        return node

    def _or(self):
        node = self._and()
        while self._is('kw', 'or') or self._is('op', '|'):
            self._next()
            node = ('or', node, self._and())
        return node

    def _and(self):
        node = self._not()
        while self._is('kw', 'and') or self._is('op', '&'):
            self._next()
            node = ('and', node, self._not())
        return node

    def _not(self):
        if self._is('kw', 'not') or self._is('op', '~'):
            # 'not in' is handled by the comparison rule, never here.
            self._next()
            self._enter()
            try:
                return ('not', self._not())
            finally:
                self._leave()
        return self._comparison()

    def _comparison(self):
        left = self._additive()
        tok = self._peek()
        if tok[0] == 'op' and tok[1] in ('==', '!=', '<', '<=', '>', '>='):
            self._next()
            right = self._additive()
            if self._peek()[0] == 'op' and self._peek()[1] in ('==', '!=', '<', '<=', '>', '>='):
                self._fail("chained comparisons are not supported; use 'and'")
            return ('cmp', tok[1], left, right)
        if self._is('kw', 'in'):
            self._next()
            return ('in', left, self._list(), False)
        if self._is('kw', 'not') and self._is('kw', 'in', offset=1):
            self._next()
            self._next()
            return ('in', left, self._list(), True)
        if self._is('kw', 'is'):
            self._next()
            negate = False
            if self._is('kw', 'not'):
                self._next()
                negate = True
            if not (self._is('kw', 'null') or self._is('kw', 'none')):
                self._fail("expected 'null' after 'is'")
            self._next()
            return ('isnull', left, negate)
        if self._is('kw', 'not') and (self._is('kw', 'null', offset=1) or self._is('kw', 'none', offset=1)):
            self._next()
            self._next()
            return ('isnull', left, True)
        return left

    def _list(self):
        opener = self._peek()
        if not (self._is('op', '[') or self._is('op', '(')):
            self._fail("expected a list like [1, 2] after 'in'")
        self._next()
        closer = ']' if opener[1] == '[' else ')'
        values = []
        if not self._is('op', closer):
            while True:
                values.append(self._literal_value())
                if self._is('op', ','):
                    self._next()
                    if self._is('op', closer):
                        break
                    continue
                break
        self._expect('op', closer)
        return ('list', values)

    def _literal_value(self):
        negative = False
        if self._is('op', '-'):
            self._next()
            negative = True
        tok = self._peek()
        if tok[0] == 'num':
            self._next()
            return -tok[1] if negative else tok[1]
        if negative:
            self._fail("expected a number after '-'")
        if tok[0] == 'str':
            self._next()
            return tok[1]
        if tok[0] == 'kw' and tok[1] in ('true', 'false'):
            self._next()
            return tok[1] == 'true'
        if tok[0] == 'kw' and tok[1] in ('null', 'none'):
            self._next()
            return None
        self._fail("list items must be literals (numbers, strings, true/false/null)")

    def _additive(self):
        node = self._multiplicative()
        while self._is('op', '+') or self._is('op', '-'):
            op = self._next()[1]
            node = ('arith', op, node, self._multiplicative())
        return node

    def _multiplicative(self):
        node = self._unary()
        while self._is('op', '*') or self._is('op', '/') or self._is('op', '%'):
            op = self._next()[1]
            node = ('arith', op, node, self._unary())
        return node

    def _unary(self):
        if self._is('op', '-') or self._is('op', '+'):
            op = self._next()[1]
            self._enter()
            try:
                operand = self._unary()
            finally:
                self._leave()
            return ('neg', operand) if op == '-' else operand
        return self._primary()

    def _primary(self):
        tok = self._peek()
        kind, value = tok[0], tok[1]
        if kind == 'num' or kind == 'str':
            self._next()
            return ('lit', value)
        if kind == 'kw' and value in ('true', 'false'):
            self._next()
            return ('lit', value == 'true')
        if kind == 'kw' and value in ('null', 'none'):
            self._next()
            return ('lit', None)
        if kind == 'col':
            self._next()
            if self._is('op', '('):
                self._fail(f"function calls are not allowed ('{value}(...)')")
            return ('col', value)
        if kind == 'op' and value == '(':
            self._next()
            self._enter()
            try:
                node = self._or()
            finally:
                self._leave()
            self._expect('op', ')')
            return node
        self._fail("expected a column, literal or '('")


def parse_expression(text: str):
    """
    Parse a rule expression into an AST (nested tuples).

    Supported: comparisons (== != < <= > >=), ``and`` / ``or`` / ``not``
    (also ``&``, ``|``, ``~``), ``in [...]`` / ``not in [...]``,
    ``is null`` / ``is not null`` / ``not null``, arithmetic (+ - * / %)
    between columns and literals, parentheses, string / number /
    true / false / null literals, and backtick-quoted column names.

    Raises:
        ExpressionError: on any syntax error or unsupported construct.
    """
    return _Parser(text).parse()


def referenced_columns(node) -> List[str]:
    """Return the column names referenced by a parsed expression (in order)."""
    out: List[str] = []

    def walk(n):
        tag = n[0]
        if tag == 'col':
            if n[1] not in out:
                out.append(n[1])
        elif tag in ('and', 'or'):
            walk(n[1])
            walk(n[2])
        elif tag in ('cmp', 'arith'):
            walk(n[2])
            walk(n[3])
        elif tag in ('not', 'neg'):
            walk(n[1])
        elif tag in ('in', 'isnull'):
            walk(n[1])

    walk(node)
    return out


def _coerce_numeric(value):
    if isinstance(value, pd.Series):
        if pd.api.types.is_bool_dtype(value.dtype):
            return value
        if _is_text_series(value):
            return pd.to_numeric(value, errors='coerce')
        return value
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return np.nan
    return value


def _is_numeric_operand(value) -> bool:
    if isinstance(value, pd.Series):
        return (pd.api.types.is_numeric_dtype(value.dtype)
                and not pd.api.types.is_bool_dtype(value.dtype))
    return _is_number(value)


def _is_text_operand(value) -> bool:
    if isinstance(value, pd.Series):
        return _is_text_series(value)
    return isinstance(value, str)


def _align_types(a, b):
    """Coerce a text operand to numeric when the other operand is numeric."""
    if _is_numeric_operand(a) and _is_text_operand(b) and isinstance(b, pd.Series):
        return a, _coerce_numeric(b)
    if _is_numeric_operand(b) and _is_text_operand(a) and isinstance(a, pd.Series):
        return _coerce_numeric(a), b
    return a, b


def _scalar_null(value) -> bool:
    if isinstance(value, pd.Series):
        return False
    try:
        return value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _broadcast(value, index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value
    return pd.Series([value] * len(index), index=index, dtype=object)


_CMP_FUNCS: Dict[str, Callable] = {
    '==': lambda a, b: a == b,
    '!=': lambda a, b: a != b,
    '<': lambda a, b: a < b,
    '<=': lambda a, b: a <= b,
    '>': lambda a, b: a > b,
    '>=': lambda a, b: a >= b,
}

_ARITH_FUNCS: Dict[str, Callable] = {
    '+': lambda a, b: a + b,
    '-': lambda a, b: a - b,
    '*': lambda a, b: a * b,
    '/': lambda a, b: a / b,
    '%': lambda a, b: a % b,
}


def _elementwise(func, a, b, index, default):
    a_s = _broadcast(a, index).to_numpy(dtype=object)
    b_s = _broadcast(b, index).to_numpy(dtype=object)
    out = []
    for x, y in zip(a_s, b_s):
        if _scalar_null(x) or _scalar_null(y):
            out.append(default)
            continue
        try:
            out.append(func(x, y))
        except Exception:  # noqa: BLE001 - incomparable values count as default
            out.append(default)
    return pd.Series(out, index=index, dtype=object)


def _compare(op, a, b, index):
    func = _CMP_FUNCS[op]
    # Comparisons against a null literal behave like 'is null' / 'is not null'.
    if _scalar_null(a) or _scalar_null(b):
        other = b if _scalar_null(a) else a
        if op in ('==', '!='):
            isna = other.isna() if isinstance(other, pd.Series) else pd.Series(
                _scalar_null(other), index=index)
            return isna if op == '==' else ~isna
        return pd.Series(False, index=index)
    a, b = _align_types(a, b)
    if not isinstance(a, pd.Series) and not isinstance(b, pd.Series):
        try:
            return pd.Series(bool(func(a, b)), index=index)
        except Exception:  # noqa: BLE001
            return pd.Series(False, index=index)
    try:
        result = func(a, b)
    except (TypeError, ValueError):
        result = _elementwise(func, a, b, index, False)
    return result


def _arith(op, a, b, index):
    func = _ARITH_FUNCS[op]
    if _scalar_null(a) or _scalar_null(b):
        return pd.Series(np.nan, index=index)
    a, b = _align_types(a, b)
    if not isinstance(a, pd.Series) and not isinstance(b, pd.Series):
        try:
            return func(a, b)
        except Exception:  # noqa: BLE001
            return np.nan
    try:
        with np.errstate(all='ignore'):
            return func(a, b)
    except (TypeError, ValueError, ZeroDivisionError):
        try:
            with np.errstate(all='ignore'):
                return func(_coerce_numeric(a), _coerce_numeric(b))
        except Exception:  # noqa: BLE001
            return _elementwise(func, a, b, index, np.nan)


def as_mask(value, index) -> pd.Series:
    """Convert an evaluated expression into a plain boolean Series (null -> False)."""
    if not isinstance(value, pd.Series):
        return pd.Series(False if _scalar_null(value) else bool(value), index=index, dtype=bool)
    if pd.api.types.is_bool_dtype(value.dtype):
        return value.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(value.dtype):
        return (value.notna() & (value.fillna(0) != 0)).astype(bool)
    vals = value.to_numpy(dtype=object)
    out = np.zeros(len(vals), dtype=bool)
    for i, v in enumerate(vals):
        if not _scalar_null(v):
            try:
                out[i] = bool(v)
            except Exception:  # noqa: BLE001
                out[i] = False
    return pd.Series(out, index=value.index, dtype=bool)


def _eval(node, df: pd.DataFrame):
    tag = node[0]
    index = df.index
    if tag == 'lit':
        return node[1]
    if tag == 'col':
        return df[node[1]]
    if tag == 'and':
        return as_mask(_eval(node[1], df), index) & as_mask(_eval(node[2], df), index)
    if tag == 'or':
        return as_mask(_eval(node[1], df), index) | as_mask(_eval(node[2], df), index)
    if tag == 'not':
        return ~as_mask(_eval(node[1], df), index)
    if tag == 'cmp':
        return _compare(node[1], _eval(node[2], df), _eval(node[3], df), index)
    if tag == 'arith':
        return _arith(node[1], _eval(node[2], df), _eval(node[3], df), index)
    if tag == 'neg':
        operand = _eval(node[1], df)
        if _scalar_null(operand):
            return None
        try:
            return -operand
        except TypeError:
            return -_coerce_numeric(operand)
    if tag == 'isnull':
        operand = _eval(node[1], df)
        if isinstance(operand, pd.Series):
            mask = operand.isna()
        else:
            mask = pd.Series(_scalar_null(operand), index=index)
        return ~mask if node[2] else mask
    if tag == 'in':
        operand = _eval(node[1], df)
        values = list(node[2][1])
        if isinstance(operand, pd.Series):
            non_null = [v for v in values if v is not None]
            if (non_null and all(_is_number(v) for v in non_null)
                    and _is_text_series(operand)):
                operand = _coerce_numeric(operand)
            mask = operand.isin(non_null)
            if any(v is None for v in values):
                mask = mask | operand.isna()
            if node[3]:
                mask = ~mask
            return mask
        hit = operand in values if not _scalar_null(operand) else (None in values)
        return pd.Series((not hit) if node[3] else hit, index=index)
    raise ExpressionError(f"unsupported expression node '{tag}'")  # pragma: no cover


def evaluate_expression(expression, df: pd.DataFrame) -> pd.Series:
    """
    Parse and evaluate ``expression`` against ``df``; return a boolean mask.

    Null handling follows pandas: ordering comparisons against null are False,
    ``!=`` against null is True. Use ``is null`` / ``is not null`` to be
    explicit. Text columns compared with numbers are coerced to numbers
    (unparseable values become null).

    Raises:
        ExpressionError: on syntax errors or references to unknown columns.
    """
    node = expression if isinstance(expression, tuple) else parse_expression(expression)
    missing = [c for c in referenced_columns(node) if c not in df.columns]
    if missing:
        available = ', '.join(str(c) for c in df.columns[:30])
        raise ExpressionError(
            f"unknown column(s) {', '.join(repr(m) for m in missing)} "
            f"(available: {available})"
        )
    return as_mask(_eval(node, df), df.index)


# ---------------------------------------------------------------------------
# Cross-field contract rules
# ---------------------------------------------------------------------------

def check_cross_field_rules(gdf: gpd.GeoDataFrame, rules) -> List[Dict]:
    """
    Evaluate ``[[contract.rules]]`` entries.

    Each rule has ``name``, optional ``when`` (rows the rule applies to; all
    rows when omitted), ``then`` (must hold for those rows), optional
    ``message`` and ``severity``. A violation dict uses ``rule='rule'`` and
    ``column=<rule name>`` so the finding id is ``contract.rule.<name>``.
    """
    violations: List[Dict] = []
    if not rules:
        return violations
    if isinstance(rules, dict):
        rules = [rules]
    df = pd.DataFrame(gdf)
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict):
            violations.append(_violation(
                'rule', f'rule{i + 1}', f"contract rule #{i + 1} must be a table", 1,
                severity='error'))
            continue
        name = str(rule.get('name') or f'rule{i + 1}')
        severity = rule.get('severity')
        if severity is not None:
            severity = str(severity).lower()
            if severity not in _VALID_SEVERITIES:
                violations.append(_violation(
                    'rule', name,
                    f"invalid contract rule '{name}': severity '{rule.get('severity')}' "
                    f"is not one of {sorted(_VALID_SEVERITIES)}", 1, severity='error'))
                continue
        when = rule.get('when')
        then = rule.get('then')
        if not then:
            violations.append(_violation(
                'rule', name, f"invalid contract rule '{name}': missing 'then' expression", 1,
                severity='error'))
            continue
        try:
            applies = (evaluate_expression(when, df) if when not in (None, '')
                       else pd.Series(True, index=df.index))
            holds = evaluate_expression(then, df)
        except ExpressionError as e:
            violations.append(_violation(
                'rule', name, f"invalid contract rule '{name}': {e}", 1, severity='error'))
            continue
        bad = (applies & ~holds).to_numpy(dtype=bool)
        n = int(bad.sum())
        if n == 0:
            continue
        condition = f"when {when}: {then}" if when else then
        if rule.get('message'):
            message = f"{rule['message']} ({n} rows)"
        else:
            message = f"{n} rows violate rule '{name}' ({condition})"
        violations.append(_violation('rule', name, message, n, _positions(bad), severity=severity))
    return violations


# ---------------------------------------------------------------------------
# Extended per-column rules: lookup, domain, dates, max_length
# ---------------------------------------------------------------------------

def normalize_value(value) -> Optional[str]:
    """Normalize a scalar to a comparison key (1, 1.0 and '1' all map to '1')."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return None
        if float(value).is_integer() and abs(value) < 1e16:
            return str(int(value))
        return repr(float(value))
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _not_in_allowed(series: pd.Series, allowed_keys: set) -> np.ndarray:
    """Boolean array: non-null values whose normalized key is not allowed."""
    non_null = series.notna().to_numpy()
    if not non_null.any():
        return np.zeros(len(series), dtype=bool)
    values = series.to_numpy(dtype=object)
    uniques = pd.unique(values[non_null])
    bad_values = {u for u in uniques if normalize_value(u) not in allowed_keys}
    if not bad_values:
        return np.zeros(len(series), dtype=bool)
    return series.isin(list(bad_values)).to_numpy(dtype=bool) & non_null


def _sample_values(series: pd.Series, mask: np.ndarray, limit=5) -> List[str]:
    vals = []
    for v in series.to_numpy(dtype=object)[mask]:
        s = str(v)
        if s not in vals:
            vals.append(s)
        if len(vals) >= limit:
            break
    return vals


def _resolve_path(path, base_dir) -> Path:
    p = Path(str(path)).expanduser()
    if not p.is_absolute():
        p = Path(base_dir or '.') / p
    return p


def load_lookup_values(path, lookup_column: Optional[str] = None, base_dir=None) -> set:
    """
    Load the allowed values of an external lookup table.

    Supports CSV / TSV / TXT (``lookup_column`` or the first column) and JSON
    (a list of values, a list of objects keyed by ``lookup_column``, or an
    object whose keys are the allowed values). Paths are resolved relative to
    ``base_dir`` (the config file's directory).

    Raises:
        ValueError: when the file is missing, unreadable or lacks the column.
    """
    p = _resolve_path(path, base_dir)
    if not p.exists():
        raise ValueError(f"lookup file not found: {p}")
    suffix = p.suffix.lower()
    raw: List[Any]
    if suffix == '.json':
        try:
            with open(p, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"could not read lookup file {p}: {e}") from e
        if isinstance(data, dict):
            if lookup_column and isinstance(data.get(lookup_column), list):
                data = data[lookup_column]
            else:
                raw = list(data.keys())
                return {k for k in (normalize_value(v) for v in raw) if k is not None}
        if not isinstance(data, list):
            raise ValueError(f"lookup file {p} must contain a JSON list or object")
        raw = []
        for item in data:
            if isinstance(item, dict):
                key = lookup_column or (next(iter(item)) if item else None)
                if key is None or key not in item:
                    raise ValueError(f"lookup file {p}: object without key '{lookup_column}'")
                raw.append(item[key])
            else:
                raw.append(item)
    elif suffix in ('.csv', '.tsv', '.txt'):
        try:
            table = pd.read_csv(p, dtype=str, keep_default_na=False,
                                sep='\t' if suffix == '.tsv' else ',')
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"could not read lookup file {p}: {e}") from e
        if table.columns.empty:
            raise ValueError(f"lookup file {p} has no columns")
        column = lookup_column or table.columns[0]
        if column not in table.columns:
            raise ValueError(
                f"lookup file {p} has no column '{column}' "
                f"(columns: {', '.join(map(str, table.columns))})"
            )
        raw = [v for v in table[column].tolist() if v != '']
    else:
        raise ValueError(f"unsupported lookup file type '{suffix}' (use .csv, .tsv, .txt or .json)")
    return {k for k in (normalize_value(v) for v in raw) if k is not None}


def _to_naive_utc(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is not None:
        return ts.tz_convert('UTC').tz_localize(None)
    return ts


def parse_dates(series: pd.Series, date_format: Optional[str] = None
                ) -> Tuple[pd.Series, np.ndarray, bool]:
    """
    Parse a column into naive timestamps.

    Returns:
        (parsed, unparseable_mask, tz_aware). ``parsed`` is a datetime64 Series
        (timezone-aware inputs converted to naive UTC). ``unparseable_mask``
        marks non-null, non-blank values that could not be parsed. Without a
        ``date_format`` strings must be ISO 8601.
    """
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        aware = getattr(series.dtype, 'tz', None) is not None
        parsed = series.dt.tz_convert('UTC').dt.tz_localize(None) if aware else series
        return parsed, np.zeros(len(series), dtype=bool), aware

    values = series.to_numpy(dtype=object)
    present = np.array([
        not _scalar_null(v) and not (isinstance(v, str) and v.strip() == '')
        for v in values
    ], dtype=bool)
    parsed = pd.Series(pd.NaT, index=series.index, dtype='datetime64[us]')
    if not present.any():
        return parsed, np.zeros(len(series), dtype=bool), False

    aware = False
    obj_vals = []
    for v in values[present]:
        if isinstance(v, (datetime, date, pd.Timestamp, np.datetime64)):
            obj_vals.append(pd.Timestamp(v))
        else:
            obj_vals.append(str(v))
    sub = pd.Series(obj_vals, index=series.index[present], dtype=object)
    is_text = sub.map(lambda v: isinstance(v, str)).to_numpy(dtype=bool)
    result = pd.Series(pd.NaT, index=sub.index, dtype=object)
    if is_text.any():
        texts = sub[is_text]
        fmt = date_format or 'ISO8601'
        try:
            conv = pd.to_datetime(texts, format=fmt, errors='coerce')
        except (ValueError, TypeError):
            # Mixed offsets: normalise everything to UTC.
            conv = pd.to_datetime(texts, format=fmt, errors='coerce', utc=True)
        if getattr(conv.dtype, 'tz', None) is not None:
            aware = True
            conv = conv.dt.tz_convert('UTC').dt.tz_localize(None)
        result[is_text] = conv.to_numpy(dtype=object)
    if (~is_text).any():
        stamps = [_to_naive_utc(t) for t in sub[~is_text]]
        aware = aware or any(t.tzinfo is not None for t in sub[~is_text])
        result[~is_text] = stamps
    result = pd.to_datetime(result, errors='coerce')
    parsed.iloc[np.flatnonzero(present)] = result.to_numpy()
    unparseable = present & parsed.isna().to_numpy()
    return parsed, unparseable, aware


def _bound(value, name) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"invalid {name} '{value}': {e}") from e
    if pd.isna(ts):
        raise ValueError(f"invalid {name} '{value}'")
    return _to_naive_utc(ts)


def check_column_extensions(series: pd.Series, column: str, spec: Dict, *,
                            base_dir=None, now: Optional[pd.Timestamp] = None) -> List[Dict]:
    """
    Run the extended per-column contract rules on one column.

    Rules: ``lookup`` (+ ``lookup_column``), ``domain``, ``date_format``,
    ``min_date``, ``max_date``, ``not_future``, ``max_length``.
    """
    out: List[Dict] = []

    if spec.get('lookup'):
        try:
            allowed = load_lookup_values(spec['lookup'], spec.get('lookup_column'), base_dir)
        except ValueError as e:
            out.append(_violation('lookup', column, f"lookup for '{column}': {e}", 1,
                                  severity='error'))
        else:
            bad = _not_in_allowed(series, allowed)
            n = int(bad.sum())
            if n:
                out.append(_violation(
                    'lookup', column,
                    f"{n} values in '{column}' not found in lookup {Path(str(spec['lookup'])).name}",
                    n, _positions(bad), sample_values=_sample_values(series, bad)))

    domain = spec.get('domain')
    if domain is not None:
        keys = domain.keys() if isinstance(domain, dict) else domain
        allowed = {k for k in (normalize_value(v) for v in keys) if k is not None}
        bad = _not_in_allowed(series, allowed)
        n = int(bad.sum())
        if n:
            out.append(_violation(
                'domain', column, f"{n} values in '{column}' are not valid domain codes",
                n, _positions(bad), sample_values=_sample_values(series, bad)))

    date_keys = ('date_format', 'min_date', 'max_date', 'not_future')
    if any(spec.get(k) not in (None, False) for k in date_keys):
        fmt = spec.get('date_format')
        parsed, unparseable, aware = parse_dates(series, fmt)
        n = int(unparseable.sum())
        if n:
            what = f"format '{fmt}'" if fmt else 'ISO 8601'
            out.append(_violation(
                'date_format', column,
                f"{n} values in '{column}' could not be parsed as dates ({what})",
                n, _positions(unparseable), sample_values=_sample_values(series, unparseable)))
        try:
            lo = _bound(spec['min_date'], 'min_date') if spec.get('min_date') is not None else None
            hi = _bound(spec['max_date'], 'max_date') if spec.get('max_date') is not None else None
        except ValueError as e:
            out.append(_violation('date_range', column, f"date rule for '{column}': {e}", 1,
                                  severity='error'))
            lo = hi = None
        else:
            if lo is not None or hi is not None:
                mask = pd.Series(False, index=series.index)
                if lo is not None:
                    mask = mask | (parsed < lo)
                if hi is not None:
                    mask = mask | (parsed > hi)
                bad = mask.fillna(False).to_numpy(dtype=bool)
                n = int(bad.sum())
                if n:
                    out.append(_violation(
                        'date_range', column,
                        f"{n} dates in '{column}' outside [{spec.get('min_date')}, {spec.get('max_date')}]",
                        n, _positions(bad), sample_values=_sample_values(series, bad)))
        if spec.get('not_future'):
            if now is None:
                now = (pd.Timestamp.now(tz='UTC').tz_localize(None) if aware
                       else pd.Timestamp.now())
            bad = (parsed > now).fillna(False).to_numpy(dtype=bool)
            n = int(bad.sum())
            if n:
                out.append(_violation(
                    'not_future', column, f"{n} dates in '{column}' are in the future",
                    n, _positions(bad), sample_values=_sample_values(series, bad)))

    if spec.get('max_length') is not None:
        limit = int(spec['max_length'])
        mask = series.notna().to_numpy()
        lengths = np.zeros(len(series), dtype=np.int64)
        if mask.any():
            lengths[mask] = series[mask].astype(str).str.len().to_numpy(dtype=np.int64)
        bad = mask & (lengths > limit)
        n = int(bad.sum())
        if n:
            out.append(_violation(
                'max_length', column,
                f"{n} values in '{column}' longer than {limit} characters (max {int(lengths.max())})",
                n, _positions(bad)))

    return out


# ---------------------------------------------------------------------------
# run_checks: field_length_limits
# ---------------------------------------------------------------------------

def _text_byte_lengths(series: pd.Series, floor: int = 0) -> np.ndarray:
    """
    UTF-8 byte length of each string value (0 for non-strings).

    Values with at most ``floor // 4`` characters cannot exceed ``floor``
    bytes, so only longer ones are encoded (keeps large frames fast).
    """
    try:
        chars = series.astype(object).str.len()
    except AttributeError:
        return np.zeros(len(series), dtype=np.int64)
    chars = chars.fillna(0).to_numpy(dtype=np.int64)
    out = chars.copy()
    candidates = np.flatnonzero(chars > floor // 4)
    if len(candidates):
        vals = series.to_numpy(dtype=object)
        for i in candidates:
            v = vals[i]
            if isinstance(v, str) and not v.isascii():
                out[i] = len(v.encode('utf-8'))
    return out


def _integer_digits_exceed(series: pd.Series, digits: int) -> np.ndarray:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return np.zeros(len(series), dtype=bool)
    if pd.api.types.is_integer_dtype(dtype):
        arr = series.to_numpy(dtype=object, na_value=None) if series.hasnans else series.to_numpy()
        if arr.dtype == object:
            return np.array([v is not None and abs(int(v)) >= 10 ** digits for v in arr], dtype=bool)
        limit = 10 ** digits
        if arr.dtype.kind == 'u':
            return arr >= np.uint64(limit)
        return (arr >= limit) | (arr <= -limit)
    if pd.api.types.is_float_dtype(dtype):
        arr = series.to_numpy(dtype=float, na_value=np.nan)
        with np.errstate(invalid='ignore'):
            return np.isfinite(arr) & (np.abs(arr) >= float(10 ** digits))
    return np.zeros(len(series), dtype=bool)


def check_field_length_limits(gdf: gpd.GeoDataFrame, *, max_text_bytes: int = DBF_MAX_TEXT_BYTES,
                              max_numeric_digits: int = DBF_MAX_NUMERIC_DIGITS) -> dict:
    """
    Flag values that cannot be stored faithfully in a shapefile DBF.

    Returns:
        - text_too_long: column -> count of strings longer than 254 UTF-8 bytes
        - numeric_overflow: column -> count of numbers with more than 18 integer
          digits (DBF numeric width)
        - violation_count, sample_indices, max_text_bytes, max_numeric_digits
    """
    result = {
        'text_too_long': {},
        'numeric_overflow': {},
        'violation_count': 0,
        'sample_indices': [],
        'max_text_bytes': int(max_text_bytes),
        'max_numeric_digits': int(max_numeric_digits),
    }
    if gdf.empty:
        return result
    any_bad = np.zeros(len(gdf), dtype=bool)
    total = 0
    for col in _attr_columns(gdf):
        series = gdf[col]
        if _is_text_series(series):
            bad = _text_byte_lengths(series, floor=max_text_bytes) > max_text_bytes
            n = int(bad.sum())
            if n:
                result['text_too_long'][str(col)] = n
        elif pd.api.types.is_numeric_dtype(series.dtype):
            bad = _integer_digits_exceed(series, max_numeric_digits)
            n = int(bad.sum())
            if n:
                result['numeric_overflow'][str(col)] = n
        else:
            continue
        total += n
        any_bad |= bad
    result['violation_count'] = total
    result['sample_indices'] = _positions(any_bad)
    return result


# ---------------------------------------------------------------------------
# run_checks: text_encoding (mojibake detection)
# ---------------------------------------------------------------------------

def _continuation_chars() -> str:
    chars = set()
    for b in range(0x80, 0xC0):
        chars.add(chr(b))
        try:
            chars.add(bytes([b]).decode('cp1252'))
        except UnicodeDecodeError:
            pass
    return ''.join(sorted(chars))


_CONT_CHARS = _continuation_chars()
_CONT_CLASS = '[' + re.escape(_CONT_CHARS) + ']'
_LEAD_RE = re.compile('[Â-ô]')
_MOJIBAKE_PREFILTER = '[Â-ô]' + _CONT_CLASS
_REVERSE_CP1252 = {}
for _b in range(0x80, 0x100):
    try:
        _REVERSE_CP1252[bytes([_b]).decode('cp1252')] = _b
    except UnicodeDecodeError:
        pass
    _REVERSE_CP1252.setdefault(chr(_b), _b)


def _char_byte(ch: str) -> Optional[int]:
    return _REVERSE_CP1252.get(ch)


def is_mojibake(text: str) -> bool:
    """
    True when ``text`` contains UTF-8 bytes that were decoded as cp1252/Latin-1.

    Each candidate lead character (U+00C2..U+00F4) is mapped back to its byte
    together with the expected number of continuation characters; the sequence
    is mojibake when those bytes form valid UTF-8 (e.g. 'Ã©' -> 'é',
    'â€™' -> a right single quote).
    """
    if not isinstance(text, str) or text.isascii():
        return False
    for m in _LEAD_RE.finditer(text):
        lead = ord(m.group())
        need = 1 if lead <= 0xDF else (2 if lead <= 0xEF else 3)
        seq = text[m.start(): m.start() + 1 + need]
        if len(seq) != need + 1:
            continue
        raw = [_char_byte(c) for c in seq]
        if any(b is None for b in raw):
            continue
        try:
            bytes(raw).decode('utf-8')
        except UnicodeDecodeError:
            continue
        return True
    return False


def check_text_encoding(gdf: gpd.GeoDataFrame) -> dict:
    """
    Detect mojibake and replacement characters in text columns.

    Returns:
        - columns: column -> {mojibake_count, replacement_char_count, sample_values}
        - mojibake_count, replacement_char_count: totals over all columns
        - affected_count: values with either problem
        - non_ascii_value_count: text values containing non-ASCII characters
        - sample_indices: positions of affected rows
        - source_encoding: added by ``run_validation`` for shapefile sources
    """
    result = {
        'columns': {},
        'mojibake_count': 0,
        'replacement_char_count': 0,
        'affected_count': 0,
        'non_ascii_value_count': 0,
        'sample_indices': [],
    }
    if gdf.empty:
        return result
    any_bad = np.zeros(len(gdf), dtype=bool)
    for col in _attr_columns(gdf):
        series = gdf[col]
        if not _is_text_series(series):
            continue
        if pd.api.types.is_object_dtype(series.dtype):
            text = series.where(series.map(lambda v: isinstance(v, str)), None)
        else:
            text = series
        try:
            text = text.astype(object)
            strs = text.str
        except AttributeError:
            continue
        non_ascii = strs.contains(r'[^\x00-\x7f]', regex=True, na=False).to_numpy(dtype=bool)
        result['non_ascii_value_count'] += int(non_ascii.sum())
        if not non_ascii.any():
            continue
        candidates = non_ascii & strs.contains(_MOJIBAKE_PREFILTER, regex=True, na=False).to_numpy(dtype=bool)
        moji = np.zeros(len(series), dtype=bool)
        vals = text.to_numpy(dtype=object)
        for i in np.flatnonzero(candidates):
            moji[i] = is_mojibake(vals[i])
        repl = strs.contains('�', regex=False, na=False).to_numpy(dtype=bool)
        bad = moji | repl
        if bad.any():
            result['columns'][str(col)] = {
                'mojibake_count': int(moji.sum()),
                'replacement_char_count': int(repl.sum()),
                'sample_values': _sample_values(text, bad, limit=3),
            }
            result['mojibake_count'] += int(moji.sum())
            result['replacement_char_count'] += int(repl.sum())
            result['affected_count'] += int(bad.sum())
            any_bad |= bad
    result['sample_indices'] = _positions(any_bad)
    return result


# ---------------------------------------------------------------------------
# Shapefile encoding inspection
# ---------------------------------------------------------------------------

# DBF language driver ids (header byte 29) -> code page. Only the common ones.
_LDID_CODEPAGES = {
    0x01: 'CP437', 0x02: 'CP850', 0x03: 'CP1252', 0x04: 'MacRoman',
    0x08: 'CP865', 0x09: 'CP437', 0x0A: 'CP850', 0x0B: 'CP437', 0x0D: 'CP437',
    0x0E: 'CP850', 0x0F: 'CP437', 0x10: 'CP850', 0x11: 'CP437', 0x12: 'CP850',
    0x13: 'CP932', 0x14: 'CP850', 0x15: 'CP437', 0x16: 'CP850', 0x17: 'CP865',
    0x18: 'CP437', 0x19: 'CP437', 0x1A: 'CP850', 0x1B: 'CP437', 0x1C: 'CP863',
    0x1D: 'CP850', 0x1F: 'CP852', 0x22: 'CP852', 0x23: 'CP852', 0x24: 'CP860',
    0x25: 'CP850', 0x26: 'CP866', 0x37: 'CP850', 0x40: 'CP852', 0x4D: 'CP936',
    0x4E: 'CP949', 0x4F: 'CP950', 0x50: 'CP874', 0x57: 'ISO-8859-1',
    0x58: 'CP1252', 0x59: 'CP1252', 0x64: 'CP852', 0x65: 'CP866', 0x66: 'CP865',
    0x67: 'CP861', 0x6A: 'CP737', 0x6B: 'CP857', 0x78: 'CP950', 0x79: 'CP949',
    0x7A: 'CP936', 0x7B: 'CP932', 0x7C: 'CP874', 0x7D: 'CP1255', 0x7E: 'CP1256',
    0x87: 'CP852', 0x88: 'CP857', 0xC8: 'CP1250', 0xC9: 'CP1251', 0xCA: 'CP1254',
    0xCB: 'CP1253', 0xCC: 'CP1257',
}

# GDAL's assumption when a shapefile declares neither a .cpg nor an LDID.
GDAL_DEFAULT_SHAPEFILE_ENCODING = 'ISO-8859-1'


def _decode_cpg(raw: bytes) -> Optional[str]:
    text = raw.decode('ascii', errors='replace').strip()
    return text or None


def _pick_shp(names: Iterable[str]) -> Optional[str]:
    names = list(names)
    top = [n for n in names if n.lower().endswith('.shp') and '/' not in n.strip('/')]
    anywhere = [n for n in names if n.lower().endswith('.shp')]
    chosen = top or anywhere
    return chosen[0] if chosen else None


def _sidecar(names: Iterable[str], shp_name: str, ext: str) -> Optional[str]:
    stem = shp_name[:-4]
    lookup = {n.lower(): n for n in names}
    return lookup.get((stem + ext).lower())


def shapefile_encoding_info(path, override: Optional[str] = None) -> Dict:
    """
    Inspect a shapefile's declared text encoding.

    Works on a ``.shp`` path (sidecars read from disk) or a ``.zip`` bundle
    (read in place, nothing extracted).

    Returns:
        Dict with ``cpg_present``, ``cpg_encoding``, ``dbf_language_driver``
        (int or None), ``dbf_language_driver_hex``, ``ldid_encoding``,
        ``effective_encoding``, ``encoding_source`` (one of 'override', 'cpg',
        'ldid', 'gdal_default') and ``override``.
    """
    path = Path(path)
    info: Dict[str, Any] = {
        'format': 'shapefile',
        'cpg_present': False,
        'cpg_encoding': None,
        'dbf_language_driver': None,
        'dbf_language_driver_hex': None,
        'ldid_encoding': None,
        'override': override,
    }
    cpg_raw = None
    dbf_head = None
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path, 'r') as zf:
            names = zf.namelist()
            shp = _pick_shp(names)
            if shp is None:
                raise ValueError("No .shp file found in zip archive")
            cpg_name = _sidecar(names, shp, '.cpg')
            dbf_name = _sidecar(names, shp, '.dbf')
            if cpg_name:
                cpg_raw = zf.read(cpg_name)
            if dbf_name:
                with zf.open(dbf_name) as fh:
                    dbf_head = fh.read(32)
    else:
        siblings = [p.name for p in path.parent.iterdir()] if path.parent.exists() else []
        cpg_name = _sidecar(siblings, path.name, '.cpg')
        dbf_name = _sidecar(siblings, path.name, '.dbf')
        if cpg_name:
            cpg_raw = (path.parent / cpg_name).read_bytes()
        if dbf_name:
            with open(path.parent / dbf_name, 'rb') as fh:
                dbf_head = fh.read(32)

    if cpg_raw is not None:
        info['cpg_present'] = True
        info['cpg_encoding'] = _decode_cpg(cpg_raw)
    if dbf_head is not None and len(dbf_head) >= 30:
        ldid = dbf_head[29]
        info['dbf_language_driver'] = int(ldid)
        info['dbf_language_driver_hex'] = f"0x{ldid:02X}"
        info['ldid_encoding'] = _LDID_CODEPAGES.get(ldid) if ldid else None

    if override:
        info['effective_encoding'], info['encoding_source'] = override, 'override'
    elif info['cpg_encoding']:
        info['effective_encoding'], info['encoding_source'] = info['cpg_encoding'], 'cpg'
    elif info['ldid_encoding']:
        info['effective_encoding'], info['encoding_source'] = info['ldid_encoding'], 'ldid'
    else:
        info['effective_encoding'] = GDAL_DEFAULT_SHAPEFILE_ENCODING
        info['encoding_source'] = 'gdal_default'
    return info


def _is_shapefile_path(path) -> bool:
    return Path(str(path)).suffix.lower() in ('.shp', '.zip')


def detect_encoding(path, override: Optional[str] = None) -> Dict:
    """
    Describe the text encoding of a dataset for ``geolint info``.

    Shapefiles are inspected via :func:`shapefile_encoding_info`. Formats that
    mandate UTF-8 (GeoPackage, GeoJSON, Parquet, FlatGeobuf) report that;
    other local files fall back to what GDAL reports.
    """
    raw = str(path)
    if raw.startswith(('s3://', 'gs://', 'http://', 'https://', '/vsi')):
        return {'effective_encoding': None, 'encoding_source': 'unknown (remote)',
                'override': override}
    p = Path(raw)
    suffix = p.suffix.lower()
    if _is_shapefile_path(p):
        try:
            return shapefile_encoding_info(p, override=override)
        except Exception as e:  # noqa: BLE001
            return {'effective_encoding': override, 'encoding_source': 'unknown',
                    'error': str(e), 'override': override}
    if suffix in ('.gpkg', '.geojson', '.json', '.parquet', '.fgb', '.geojsonl'):
        return {'format': suffix.lstrip('.'), 'effective_encoding': 'UTF-8',
                'encoding_source': 'format', 'override': override}
    if suffix == '.csv':
        return {'format': 'csv', 'effective_encoding': 'UTF-8',
                'encoding_source': 'assumed', 'override': override}
    try:
        import pyogrio
        enc = pyogrio.read_info(p).get('encoding')
    except Exception:  # noqa: BLE001
        enc = None
    return {'format': suffix.lstrip('.'), 'effective_encoding': override or enc,
            'encoding_source': 'override' if override else ('gdal' if enc else 'unknown'),
            'override': override}


def annotate_source_encoding(report: Dict, path, override: Optional[str] = None) -> None:
    """
    Attach shapefile encoding info to ``checks.attributes.text_encoding``.

    No-op for non-shapefile sources or when the check did not run.
    """
    if not _is_shapefile_path(path):
        return
    node = (report.get('checks', {}) or {}).get('attributes', {}) or {}
    te = node.get('text_encoding')
    if not isinstance(te, dict) or 'error' in te:
        return
    try:
        info = shapefile_encoding_info(path, override=override)
    except Exception as e:  # noqa: BLE001
        te['source_encoding'] = {'error': str(e)}
        return
    te['source_encoding'] = info
    if te.get('mojibake_count') and info.get('effective_encoding', '').upper() != 'UTF-8':
        te['suggestion'] = "text looks double-decoded; try reading with --encoding UTF-8"


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------

def add_attribute_findings(attr: Dict, add: Callable) -> None:
    """Emit findings for the checks in this module (called by collect_findings)."""
    fl = attr.get('field_length_limits') if isinstance(attr, dict) else None
    if isinstance(fl, dict) and not fl.get('error'):
        parts = [f"{c}: {n} text >{fl.get('max_text_bytes', DBF_MAX_TEXT_BYTES)} bytes"
                 for c, n in (fl.get('text_too_long') or {}).items()]
        parts += [f"{c}: {n} numbers >{fl.get('max_numeric_digits', DBF_MAX_NUMERIC_DIGITS)} digits"
                  for c, n in (fl.get('numeric_overflow') or {}).items()]
        add('field_length_limits',
            f"{fl.get('violation_count', 0)} values exceed shapefile DBF limits ({'; '.join(parts)})",
            fl.get('violation_count', 0), locations=fl.get('sample_indices'))

    te = attr.get('text_encoding') if isinstance(attr, dict) else None
    if isinstance(te, dict) and not te.get('error'):
        cols = ', '.join(sorted((te.get('columns') or {}).keys()))
        add('text_encoding',
            f"{te.get('affected_count', 0)} text values look mis-encoded "
            f"({te.get('mojibake_count', 0)} mojibake, "
            f"{te.get('replacement_char_count', 0)} replacement chars) in: {cols}",
            te.get('affected_count', 0), locations=te.get('sample_indices'))
        src = te.get('source_encoding') or {}
        if (src.get('format') == 'shapefile' and not src.get('cpg_present')
                and not src.get('override') and te.get('non_ascii_value_count', 0)):
            add('text_encoding',
                "shapefile has no .cpg file and contains non-ASCII text; encoding assumed "
                f"{src.get('effective_encoding')} (DBF language driver "
                f"{src.get('dbf_language_driver_hex') or 'unset'})",
                1, fingerprint='text_encoding.cpg_missing')


# ---------------------------------------------------------------------------
# Shapefile export: DBF field name map
# ---------------------------------------------------------------------------

def _truncate_bytes(name: str, limit: int) -> str:
    if limit <= 0:
        return ''
    out = ''
    used = 0
    for ch in name:
        size = len(ch.encode('utf-8'))
        if used + size > limit:
            break
        out += ch
        used += size
    return out


def shapefile_field_map(columns: Iterable, max_len: int = DBF_MAX_FIELD_NAME) -> Dict[str, str]:
    """
    Map attribute column names to unique DBF field names (at most 10 bytes).

    Deterministic: names that already fit and are unique (case-insensitively,
    as DBF is) are kept; the remaining names, in column order, are truncated
    and de-duplicated with ``_1``, ``_2``, ... suffixes.

    Returns:
        Ordered dict of original name -> DBF name for every column.
    """
    names = [str(c) for c in columns]
    used = set()
    result: Dict[str, str] = {}

    def fits(n):
        return n != '' and len(n.encode('utf-8')) <= max_len

    for n in names:
        if n in result:
            continue
        if fits(n) and n.lower() not in used:
            result[n] = n
            used.add(n.lower())
    for n in names:
        if n in result:
            continue
        base = _truncate_bytes(n, max_len) or 'field'
        candidate = base
        i = 1
        while candidate.lower() in used:
            suffix = f"_{i}"
            candidate = _truncate_bytes(base, max_len - len(suffix)) + suffix
            i += 1
        result[n] = candidate
        used.add(candidate.lower())
    return {n: result[n] for n in names}

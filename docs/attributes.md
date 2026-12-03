# Attribute validation and shapefile attribute fidelity

GeoLint validates attribute values as well as geometry. This page covers:

- cross-field conditional rules in the data contract (`[[contract.rules]]`)
- lookup tables, coded value domains, date/time rules and text length rules
  on contract columns
- the `field_length_limits` and `text_encoding` checks
- the `--encoding` option and shapefile encoding inspection
- shapefile export fidelity in `geolint fix` (UTF-8 `.cpg` and a field-name map)

All contract rules live in `geolint.toml` (see `examples/geolint.toml`).

## Cross-field rules

```toml
[[contract.rules]]
name = "road_width"
when = "type == 'road'"          # optional: rows the rule applies to
then = "width > 0"               # required: must hold for those rows
message = "roads must have a positive width"   # optional
severity = "warning"             # optional: error | warning | info | off
```

A rule without `when` applies to every row. Each violated rule produces one
finding with the id `contract.rule.<name>`, the number of violating rows and up
to 20 sample row positions (used by `--error-layer` and SARIF output). Without a
`severity`, rules use the severity of the `contract` check (`error` by default).

### Expression syntax

Expressions look like `pandas.DataFrame.query` strings but are parsed by
GeoLint's own small parser and evaluated on columns directly. They are never
passed to `eval`, `exec` or `DataFrame.query`, so a config file cannot run code.

| Construct | Examples |
| --- | --- |
| Comparison | `width > 0`, `type == 'road'`, `a != b`, `x <= 10` |
| Boolean logic | `a > 0 and b > 0`, `a or b`, `not flag` (also `&`, `\|`, `~`) |
| Membership | `type in ['road', 'track']`, `code not in [1, 2]` |
| Null tests | `width is null`, `width is not null`, `width not null` |
| Arithmetic | `width * 2 > lanes`, `(a + b) / 2 >= c`, `n % 2 == 0`, `-x < 0` |
| Literals | `3`, `2.5`, `1e3`, `'text'`, `"text"`, `true`, `false`, `null` |
| Column names | `width`, or `` `road type` `` for names with spaces |

Operator precedence, from loosest to tightest: `or`, `and`, `not`, comparisons
(and `in` / `is null`), `+ -`, `* / %`, unary minus. Use parentheses to group.
Chained comparisons such as `0 < x < 5` are rejected; write `x > 0 and x < 5`.

Semantics:

- Null values follow pandas: `<`, `>`, `<=`, `>=` and `==` against a null are
  false, `!=` is true. Write `is null` / `is not null` to be explicit.
  `x == null` and `x != null` are treated as `x is null` / `x is not null`.
- A text column compared with, or combined arithmetically with, a number is
  converted to numbers first. Values that do not parse become null.
- A bare column used as a condition is true when the value is truthy and not
  null (for example a boolean `is_bridge` column).

Errors are reported as error-severity contract findings on the rule
(`contract.rule.<name>`), for example:

```
invalid contract rule 'road_width': unknown column(s) 'wdth' (available: type, width, ...)
invalid contract rule 'evil': unexpected character '.' at position 16 ...
```

Function calls, attribute access (`.`), indexing, comprehensions and every
other Python construct are rejected at parse time.

## Column rules

These keys extend `[[contract.columns]]` entries alongside the existing
`not_null`, `unique`, `min`, `max`, `enum` and `regex`. Each produces findings
with the id `contract.<rule>.<column>` and sample row positions.

| Key | Finding rule | Meaning |
| --- | --- | --- |
| `lookup`, `lookup_column` | `lookup` | value must appear in an external table |
| `domain` | `domain` | value must be one of the table's keys |
| `date_format` | `date_format` | strftime format; unparseable values are violations |
| `min_date`, `max_date` | `date_range` | inclusive bounds |
| `not_future = true` | `not_future` | dates later than now are violations |
| `max_length` | `max_length` | maximum text length in characters |

### Lookup tables

```toml
[[contract.columns]]
name = "road_class"
lookup = "codes/road_classes.csv"   # relative to the config file
lookup_column = "code"              # default: first column
```

Supported files: `.csv`, `.tsv`, `.txt` (read with `lookup_column` or the first
column) and `.json` (a list of values, a list of objects keyed by
`lookup_column`, an object holding a `lookup_column` list, or an object whose
keys are the codes). Relative paths resolve against the directory of the config
file (or the working directory when no config file is in use). A missing file
or column is reported as an error-severity `contract.lookup.<column>` finding.

Values are compared after normalization, so `1`, `1.0` and `"1"` match each
other. Null values are skipped (use `not_null` to require a value).

### Coded value domains

```toml
[[contract.columns]]
name = "landuse"
domain = {1 = "Residential", 2 = "Commercial"}
```

The keys are the valid codes and the labels document them. TOML keys are
strings, and numeric columns are normalized before comparison, so the example
above accepts the integers 1 and 2. A plain list (`domain = ["R", "C"]`) also
works. `enum` keeps its existing behaviour (exact `isin` comparison).

### Dates

```toml
[[contract.columns]]
name = "survey_date"
date_format = "%d/%m/%Y"   # optional; without it strings must be ISO 8601
min_date = 1990-01-01      # TOML date or a string
max_date = "2030-12-31"
not_future = true
```

Works for text columns and for datetime columns (where `date_format` is not
needed). Empty or blank strings count as nulls. Timezone-aware values are
converted to UTC before comparison; mixed UTC offsets in text are supported.
Any of these keys turns on the parse check, so unparseable values are always
reported as `contract.date_format.<column>`.

### Text length

`max_length = 80` limits the number of characters. The shapefile DBF limit is in
bytes and is covered by the `field_length_limits` check below.

## Checks in `run_checks` (attributes group)

| Check id | Default severity | What it flags |
| --- | --- | --- |
| `field_length_limits` | warning | text values longer than 254 UTF-8 bytes; numbers with more than 18 integer digits (DBF numeric width) |
| `text_encoding` | warning | mojibake and U+FFFD replacement characters in text columns; shapefiles without a `.cpg` that contain non-ASCII text |

Both are counted per column in the report under
`checks.attributes.field_length_limits` and `checks.attributes.text_encoding`.
Change their severities in `[severity]` like any other check.

### Mojibake detection

A value is flagged when it contains a character sequence that is valid UTF-8
once mapped back to cp1252 / Latin-1 bytes, the signature of UTF-8 text decoded
with the wrong code page: `Ã©` (é), `â€™` (right quote), `Â°` (degree sign),
`Ã¼` (ü) and so on. Correct accented text such as `café`, `São Paulo` or
`Ærøskøbing` is not flagged. Values containing U+FFFD are counted separately as
`replacement_char_count`.

### Shapefile encoding

For `.shp` and zipped shapefile inputs, `text_encoding.source_encoding`
records:

- `cpg_present` / `cpg_encoding`: the `.cpg` sidecar, if any
- `dbf_language_driver` / `dbf_language_driver_hex` / `ldid_encoding`: byte 29
  of the DBF header and the code page it denotes
- `effective_encoding` and `encoding_source` (`override`, `cpg`, `ldid` or
  `gdal_default`, which is ISO-8859-1)

When a shapefile has no `.cpg`, contains non-ASCII text and no `--encoding`
override was given, a second `text_encoding` finding (fingerprint
`text_encoding.cpg_missing`) is raised. When mojibake is found and the
effective encoding is not UTF-8, the report suggests `--encoding UTF-8`.

## `--encoding ENC`

`geolint validate`, `geolint fix` and `geolint info` accept `--encoding ENC`,
which is passed to pyogrio when reading shapefiles (`.shp` or `.zip`). It is
ignored for formats that define their own encoding (GeoPackage, GeoJSON,
Parquet). Typical use:

```bash
geolint info parcels.zip                    # shows Encoding: ISO-8859-1 (source: gdal_default)
geolint validate parcels.zip                # text_encoding finding: mojibake detected
geolint validate parcels.zip --encoding UTF-8
geolint fix parcels.zip -o parcels_fixed.zip --encoding UTF-8   # rewrites with a UTF-8 .cpg
```

`geolint info` prints the detected encoding, and for shapefiles the `.cpg`
value and the DBF language driver byte. `--json` output carries the same data
under `encoding`. Python callers can use
`load_dataset(path, encoding=...)` and `run_validation(path, encoding=...)`.

## Shapefile export fidelity

When `geolint fix` (or `save_dataset`) writes the `shp` format:

- text is written as UTF-8 and a `data.cpg` containing `UTF-8` is always
  included in the zip;
- attribute names are mapped to DBF names of at most 10 bytes. Names that
  already fit are kept. The rest, in column order, are truncated and made
  unique (case-insensitively) with `_1`, `_2`, ... suffixes, so the result is
  deterministic: `population_2020, population_2021` become
  `population, populati_1`;
- when any name changes, `data_fieldmap.json` (`field_map` for every column and
  `renamed_fields` for the changed ones) is added to the zip.

The `fix` JSON report includes a `shapefile_export` section with `encoding`,
`field_map`, `renamed_fields` and `fieldmap_file`. Human output lists each
renamed field:

```
Shapefile encoding: UTF-8 (.cpg written)
Field names changed for the 10-character DBF limit:
  population_2020 -> population
  population_2021 -> populati_1
  (map saved as data_fieldmap.json inside the zip)
```

`save_dataset(..., export_info={})` fills the passed dict with the same
information; its return value (the written path) is unchanged.

## Limitations

- The expression language has no functions (no string matching, date math or
  geometry predicates). Use `regex` column rules for pattern checks.
- Date parsing without `date_format` accepts ISO 8601 only.
- `numeric_overflow` looks at integer digits only. Floats keep at most 17
  significant digits, so fractional precision loss in DBF is not reported.
- The DBF language driver table covers the common code pages; unknown bytes are
  reported raw with `ldid_encoding = null`.

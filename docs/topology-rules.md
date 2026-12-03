# Topology rules and line network analysis

GeoLint can assert spatial relationships between layers (topology rules) and
analyse the connectivity of line networks. Rules can be given as CLI flags or
declared once in `geolint.toml`, and every violation becomes a severity-tagged
finding that can gate CI.

## Rules

| Rule | Layers | Passes when |
| --- | --- | --- |
| `must_not_intersect` | A, B | No feature of A intersects (or touches) a feature of B. With `A:A`, no two distinct features of A intersect. |
| `must_be_inside` | A, B (polygons) | Every feature of A (point, line or polygon) lies in the interior of a single polygon of B, with no contact with its boundary. |
| `boundary_must_be_covered_by` | A (polygons), B | Every polygon boundary of A is covered by the lines of B or the boundaries of B's polygons. |
| `point_covered_by_line` | A (points), B (lines) | Every point of A lies on a line of B. A MultiPoint fails when any of its points is off the lines. |
| `endpoint_covered_by` | A (lines), B (points) | Every endpoint of every line part in A is covered by a point of B. A closed ring contributes its single start/end vertex. |
| `must_not_self_overlap` | A (lines) | No line runs back over itself: no two segments of the same feature (including different parts of a MultiLineString) share a collinear stretch. Crossing at a point is allowed. |
| `must_be_single_part` | A | No feature is a Multi* geometry or geometry collection with more than one member. |

### Tolerance

Tolerances are in the units of the layers' (aligned) CRS. In every rule a
larger tolerance makes the rule more forgiving:

- `must_not_intersect`: intersections whose extent (the longer side of their
  bounding box) is at most the tolerance are ignored.
- `must_be_inside`: B polygons are grown by the tolerance before the test.
- `boundary_must_be_covered_by`: B linework is buffered by the tolerance.
- `point_covered_by_line`, `endpoint_covered_by`: a point within the tolerance
  distance counts as covered. With tolerance 0 the test is exact, so points
  produced by interpolation can fail on floating point noise; use a small
  tolerance for such data.
- `must_not_self_overlap`: features whose overlapping length is at most the
  tolerance are ignored.
- `must_be_single_part`: not used.

For "no shared area" between polygons (boundary contact allowed), use the
existing `--must-not-overlap` instead of `must_not_intersect`.

## Command line

The rule flags on `geolint validate` take `A:B` pairs and are repeatable. Layer
names are GeoPackage layer names, or file stems for `--against` inputs. Any rule
flag switches `validate` to multi-layer mode.

```bash
geolint validate roads.geojson --against buildings.geojson --against nodes.geojson \
  --must-not-intersect roads:buildings \
  --endpoint-covered-by roads:nodes \
  --rule-tolerance 0.5 \
  --error-layer violations.geojson --strict

geolint validate city.gpkg --must-be-inside hydrants:parcels \
  --boundary-must-be-covered-by parcels:streets \
  --point-covered-by-line stops:bus_routes

geolint validate roads.geojson --must-not-intersect roads:roads   # one layer
```

| Flag | Rule |
| --- | --- |
| `--must-not-intersect A:B` | `must_not_intersect` |
| `--must-be-inside A:B` | `must_be_inside` |
| `--boundary-must-be-covered-by A:B` | `boundary_must_be_covered_by` |
| `--point-covered-by-line A:B` | `point_covered_by_line` |
| `--endpoint-covered-by A:B` | `endpoint_covered_by` |
| `--rule-tolerance T` | Tolerance for all rule flags in this run (default 0) |

The single-layer rules `must_not_self_overlap` and `must_be_single_part` are
available through `geolint.toml` and the Python API.

Multi-layer output lists one line per rule, followed by the findings. With
`--json`, results are under `inter_layer.checks.<rule name>` (one list entry
per declared rule) and findings under `findings` / `findings_summary`.

`--error-layer PATH` in multi-layer mode writes a GeoJSON file with one feature
per violation geometry (the intersection, the part outside the container, the
uncovered boundary, the offending points or the overlapping linework). Each
feature has `rule`, `layer_a`, `layer_b`, `a_index`, `b_index` and `severity`
properties. At most 500 violation geometries are kept per rule.

`--baseline` also applies to rule findings in multi-layer mode.

### Exit codes

Exit-code gating follows the single-file policy: without a config file and
without `--strict` the command exits 0 even when rules are violated. With a
config file (auto-discovered or `--config`), error-severity findings exit 1;
with `--strict`, warnings do too. A rule flag that names a layer that was not
loaded produces an error finding saying the rule could not run.

## Config as code

Declare rules in `geolint.toml` with `[[topology_rules]]` tables:

```toml
[[topology_rules]]
rule = "must_not_intersect"
a = "roads"
b = "buildings"
tolerance = 0.5
severity = "warning"      # optional; overrides [severity] for this rule

[[topology_rules]]
rule = "endpoint_covered_by"
a = "pipes"
b = "valves"

[[topology_rules]]
rule = "must_be_single_part"   # single-layer rules take only `a`
a = "parcels"
```

Keys: `rule` (required, one of the rule names above), `a` (required), `b`
(required for cross-layer rules, ignored for single-layer ones), `tolerance`
(number >= 0, default 0), `severity` (`error`, `warning`, `info` or `off`). An
unknown rule name, missing layer key or invalid value is rejected when the
config loads, with a message such as
`topology_rules[0]: unknown rule 'must_sparkle' (expected one of: ...)`.

Config rules run in multi-layer mode. `geolint validate` switches to that mode
on its own when at least one configured rule names only layers that are present
in the input (GeoPackage layers, file stems, `--against` stems, or `--layer`
selections). A configured rule whose layer is not loaded is reported as skipped
and does not produce a finding, so one project config can serve runs over
different subsets of layers.

Severities can also be set per check id in the `[severity]` table:

```toml
[severity]
"rule.must_not_intersect" = "warning"
"rule.must_be_single_part" = "off"
```

### Check ids

| Check id | Default severity |
| --- | --- |
| `rule.must_not_intersect` | error |
| `rule.must_be_inside` | error |
| `rule.boundary_must_be_covered_by` | error |
| `rule.point_covered_by_line` | error |
| `rule.endpoint_covered_by` | error |
| `rule.must_not_self_overlap` | error |
| `rule.must_be_single_part` | error |
| `network_disconnected` | warning |
| `network_direction` | info |

Rule finding fingerprints are `rule.<name>.<A>:<B>` (or `rule.<name>.<A>` for
single-layer rules), so a baseline suppresses a rule per layer pair.

## Line network analysis

For layers that are predominantly lines (at least half of the usable
geometries), `geolint validate` also builds a node graph from the line
endpoints and reports, under `checks.topology.network`:

- `connectivity`: node and edge counts (an edge is a line part), the number of
  connected components with their sizes, a node degree histogram, the number
  of degree-1 (dangling) nodes, and the features that sit in a component
  smaller than the largest one (`network_disconnected`).
- `direction`: at nodes where exactly two lines meet, lines that meet
  head-to-head (both end there) or tail-to-tail (both start there), which
  indicates a flow direction flip (`network_direction`).

Endpoints are the same node when they coincide exactly, or when they lie within
`network_tolerance` of each other (chained transitively). Components are found
with a built-in union-find; no graph library is required. The analysis is
skipped above 50,000 line features unless forced.

Thresholds in `geolint.toml`:

```toml
[thresholds]
network_tolerance = 0.5         # endpoint snap distance (default 0)
network_intersections = true    # lines that cross or touch also connect (default false)
network_direction = false       # turn off the direction check (default true)
```

### `geolint network`

```bash
geolint network streams.gpkg
geolint network streams.gpkg --tolerance 0.5 --json
geolint network roads.geojson --intersections --error-layer network_issues.geojson
```

Options: `--tolerance T` (endpoint snap distance), `--intersections` (crossing
lines connect), `--no-direction` (skip the direction check), `--json`,
`--error-layer PATH`, `--force` (run past the feature cap).

The report lists line features, edges, nodes, connected components (largest
first, with edge count, feature count and length), features outside the
largest component, dangling endpoints (from the standard dangle check with the
same tolerance), the node degree histogram and direction flips. `--json` prints
the same data plus `disconnected_indices`, `direction_flip_indices` and
`dangle_indices` (capped at 20 entries each).

The error layer contains every flagged feature with `geolint_index`,
`geolint_issues` (`disconnected`, `direction_flip`, `dangle`) and
`geolint_component` (component rank, 0 = largest).

The command exits 1 when the input cannot be read, is not predominantly lines,
or exceeds the feature cap without `--force`; otherwise it exits 0.

## Python API

```python
from geolint.core import topology_rules as tr
from geolint.core.network import analyze_network

res = tr.must_not_intersect(roads, buildings, name_a="roads", name_b="buildings",
                            tolerance=0.5)
res["violation_count"], res["sample_indices"], res["violations"]

net = analyze_network(streams, tolerance=0.5, use_intersections=False)
net["connectivity"]["component_count"], net["direction"]["flip_count"]
```

`run_multilayer_checks(layers, topology_rules=[{"rule": ..., "a": ..., "b": ...}])`
and `run_multilayer_validation(inputs, topology_rules=..., config=...)` accept
rule specs in the same shape as the TOML tables.

## Limitations

- Rule checks are skipped above 100,000 features per layer unless `--force`.
- Violation geometries are capped at 500 per rule and `sample_indices` at 20.
- In multi-layer mode only the topology rule findings feed the exit code; the
  per-layer checks are reported but not gated. `--sarif` and `--write-baseline`
  are not supported in multi-layer mode.
- When layer CRSs cannot be aligned (`--crs-policy error`), rules do not run.
- With `network_intersections`, crossings connect components but are not added
  as nodes, so they do not change node degrees or direction checks.

"""
CLI subcommands for comparing datasets: ``diff``, ``quality`` and ``edgematch``.

Exit codes for these commands:
  0  success (no gating condition hit)
  1  a gating condition was hit (``diff --fail-on-change`` with changes,
     ``edgematch --fail-on-mismatch`` with mismatches)
  2  the inputs could not be read or the comparison could not run
"""

import argparse
import json
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_GATE = 1
EXIT_ERROR = 2


def _split_csv(value):
    if not value:
        return []
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _err(msg: str) -> None:
    print(f"Error: {msg}", file=sys.stderr)


def _load(path: str, label: str):
    from geolint.core.validation import is_remote, load_dataset

    if not is_remote(path) and not Path(path).exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        return load_dataset(path)
    except Exception as exc:
        raise ValueError(f"could not read {label} {path}: {exc}") from exc


def _write_json(report: dict, path: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return out


def _emit(report: dict, text: str, args) -> None:
    """Print JSON or text to stdout; status lines go to stderr in JSON mode."""
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(text)


def _status(msg: str, args) -> None:
    print(msg, file=sys.stderr if args.json else sys.stdout)


# ---------------------------------------------------------------------------
# geolint diff
# ---------------------------------------------------------------------------

def _cmd_diff(args: argparse.Namespace) -> int:
    from geolint.core.diff import diff_datasets, format_diff_text, write_vector_layer

    try:
        old = _load(args.old, "OLD dataset")
        new = _load(args.new, "NEW dataset")
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    try:
        result = diff_datasets(
            old, new,
            key=args.key,
            geom_tolerance=args.geom_tolerance,
            ignore_columns=_split_csv(args.ignore_columns),
        )
    except Exception as exc:
        _err(f"diff failed: {exc}")
        return EXIT_ERROR

    report = result.report
    report["old"]["path"] = str(args.old)
    report["new"]["path"] = str(args.new)
    _emit(report, format_diff_text(report), args)

    try:
        if args.changes_layer:
            written = write_vector_layer(result.changes_layer(), args.changes_layer)
            _status(f"Changes layer written to {written}", args)
        if args.report:
            _status(f"Report written to {_write_json(report, args.report)}", args)
    except Exception as exc:
        _err(f"could not write output: {exc}")
        return EXIT_ERROR

    if args.fail_on_change and result.has_changes:
        return EXIT_GATE
    return EXIT_OK


# ---------------------------------------------------------------------------
# geolint quality
# ---------------------------------------------------------------------------

def _cmd_quality(args: argparse.Namespace) -> int:
    from geolint.core.quality import format_quality_text, quality_report

    if not args.reference and not args.control_points:
        _err("give --reference and/or --control-points")
        return EXIT_ERROR
    try:
        dataset = _load(args.dataset, "dataset")
        reference = _load(args.reference, "reference") if args.reference else None
        control = _load(args.control_points, "control points") if args.control_points else None
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    try:
        report = quality_report(
            dataset,
            reference=reference,
            control_points=control,
            key=args.key,
            control_key=args.control_key,
            match_tolerance=args.match_tolerance,
        )
    except Exception as exc:
        _err(f"quality assessment failed: {exc}")
        return EXIT_ERROR

    report["dataset"] = str(args.dataset)
    if args.reference:
        report["reference"] = str(args.reference)
    if args.control_points:
        report["control_points"] = str(args.control_points)
    _emit(report, format_quality_text(report), args)
    if args.report:
        try:
            _status(f"Report written to {_write_json(report, args.report)}", args)
        except Exception as exc:
            _err(f"could not write report: {exc}")
            return EXIT_ERROR
    return EXIT_OK


# ---------------------------------------------------------------------------
# geolint edgematch
# ---------------------------------------------------------------------------

def _cmd_edgematch(args: argparse.Namespace) -> int:
    from geolint.core.diff import write_vector_layer
    from geolint.core.edgematch import edgematch_tiles, format_edgematch_text
    from geolint.core.validation import load_layers

    for t in args.tiles:
        if not Path(t).exists():
            _err(f"tile not found: {t}")
            return EXIT_ERROR
    try:
        tiles = load_layers(args.tiles)
    except Exception as exc:
        _err(f"could not read tiles: {exc}")
        return EXIT_ERROR
    try:
        report, layer = edgematch_tiles(
            tiles,
            tolerance=args.tolerance,
            key_columns=_split_csv(args.key_columns),
        )
    except Exception as exc:
        _err(f"edge-matching failed: {exc}")
        return EXIT_ERROR

    _emit(report, format_edgematch_text(report), args)
    try:
        if args.error_layer:
            written = write_vector_layer(layer, args.error_layer)
            _status(f"Error layer written to {written}", args)
        if args.report:
            _status(f"Report written to {_write_json(report, args.report)}", args)
    except Exception as exc:
        _err(f"could not write output: {exc}")
        return EXIT_ERROR

    if args.fail_on_mismatch and report["summary"]["mismatch_count"]:
        return EXIT_GATE
    return EXIT_OK


# ---------------------------------------------------------------------------
# Parser registration
# ---------------------------------------------------------------------------

def add_compare_parsers(subparsers) -> None:
    """Register the diff / quality / edgematch subcommands."""
    p = subparsers.add_parser(
        "diff",
        help="Compare two versions of a dataset feature by feature",
        description=(
            "Report added, removed, modified and unchanged features plus schema "
            "and CRS changes between OLD and NEW. Exit codes: 0 done, 1 changes "
            "found with --fail-on-change, 2 input or processing error."
        ),
    )
    p.add_argument("old", help="Earlier version of the dataset")
    p.add_argument("new", help="Later version of the dataset")
    p.add_argument("--key", default=None, metavar="COL",
                   help="Match features by this column (default: match by geometry)")
    p.add_argument("--geom-tolerance", type=float, default=0.0, metavar="T",
                   help="Geometry differences up to this Hausdorff distance (OLD CRS units) "
                        "are ignored; also used for tolerant geometry matching (default 0)")
    p.add_argument("--ignore-columns", default=None, metavar="a,b",
                   help="Comma-separated columns to leave out of the comparison")
    p.add_argument("--changes-layer", default=None, metavar="PATH",
                   help="Write changed features with a change_type column (.gpkg or .geojson)")
    p.add_argument("--json", action="store_true", help="Print the JSON report to stdout")
    p.add_argument("--report", default=None, metavar="PATH", help="Write the JSON report to a file")
    p.add_argument("--fail-on-change", action="store_true", default=False,
                   help="Exit 1 when any change (features, schema or CRS) is found")
    p.set_defaults(func=_cmd_diff)

    p = subparsers.add_parser(
        "quality",
        help="ISO 19157 completeness and positional accuracy against reference data",
        description=(
            "Completeness (omission / commission) against a reference dataset and "
            "positional accuracy (RMSE, NSSDA 95%%) against control points. "
            "Distances are in metres; geographic data is reprojected to a local UTM zone."
        ),
    )
    p.add_argument("dataset", help="Dataset to assess")
    p.add_argument("--reference", default=None, metavar="REF",
                   help="Reference dataset for completeness")
    p.add_argument("--control-points", default=None, metavar="PTS",
                   help="Point layer of true positions for positional accuracy")
    p.add_argument("--key", default=None, metavar="COL",
                   help="Match dataset and reference features by this column")
    p.add_argument("--control-key", default=None, metavar="COL",
                   help="Match control points to dataset features by this column "
                        "(default: nearest point or vertex)")
    p.add_argument("--match-tolerance", type=float, default=None, metavar="T",
                   help="Maximum match distance in metres (completeness default 0; "
                        "control points default unlimited)")
    p.add_argument("--json", action="store_true", help="Print the JSON report to stdout")
    p.add_argument("--report", default=None, metavar="PATH", help="Write the JSON report to a file")
    p.set_defaults(func=_cmd_quality)

    p = subparsers.add_parser(
        "edgematch",
        help="Check that features match across the shared edges of adjacent tiles",
        description=(
            "For every pair of tiles whose extents touch, check that line endpoints "
            "and polygon boundary vertices on the shared edge have a counterpart in "
            "the neighbouring tile. Exit codes: 0 done, 1 mismatches found with "
            "--fail-on-mismatch, 2 input or processing error."
        ),
    )
    p.add_argument("tiles", nargs="+", metavar="TILE",
                   help="Tile files (or one GeoPackage whose layers are the tiles)")
    p.add_argument("--tolerance", type=float, default=0.0, metavar="T",
                   help="Maximum distance between matching edge points, in CRS units (default 0)")
    p.add_argument("--key-columns", default=None, metavar="a,b",
                   help="Comma-separated attributes that must agree across the edge")
    p.add_argument("--error-layer", default=None, metavar="PATH",
                   help="Write mismatch locations as points (.gpkg or .geojson)")
    p.add_argument("--json", action="store_true", help="Print the JSON report to stdout")
    p.add_argument("--report", default=None, metavar="PATH", help="Write the JSON report to a file")
    p.add_argument("--fail-on-mismatch", action="store_true", default=False,
                   help="Exit 1 when any edge mismatch is found")
    p.set_defaults(func=_cmd_edgematch)

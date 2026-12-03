import argparse
import json
import sys
from pathlib import Path

from geolint.core.batch import BatchProcessor
from geolint.core.crs import get_crs_info, infer_crs
from geolint.core.geometry import process_geometries
from geolint.core.io import save_dataset, FORMAT_EXTENSIONS
from geolint.core.io import SUPPORTED_OUTPUT_FORMATS, resolve_format
from geolint.core.report import (
    generate_batch_report,
    generate_report,
    save_report,
)
from geolint.core.transform import reproject_dataset
from geolint.core.validation import run_multilayer_validation, run_validation


def _parse_pairs(items):
    """Parse repeatable 'LAYER_A:LAYER_B' rule arguments into (a, b) tuples."""
    pairs = []
    for item in (items or []):
        if ":" not in item:
            raise ValueError(f"expected LAYER_A:LAYER_B, got: {item}")
        a, b = item.split(":", 1)
        pairs.append((a.strip(), b.strip()))
    return pairs


_RULE_FLAG_DESTS = (
    "must_not_intersect",
    "must_be_inside",
    "boundary_must_be_covered_by",
    "point_covered_by_line",
    "endpoint_covered_by",
)


def _cli_rule_specs(args: argparse.Namespace) -> list:
    """Topology rule specs declared with the repeatable A:B rule flags."""
    from geolint.core.topology_rules import specs_from_pairs
    tolerance = getattr(args, "rule_tolerance", 0.0) or 0.0
    specs = []
    for dest in _RULE_FLAG_DESTS:
        specs += specs_from_pairs(dest, _parse_pairs(getattr(args, dest, None)),
                                  tolerance=tolerance)
    return specs


def _config_rules_apply(args: argparse.Namespace, input_path: Path) -> bool:
    """True when a [[topology_rules]] entry in the config names only loadable layers."""
    try:
        from geolint.core.config import load_config
        from geolint.core.topology_rules import rule_layers
        from geolint.core.validation import list_layers
        config = load_config(Path(args.config) if args.config else None)
        if not config.topology_rules:
            return False
        available = set(args.layer) if args.layer else set(list_layers(input_path))
        available |= {Path(p).stem for p in (args.against or [])}
        return any(set(rule_layers(spec)) <= available for spec in config.topology_rules)
    except Exception:
        return False


def _multilayer_requested(args: argparse.Namespace, input_path: Path) -> bool:
    """True when multi-layer validation is explicitly requested or auto-detected."""
    if (args.against or args.must_not_overlap or args.must_be_covered_by
            or args.coverage_gaps or args.coverage_gaps_all or args.layer):
        return True
    if any(getattr(args, dest, None) for dest in _RULE_FLAG_DESTS):
        return True
    if _config_rules_apply(args, input_path):
        return True
    if input_path.suffix.lower() in (".gpkg", ".sqlite", ".gdb"):
        try:
            from geolint.core.validation import list_layers
            return len(list_layers(input_path)) > 1
        except Exception:
            return False
    return False


def _load_options(args: argparse.Namespace) -> dict:
    """Source options (--table/--sql/--source-layer/--max-features) for load_dataset."""
    opts = {
        "table": getattr(args, "table", None),
        "sql": getattr(args, "sql", None),
        "layer": getattr(args, "source_layer", None),
        "max_features": getattr(args, "max_features", None),
    }
    return {k: v for k, v in opts.items() if v is not None}


def _redact(text) -> str:
    from geolint.core.sources import redact
    return redact(text)


def _add_source_args(parser: argparse.ArgumentParser) -> None:
    """Options for PostGIS and OGC service inputs (and layered files)."""
    parser.add_argument(
        "--table",
        default=None,
        metavar="SCHEMA.NAME",
        help="PostGIS table to read (postgresql:// input)",
    )
    parser.add_argument(
        "--sql",
        default=None,
        metavar="QUERY",
        help="PostGIS SELECT query to read (postgresql:// input)",
    )
    parser.add_argument(
        "--source-layer",
        default=None,
        metavar="NAME",
        help="Layer to read: WFS typename, OGC API collection, or a layer of a "
             "multi-layer file (GPX, GDB, GPKG)",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=None,
        metavar="N",
        help="Safety cap on features read from a database or web service "
             "(default for WFS/OGC API: 100000; 0 disables the cap)",
    )


def _print_findings(findings: list, suppressed: int = 0) -> None:
    if not findings:
        msg = "No findings."
        if suppressed:
            msg += f" ({suppressed} suppressed by baseline)"
        print(f"\n{msg}")
        return
    counts = {'error': 0, 'warning': 0, 'info': 0}
    for f in findings:
        counts[f.get('severity', 'warning')] = counts.get(f.get('severity', 'warning'), 0) + 1
    print(
        f"\nFindings: {counts['error']} error, {counts['warning']} warning, "
        f"{counts['info']} info"
        + (f" ({suppressed} suppressed)" if suppressed else "")
    )
    for f in findings:
        print(f"  [{f.get('severity', 'warning'):7s}] {f.get('check_id')}: {f.get('message')}")


_AXIS_NOTE = " (with axis order normalized for visualization)"


def _format_accuracy(op: dict) -> str:
    if op.get("kind") == "conversion":
        return "exact"
    acc = op.get("accuracy_m")
    return "unknown" if acc is None else f"{acc:g} m"


def _format_operation(op: dict) -> str:
    desc = (op.get("description") or op.get("name") or "").replace(_AXIS_NOTE, "")
    text = f"{desc} [accuracy: {_format_accuracy(op)}"
    if op.get("is_ballpark"):
        text += ", ballpark"
    return text + f"; {op.get('selection', 'default')}]"


def _print_transformations(listing: dict) -> None:
    aoi = listing.get("area_of_interest")
    print(f"\nTransformations {listing['source_crs']} -> {listing['target_crs']}"
          + (f" (area of interest {[round(v, 3) for v in aoi]})" if aoi else "") + ":")
    entries = listing.get("transformations", [])
    if not entries:
        print("  (none found)")
        return
    print(f"  {'#':>3}  {'accuracy':>10}  {'kind':14s}  {'grids':8s}  description")
    for e in entries:
        grids = "ok" if e.get("grids_available") else "MISSING"
        if not e.get("grids"):
            grids = "-" if e.get("selectable") else "MISSING"
        desc = (e.get("description") or e.get("name") or "").replace(_AXIS_NOTE, "")
        if not e.get("selectable"):
            missing = ", ".join(e.get("missing_grids") or [])
            desc += f" (needs: {missing})" if missing else " (unavailable)"
        print(f"  {e['index']:>3}  {_format_accuracy(e):>10}  {e.get('kind', ''):14s}  "
              f"{grids:8s}  {desc}")
    for note in listing.get("notes", []):
        print(f"  note: {note}")
    print("  Use with: geolint fix INPUT -o OUT --target-crs TARGET --transformation N")


def _print_crs_details(crs: dict) -> None:
    if not crs or crs.get("crs") is None:
        return
    if crs.get("is_compound"):
        h = crs.get("horizontal_crs") or {}
        print(f"  Horizontal CRS: {h.get('name')} (EPSG:{h.get('epsg')})")
    v = crs.get("vertical_crs")
    if v:
        print(f"  Vertical CRS:  {v.get('name')} (EPSG:{v.get('epsg')}, unit: {v.get('unit')})")
    if crs.get("datum_ensemble"):
        acc = crs.get("datum_ensemble_accuracy_m")
        print(f"  Datum:         {crs['datum_ensemble']}"
              + (f" (ensemble accuracy {acc:g} m)" if acc is not None else ""))
    elif crs.get("datum"):
        print(f"  Datum:         {crs['datum']}")
    if crs.get("is_dynamic"):
        print(f"  Dynamic CRS:   yes (frame reference epoch {crs.get('frame_reference_epoch')})")
        print(f"  Coord. epoch:  {crs.get('coordinate_epoch') or 'not recorded'}")
    elif crs.get("coordinate_epoch") is not None:
        print(f"  Coord. epoch:  {crs.get('coordinate_epoch')}")
    for w in crs.get("crs_warnings") or []:
        print(f"  Warning:       {w}")


def _print_sample_and_exceptions(report: dict) -> None:
    sample = report.get("validation", {}).get("sample") or {}
    if sample.get("sampled"):
        print(
            f"\nSAMPLED RESULTS: checks ran on {sample['sample_size']} of "
            f"{sample['population']} features ({sample['method']} sample, seed "
            f"{sample['seed']}). Counts describe the sample only."
        )
    exc = report.get("exceptions")
    if exc and exc.get("total"):
        print(
            f"\nExceptions ({exc.get('file')}): {exc.get('applied', 0)} applied, "
            f"{exc.get('excepted_units', 0)} flagged item(s) excepted, "
            f"{len(exc.get('expired', []))} expired, {len(exc.get('stale', []))} stale"
        )


def _print_conformance(conformance: dict) -> None:
    if not conformance or conformance.get("error"):
        return
    status = "CONFORMANT" if conformance.get("conformant") else "NON-CONFORMANT"
    print(f"\nConformance [{conformance.get('profile')}]: {status}")
    for res in conformance.get("checks", {}).values():
        print(f"  [{res['status']:4s}] {res['title']}: {res['message']}")


def _print_multilayer(report: dict) -> None:
    inter = report.get("inter_layer", {})
    print("Multi-layer validation completed.")
    print(f"  Layers ({inter.get('layer_count', 0)}): {', '.join(inter.get('layers', []))}")

    alignment = inter.get("crs_alignment", {})
    if alignment.get("aligned"):
        print(f"  CRS alignment: OK (target {alignment.get('target_crs')})")
    else:
        print(f"  CRS alignment: BLOCKED - {alignment.get('reason')}")
        print("  (inter-layer checks skipped; fix CRS or use --crs-policy align)")

    checks = inter.get("checks", {})
    for name, res in (checks.get("coverage_gaps") or {}).items():
        if res.get("error"):
            print(f"  coverage gaps [{name}]: error - {res['error']}")
        elif res.get("applicable"):
            print(f"  coverage gaps [{name}]: {res.get('gap_count', 0)}")
    for res in (checks.get("must_not_overlap") or []):
        label = f"{res.get('layer_a')} x {res.get('layer_b')}"
        if res.get("error"):
            print(f"  overlap [{label}]: error - {res['error']}")
        else:
            print(f"  overlap [{label}]: {res.get('overlap_pair_count', 0)} pairs")
    for res in (checks.get("must_be_covered_by") or []):
        label = f"{res.get('layer_a')} in {res.get('layer_b')}"
        if res.get("error"):
            print(f"  covered-by [{label}]: error - {res['error']}")
        else:
            print(f"  covered-by [{label}]: {res.get('uncovered_count', 0)} uncovered")
    from geolint.core.topology_rules import format_rule_line, rule_results
    for res in rule_results(checks):
        print(format_rule_line(res))


def _print_shapefile_export(export_info: dict) -> None:
    if export_info.get("format") != "shp":
        return
    print(f"Shapefile encoding: {export_info.get('encoding')} (.cpg written)")
    renamed = export_info.get("renamed_fields") or {}
    if renamed:
        print("Field names changed for the 10-character DBF limit:")
        for old, new in renamed.items():
            print(f"  {old} -> {new}")
        if export_info.get("fieldmap_file"):
            print(f"  (map saved as {export_info['fieldmap_file']} inside the zip)")


def _cmd_validate(args: argparse.Namespace) -> int:
    from geolint.core.validation import is_remote

    remote = is_remote(args.input)
    input_path = Path(args.input)
    if not remote and not input_path.exists():
        print(f"Error: input not found: {input_path}")
        return 1

    if (not remote and not getattr(args, "source_layer", None)
            and _multilayer_requested(args, input_path)):
        return _cmd_validate_multilayer(args, input_path)

    try:
        from geolint.core.config import load_config
        from geolint.core.findings import apply_baseline, exit_code, load_baseline, write_baseline

        config = load_config(Path(args.config) if args.config else None)

        workers = getattr(args, "workers", 1)
        sample = getattr(args, "sample", None)
        if workers < 1:
            print("Error: --workers must be >= 1")
            return 1
        if sample is not None and sample < 1:
            print("Error: --sample must be >= 1")
            return 1

        # Per-feature exceptions file (explicit path must exist).
        from geolint.core.exceptions import apply_exceptions_to_report, resolve_exceptions_path
        exceptions_path = resolve_exceptions_path(getattr(args, "exceptions", None), config)
        if exceptions_path is not None and not exceptions_path.exists():
            print(f"Error: exceptions file not found: {exceptions_path}")
            return 1

        source = args.input if remote else input_path
        enc_kw = {"encoding": args.encoding} if getattr(args, "encoding", None) else {}
        report, gdf = run_validation(source, profile=args.profile, config=config,
                                     workers=workers, sample=sample, **enc_kw,
                                     **_load_options(args))
        if exceptions_path is not None and report.get("validation", {}).get("status") != "error":
            apply_exceptions_to_report(report, gdf, exceptions_path, config)
        crs_info = get_crs_info(gdf) if (not gdf.empty and gdf.crs is not None) else None
        full_report = generate_report(report, crs_info=crs_info)
        if report.get("exceptions") is not None:
            full_report["exceptions"] = report["exceptions"]

        findings = report.get("findings", [])

        # Write a baseline of the current findings, then exit. A hard load error
        # must still fail rather than silently writing an empty baseline.
        if args.write_baseline:
            if full_report.get("errors") or report.get("validation", {}).get("status") == "error":
                print(report["errors"][0] if report.get("errors")
                      else "Cannot write baseline: dataset failed to load")
                return 1
            write_baseline(args.write_baseline, findings)
            print(f"Baseline written to {args.write_baseline} ({len(findings)} findings)")
            return 0

        suppressed = 0
        if args.baseline:
            findings, suppressed = apply_baseline(findings, load_baseline(args.baseline))

        if args.json:
            print(json.dumps(full_report, indent=2, default=str))
        else:
            print("Validation completed.")
            print(report)
            if args.profile:
                _print_conformance(full_report.get("conformance", {}))
            _print_sample_and_exceptions(report)
            _print_findings(findings, suppressed)
        if args.report:
            out = Path(args.report)
            save_report(full_report, out)
            print(f"Report written to {out}")

        # CI-native outputs.
        if args.sarif:
            from geolint.core.sarif import to_sarif
            sarif = to_sarif(findings, _redact(args.input))
            sarif_path = Path(args.sarif)
            sarif_path.parent.mkdir(parents=True, exist_ok=True)
            with open(sarif_path, "w", encoding="utf-8") as fh:
                json.dump(sarif, fh, indent=2)
            print(f"SARIF written to {sarif_path}")
        if args.error_layer and not gdf.empty:
            from geolint.core.error_layer import write_error_layer
            written = write_error_layer(gdf, report, args.error_layer)
            print(f"Error layer written to {written}")

        # Exit-code policy: hard errors always fail (legacy); severity gating
        # engages only when a config file is present or --strict is set.
        if full_report.get("errors") or report.get("validation", {}).get("status") == "error":
            return 1
        nonconformant = (
            args.profile
            and full_report.get("conformance", {}).get("conformant") is False
        )
        if args.fail_on_nonconformance and nonconformant:
            return 1
        gate = (config.source is not None) or args.strict
        if gate:
            return exit_code(findings, strict=args.strict)
        return 0
    except Exception as exc:
        print(f"Validation failed: {_redact(exc)}")
        return 1


def _cmd_validate_multilayer(args: argparse.Namespace, input_path: Path) -> int:
    try:
        for extra in (args.against or []):
            if not Path(extra).exists():
                print(f"Error: input not found: {extra}")
                return 1
        coverage_layers = None if args.coverage_gaps_all else (args.coverage_gaps or [])
        inputs = ([str(input_path)] + list(args.against)) if args.against else input_path

        from geolint.core.config import load_config
        from geolint.core.findings import apply_baseline, exit_code, load_baseline
        config = load_config(Path(args.config) if args.config else None)
        rule_specs = _cli_rule_specs(args)

        report, aligned = run_multilayer_validation(
            inputs,
            layers=args.layer,
            crs_policy=args.crs_policy,
            target_crs=args.target_crs,
            coverage_layers=coverage_layers,
            must_not_overlap=_parse_pairs(args.must_not_overlap),
            must_be_covered_by=_parse_pairs(args.must_be_covered_by),
            force=args.force,
            topology_rules=rule_specs,
            config=config if (rule_specs or config.topology_rules) else None,
        )

        findings = report.get("findings", [])
        suppressed = 0
        if args.baseline and findings:
            findings, suppressed = apply_baseline(findings, load_baseline(args.baseline))

        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            _print_multilayer(report)
            if "findings" in report:
                _print_findings(findings, suppressed)
        if args.report:
            save_report(report, Path(args.report))
            print(f"Report written to {Path(args.report)}")
        if args.error_layer:
            from geolint.core.topology_rules import write_rule_error_layer
            crs = next((g.crs for g in aligned.values() if g.crs is not None), None)
            checks = report.get("inter_layer", {}).get("checks", {})
            written = write_rule_error_layer(checks, args.error_layer, crs=crs, config=config)
            if not args.json:
                print(f"Error layer written to {written}")

        gate = (config.source is not None) or args.strict
        if gate and findings:
            return exit_code(findings, strict=args.strict)
        return 0
    except Exception as exc:
        print(f"Validation failed: {exc}")
        return 1


def _validate_repair_args(args: argparse.Namespace):
    """Return an error message for inconsistent topology repair flags, or None."""
    if getattr(args, "snap_to", None) and getattr(args, "snap_to_tolerance", None) is None:
        return "--snap-to requires --snap-to-tolerance"
    if getattr(args, "snap_to_tolerance", None) is not None and not getattr(args, "snap_to", None):
        return "--snap-to-tolerance requires --snap-to"
    if getattr(args, "max_gap_area", None) is not None and not getattr(args, "clean_coverage", False):
        return "--max-gap-area requires --clean-coverage"
    snap_to = getattr(args, "snap_to", None)
    if snap_to:
        from geolint.core.validation import is_remote

        if not is_remote(snap_to) and not Path(snap_to).exists():
            return f"--snap-to reference not found: {snap_to}"
    return None


def _apply_repairs(gdf, geom_report: dict, args: argparse.Namespace):
    """Run the topology repairs requested on the fix command line (geolint.core.repair)."""
    wanted = (
        getattr(args, "snap_to", None)
        or getattr(args, "snap", None) is not None
        or getattr(args, "fix_dangles", None) is not None
        or getattr(args, "clean_coverage", False)
        or getattr(args, "coverage_simplify", None) is not None
    )
    if not wanted:
        return gdf, geom_report
    from geolint.core.geometry import get_geometry_bounds, validate_geometry_types
    from geolint.core.repair import run_repairs
    from geolint.core.validation import load_dataset

    reference = load_dataset(args.snap_to) if getattr(args, "snap_to", None) else None
    gdf, repair_ops = run_repairs(
        gdf,
        snap_to=reference,
        snap_to_tolerance=getattr(args, "snap_to_tolerance", None),
        snap=getattr(args, "snap", None),
        dangles=getattr(args, "fix_dangles", None),
        clean=getattr(args, "clean_coverage", False),
        max_gap_area=getattr(args, "max_gap_area", None),
        simplify_coverage=getattr(args, "coverage_simplify", None),
    )
    geom_report = dict(geom_report)
    geom_report["operations"] = list(geom_report.get("operations", [])) + repair_ops
    geom_report["final_count"] = len(gdf)
    geom_report["total_removed"] = geom_report.get("total_removed", 0) + sum(
        op.get("features_removed", 0) for op in repair_ops
    )
    geom_report["geometry_types"] = validate_geometry_types(gdf)
    geom_report["bounds"] = get_geometry_bounds(gdf)
    return gdf, geom_report


def _cmd_fix(args: argparse.Namespace) -> int:
    from geolint.core.sources import is_postgis_uri
    from geolint.core.validation import is_remote

    remote = is_remote(args.input)
    input_path = Path(args.input)
    if not remote and not input_path.exists():
        print(f"Error: input not found: {input_path}")
        return 1
    repair_error = _validate_repair_args(args)
    if repair_error:
        print(f"Error: {repair_error}")
        return 1
    pg_output = is_postgis_uri(args.output)
    if getattr(args, "output_table", None) and not pg_output:
        print("Error: --output-table needs a postgresql:// output")
        return 1
    try:
        enc_kw = {"encoding": args.encoding} if getattr(args, "encoding", None) else {}
        report, gdf = run_validation(args.input if remote else input_path,
                                     **enc_kw, **_load_options(args))
        if gdf.empty and report.get("errors"):
            print(report["errors"][0])
            return 1

        if args.assign_crs:
            gdf = gdf.set_crs(args.assign_crs, allow_override=True)

        axis_report = None
        if getattr(args, "swap_axes", False):
            from geolint.core.crs_checks import swap_axes
            gdf, axis_report = swap_axes(gdf)

        transformation = getattr(args, "transformation", None)
        allow_ballpark = getattr(args, "allow_ballpark", True)
        if not args.target_crs and (transformation is not None or not allow_ballpark):
            print("Error: --transformation and --no-ballpark require --target-crs")
            return 1

        transform_report = None
        if args.target_crs:
            gdf, transform_report = reproject_dataset(
                gdf, args.target_crs,
                transformation=transformation, allow_ballpark=allow_ballpark,
            )
            if transform_report.get("transformed") is False:
                print(f"Reprojection failed: {transform_report.get('error')}")
                return 1

        gdf, geom_report = process_geometries(
            gdf,
            fix_invalid=args.fix_invalid,
            remove_empty=args.remove_empty,
            remove_duplicates=args.remove_duplicates,
            clean_vertices=args.clean_vertices,
            normalize_winding_order=args.normalize_winding,
            do_explode_multipart=args.explode_multipart,
            simplify=(args.simplify is not None),
            simplify_tolerance=(args.simplify if args.simplify is not None else 0.001),
        )

        from geolint.core.geom_quality import apply_quality_fixes
        gdf, quality_ops = apply_quality_fixes(
            gdf, precision=args.precision, force_2d_values=args.force_2d,
            remove_spike_vertices=args.remove_spikes, small_hole_area=args.remove_small_holes,
            tiny_part_area=args.remove_tiny_parts, drop_empty=args.remove_empty,
        )
        if quality_ops:
            geom_report["operations"].extend(quality_ops)
            geom_report["final_count"] = len(gdf)

        gdf, geom_report = _apply_repairs(gdf, geom_report, args)

        export_info = {}
        output_notes = []
        if pg_output:
            out_path = save_dataset(
                gdf, args.output, notes=output_notes,
                table=getattr(args, "output_table", None),
                if_exists=getattr(args, "if_exists", "fail"),
            )
        else:
            out_path = save_dataset(gdf, args.output, args.format, notes=output_notes,
                                    export_info=export_info)

        full_report = generate_report(
            report,
            crs_info=get_crs_info(gdf),
            geometry_report=geom_report,
            transform_report=transform_report,
        )
        if export_info.get("format") == "shp":
            full_report["shapefile_export"] = export_info
        if axis_report is not None:
            full_report["axis_swap"] = axis_report
        full_report["output"] = {
            "path": _redact(out_path),
            "format": resolve_format(args.output, None if pg_output else args.format),
            "notes": output_notes,
        }

        if args.json:
            print(json.dumps(full_report, indent=2, default=str))
        else:
            print(f"Features written: {len(gdf)}")
            print(f"Output path: {_redact(out_path)}")
            if axis_report is not None:
                print(f"Swapped x/y axes on {axis_report['swapped_features']} features")
            if transform_report and transform_report.get("transformation_used"):
                print(f"Transformation: {_format_operation(transform_report['transformation_used'])}")
            for note in output_notes:
                print(f"Note: {note}")
            print("Geometry operations performed:")
            operations = geom_report.get("operations", [])
            if operations:
                for op in operations:
                    print(f"  - {op}")
            else:
                print("  (none)")
            _print_shapefile_export(export_info)

        if args.report:
            save_report(full_report, Path(args.report))
            print(f"Report written to {Path(args.report)}")

        return 0
    except Exception as exc:
        print(f"Fix failed: {_redact(exc)}")
        return 1


def _cmd_info(args: argparse.Namespace) -> int:
    if getattr(args, "list_formats", False):
        from geolint.core.io import list_formats
        formats = list_formats()
        if args.json:
            print(json.dumps(formats, indent=2))
        else:
            print("Input formats:")
            for ext, desc in formats["input"].items():
                print(f"  {ext:10s} {desc}")
            print("Output formats (fix/batch -f):")
            for name, desc in formats["output"].items():
                print(f"  {name:10s} {desc}")
            print("Data sources:")
            for prefix, desc in formats["sources"].items():
                print(f"  {prefix:34s} {desc}")
        return 0

    if getattr(args, "list_profiles", False):
        from geolint.core.profiles import list_profiles
        profiles = list_profiles()
        if args.json:
            print(json.dumps(profiles, indent=2))
        else:
            print("Available conformance profiles:")
            for p in profiles:
                print(f"  {p['name']:12s} {p['title']} ({p['check_count']} checks)")
        return 0

    if not args.input:
        print("Error: input is required (or use --list-profiles / --list-formats)")
        return 1

    from geolint.core.validation import is_remote
    remote = is_remote(args.input)
    input_path = Path(args.input)
    if not remote and not input_path.exists():
        print(f"Error: input not found: {input_path}")
        return 1

    # Fast path: count + bbox via DuckDB without materialising a GeoDataFrame.
    if getattr(args, "fast", False):
        from geolint.core.duckdb_backend import can_handle, quick_stats
        if can_handle(args.input):
            stats = quick_stats(args.input)
            if args.json:
                print(json.dumps(stats, indent=2, default=str))
            else:
                print("Fast info (DuckDB):")
                print(f"  Feature count: {stats['feature_count']}")
                print(f"  Bounds:        {stats['bbox']}")
            return 0
        print("Fast engine unavailable (needs duckdb + a .parquet input); using full read.")

    source = args.input if remote else input_path
    try:
        enc_kw = {"encoding": args.encoding} if getattr(args, "encoding", None) else {}
        report, gdf = run_validation(source, **enc_kw, **_load_options(args))
        if gdf.empty and report.get("errors"):
            print(report["errors"][0])
            return 1

        if not remote:
            from geolint.core.crs_checks import read_coordinate_epoch
            epoch = read_coordinate_epoch(input_path)
            if epoch is not None:
                gdf.attrs["coordinate_epoch"] = epoch

        geometry_types = (
            sorted(set(gdf.geom_type.dropna().unique())) if not gdf.empty else []
        )
        info = {
            "file_name": report.get("file_name"),
            "feature_count": len(gdf),
            "column_count": len(gdf.columns),
            "geometry_types": geometry_types,
            "bounds": list(gdf.total_bounds) if not gdf.empty else None,
            "crs": get_crs_info(gdf),
        }
        from geolint.core.attributes import detect_encoding
        info["encoding"] = detect_encoding(source, override=getattr(args, "encoding", None))

        suggestions = None
        if args.infer_crs:
            suggestions = infer_crs(gdf)
            info["crs_suggestions"] = suggestions

        listing = None
        if getattr(args, "transformations", None):
            if gdf.crs is None:
                print("Error: --transformations needs an input with a CRS "
                      "(assign one first with 'geolint fix --assign-crs')")
                return 1
            from geolint.core.crs_checks import list_transformations
            listing = list_transformations(gdf.crs, args.transformations, gdf=gdf)
            info["transformations"] = listing

        if args.json:
            print(json.dumps(info, indent=2, default=str))
        else:
            print("File information:")
            print(f"  File name:     {info['file_name']}")
            print(f"  Feature count: {info['feature_count']}")
            print(f"  Column count:  {info['column_count']}")
            print(f"  Geometry types: {', '.join(geometry_types) if geometry_types else '(none)'}")
            print(f"  Bounds:        {info['bounds']}")
            print(f"  CRS:           {info['crs']}")
            enc = info["encoding"]
            print(f"  Encoding:      {enc.get('effective_encoding') or 'unknown'}"
                  f" (source: {enc.get('encoding_source')})")
            if enc.get("format") == "shapefile":
                cpg = enc.get("cpg_encoding") if enc.get("cpg_present") else "(missing)"
                print(f"    .cpg:        {cpg}")
                ldid = enc.get("dbf_language_driver_hex") or "(unreadable)"
                if enc.get("ldid_encoding"):
                    ldid += f" ({enc['ldid_encoding']})"
                print(f"    DBF LDID:    {ldid}")
            _print_crs_details(info["crs"])
            if args.infer_crs:
                if suggestions:
                    print("  CRS suggestions:")
                    for s in suggestions:
                        epsg = s.get("epsg")
                        name = s.get("name")
                        confidence = s.get("confidence", 0)
                        print(
                            f"    EPSG:{epsg} - {name} ({confidence * 100}% confidence)"
                        )
                else:
                    print("  CRS already present; nothing to infer.")
            if listing is not None:
                _print_transformations(listing)

        return 0
    except Exception as exc:
        print(f"Info failed: {_redact(exc)}")
        return 1


def _cmd_batch(args: argparse.Namespace) -> int:
    try:
        processor = BatchProcessor()
        individual_reports = []
        workers = getattr(args, "workers", 1)
        if workers < 1:
            print("Error: --workers must be >= 1")
            return 1
        paths = [Path(p) for p in args.inputs]
        for path in paths:
            if not path.exists():
                print(f"Error: input not found: {path}")
                return 1
        from geolint.core.parallel import validate_files
        validated = validate_files(paths, workers=workers)
        for path, (report, gdf) in zip(paths, validated):
            processor.add_dataset(gdf, path.name)
            crs_info = (
                get_crs_info(gdf)
                if (not gdf.empty and gdf.crs is not None)
                else None
            )
            individual_reports.append(generate_report(report, crs_info=crs_info))

        results = processor.process_batch(
            unify_crs=args.unify_crs,
            target_crs=args.target_crs,
            crs_strategy=args.crs_strategy,
            fix_geometries=args.fix_geometries,
            merge_datasets=args.merge,
        )

        if not results.get("success"):
            print(f"Batch processing failed: {results.get('error', 'Unknown error')}")
            return 1

        outdir = Path(args.output)
        outdir.mkdir(parents=True, exist_ok=True)
        ext = FORMAT_EXTENSIONS[args.format]
        written = []

        if (
            args.merge
            and results.get("final_dataset") is not None
            and not results["final_dataset"].empty
        ):
            written.append(
                save_dataset(
                    results["final_dataset"], outdir / f"merged{ext}", args.format
                )
            )
        else:
            for ds in processor.datasets:
                if ds["gdf"].empty:
                    continue
                stem = Path(ds["name"]).stem
                written.append(
                    save_dataset(ds["gdf"], outdir / f"{stem}{ext}", args.format)
                )

        if args.report:
            batch_report = generate_batch_report(results, individual_reports)
            save_report(batch_report, Path(args.report))

        print("Batch processing succeeded.")
        for w in written:
            print(f"  Written: {w}")
        return 0
    except Exception as exc:
        print(f"Batch processing failed: {exc}")
        return 1


def _print_network(result: dict, name: str) -> None:
    conn = result.get("connectivity", {})
    direc = result.get("direction", {})
    dangles = result.get("dangles", {})
    print(f"Network analysis: {name}")
    print(f"  Line features: {conn.get('line_feature_count', 0)}")
    print(f"  Edges (line parts): {conn.get('edge_count', 0)}")
    print(f"  Nodes: {conn.get('node_count', 0)}")
    tol = conn.get("tolerance", 0.0)
    print(f"  Snap tolerance: {tol:g}"
          + (" (crossings connect)" if conn.get("use_intersections") else ""))
    print(f"  Connected components: {conn.get('component_count', 0)}")
    for comp in conn.get("components", [])[:10]:
        print(f"    #{comp['rank']}: {comp['edges']} edges, {comp['features']} features, "
              f"length {comp['length']:.6g}")
    if conn.get("component_count", 0) > 10:
        print(f"    ... {conn['component_count'] - 10} more")
    print(f"  Features outside the largest component: "
          f"{conn.get('disconnected_feature_count', 0)}")
    print(f"  Dangling endpoints: {dangles.get('dangle_count', 0)}")
    hist = conn.get("degree_histogram", {})
    if hist:
        print("  Node degree histogram: "
              + ", ".join(f"{k}: {v}" for k, v in hist.items()))
    if direc.get("enabled"):
        print(f"  Direction flips: {direc.get('flip_count', 0)} "
              f"(head-to-head {direc.get('head_to_head', 0)}, "
              f"tail-to-tail {direc.get('tail_to_tail', 0)}) at "
              f"{direc.get('degree2_node_count', 0)} degree-2 nodes")
        for node in direc.get("sample_nodes", [])[:5]:
            print(f"    {node['kind']} at {node['coord']} features {node['feature_indices']}")


def _cmd_network(args: argparse.Namespace) -> int:
    from geolint.core.network import (
        network_report,
        strip_full_lists,
        write_network_error_layer,
    )
    from geolint.core.validation import is_remote, load_dataset

    remote = is_remote(args.input)
    input_path = Path(args.input)
    if not remote and not input_path.exists():
        print(f"Error: input not found: {input_path}")
        return 1
    if args.tolerance < 0:
        print("Error: --tolerance must be >= 0")
        return 1
    try:
        gdf = load_dataset(args.input if remote else input_path)
        gdf = gdf.reset_index(drop=True)
        result = network_report(
            gdf, tolerance=args.tolerance, use_intersections=args.intersections,
            check_direction=args.direction, force=args.force,
        )
        conn = result["connectivity"]
        if not conn.get("applicable"):
            msg = conn.get("reason") or "no line features"
            if args.json:
                print(json.dumps({"error": msg, **strip_full_lists(result)},
                                 indent=2, default=str))
            else:
                print(f"Network analysis not applicable: {msg}")
            return 1
        if conn.get("skipped"):
            msg = "line feature cap exceeded (use --force)"
            if args.json:
                print(json.dumps({"error": msg, **strip_full_lists(result)},
                                 indent=2, default=str))
            else:
                print(f"Network analysis skipped: {msg}")
            return 1

        if args.json:
            print(json.dumps(strip_full_lists(result), indent=2, default=str))
        else:
            _print_network(result, input_path.name)
        if args.error_layer:
            written = write_network_error_layer(gdf, result, args.error_layer)
            if not args.json:
                print(f"Error layer written to {written}")
        return 0
    except Exception as exc:
        print(f"Network analysis failed: {exc}")
        return 1


def _cmd_web(args: argparse.Namespace) -> int:
    import importlib.util

    if importlib.util.find_spec("streamlit") is None:
        print(
            "The web UI requires extra dependencies that are not installed.\n"
            'Install them with:  pip install "geolint[web]"'
        )
        return 1
    try:
        import subprocess
        import sys as _sys

        script = str(Path(__file__).resolve().parents[1] / "web" / "app.py")
        return subprocess.call([_sys.executable, "-m", "streamlit", "run", script])
    except Exception as exc:
        print(f"Failed to launch web app: {exc}")
        return 1


def _cmd_shell(args: argparse.Namespace) -> int:
    from geolint.interactive.repl import run_repl
    return run_repl(getattr(args, "input", None))


def _cmd_wizard(args: argparse.Namespace) -> int:
    from geolint.interactive.wizard import run_wizard
    return run_wizard(getattr(args, "input", None))


def precommit_app() -> None:
    """
    Validate many files at once (pre-commit friendly).

    Pre-commit passes the staged filenames as positional args. Each file is
    validated independently; the process exits non-zero if any file has an
    error-severity finding (or a warning when --strict) or fails to load.
    """
    parser = argparse.ArgumentParser(
        prog="geolint-precommit",
        description="Validate multiple geospatial files (for pre-commit / CI)",
    )
    parser.add_argument("files", nargs="*", help="Files to validate")
    parser.add_argument("--strict", action="store_true", default=False)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--profile", default=None,
        choices=["rfc7946", "geopackage", "geoparquet"],
    )
    parsed = parser.parse_args()

    from geolint.core.config import load_config
    from geolint.core.findings import exit_code

    config = load_config(Path(parsed.config) if parsed.config else None)
    overall = 0
    for fp in parsed.files:
        path = Path(fp)
        if not path.exists():
            continue
        try:
            report, _ = run_validation(path, profile=parsed.profile, config=config)
        except Exception as exc:  # noqa: BLE001
            print(f"{fp}: validation failed: {exc}")
            overall = 1
            continue
        findings = report.get("findings", [])
        print(f"{fp}: {len(findings)} finding(s)")
        for f in findings:
            print(f"  [{f['severity']:7s}] {f['check_id']}: {f['message']}")
        if report.get("validation", {}).get("status") == "error":
            overall = 1
        gate = (config.source is not None) or parsed.strict
        if gate and exit_code(findings, strict=parsed.strict) == 1:
            overall = 1
    sys.exit(overall)


def _print_check_report(report: dict) -> None:
    """Human-readable output for metadata / tiles reports."""
    print(f"{report.get('title')} [{report.get('standard')}]: {report.get('file')}")
    marks = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP", "error": "ERR "}
    for res in report.get("checks", {}).values():
        sev = "" if res["status"] in ("pass", "skip") else f" ({res['severity']})"
        print(f"  {marks.get(res['status'], res['status'])} {res['check_id']}{sev}: {res['message']}")
    s = report.get("summary", {})
    verdict = "valid" if report.get("valid") else "INVALID"
    print(f"Result: {verdict} ({s.get('pass', 0)} passed, {s.get('errors', 0)} error(s), "
          f"{s.get('warnings', 0)} warning(s), {s.get('skip', 0)} skipped)")


def _finish_check_report(args: argparse.Namespace, report: dict, bucket: str, config) -> int:
    """Shared tail for `metadata check` and `tiles`: findings, output, SARIF, exit code."""
    from geolint.core.findings import collect_findings, exit_code

    findings = collect_findings({bucket: report}, config)
    if args.json:
        print(json.dumps({**report, "findings": findings}, indent=2, default=str))
    else:
        _print_check_report(report)
    if args.sarif:
        from geolint.core.sarif import to_sarif
        sarif_path = Path(args.sarif)
        sarif_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sarif_path, "w", encoding="utf-8") as fh:
            json.dump(to_sarif(findings, str(report.get("file"))), fh, indent=2)
        if not args.json:
            print(f"SARIF written to {sarif_path}")
    return exit_code(findings, strict=args.strict)


def _cmd_metadata_check(args: argparse.Namespace) -> int:
    from geolint.core.config import load_config
    from geolint.core.metadata import check_metadata

    path = Path(args.input)
    if not path.exists():
        print(f"Error: input not found: {path}")
        return 1
    if args.dataset and not Path(args.dataset).exists():
        print(f"Error: dataset not found: {args.dataset}")
        return 1
    try:
        config = load_config(Path(args.config) if args.config else None)
        report = check_metadata(path, dataset=args.dataset, config=config)
        return _finish_check_report(args, report, "metadata", config)
    except Exception as exc:
        print(f"Metadata check failed: {exc}")
        return 1


def _cmd_metadata_generate(args: argparse.Namespace) -> int:
    from geolint.core.metadata import generate_metadata

    path = Path(args.input)
    if not path.exists():
        print(f"Error: input not found: {path}")
        return 1
    try:
        xml = generate_metadata(
            path, standard=args.standard, title=args.title,
            abstract=args.abstract, contact_email=args.contact_email,
        )
    except Exception as exc:
        print(f"Metadata generation failed: {exc}")
        return 1
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(xml, encoding="utf-8")
        print(f"{args.standard} metadata written to {out} (edit the TODO placeholders)")
    else:
        sys.stdout.write(xml)
    return 0


def _cmd_tiles(args: argparse.Namespace) -> int:
    from geolint.core.config import load_config
    from geolint.core.tiles import check_tiles

    path = Path(args.input)
    if not path.exists():
        print(f"Error: input not found: {path}")
        return 1
    try:
        config = load_config(Path(args.config) if args.config else None)
        report = check_tiles(path, max_decode=args.max_decode)
        return _finish_check_report(args, report, "tiles", config)
    except Exception as exc:
        print(f"Tile check failed: {exc}")
        return 1


def _add_check_output_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="Print the JSON report (with findings)")
    p.add_argument("--sarif", default=None, help="Write findings as SARIF 2.1.0 to this path")
    p.add_argument("--config", default=None,
                   help="Path to a geolint config (geolint.toml/.geolint.yml); else auto-discovered")
    p.add_argument("--strict", action="store_true", default=False,
                   help="Treat warning-severity failures as errors (exit non-zero)")


def _add_metadata_tiles_parsers(subparsers) -> None:
    p_meta = subparsers.add_parser(
        "metadata", help="Validate or generate ISO 19115/19139, FGDC and STAC metadata")
    meta_sub = p_meta.add_subparsers(dest="metadata_command", required=True)

    p_check = meta_sub.add_parser(
        "check", help="Validate an ISO 19139 / 19115-3 or FGDC XML file, or STAC JSON")
    p_check.add_argument("input", help="Metadata file (.xml or STAC .json)")
    p_check.add_argument("--dataset", default=None,
                         help="Dataset to compare against (bbox, reference system, feature count)")
    _add_check_output_args(p_check)
    p_check.set_defaults(func=_cmd_metadata_check)

    p_gen = meta_sub.add_parser("generate", help="Generate a metadata skeleton from a dataset")
    p_gen.add_argument("input", help="Dataset to describe")
    p_gen.add_argument("-o", "--output", default=None, help="Output XML path (default: stdout)")
    p_gen.add_argument("--standard", choices=["iso19139", "fgdc"], default="iso19139",
                       help="Metadata standard (default: iso19139)")
    p_gen.add_argument("--title", default=None, help="Dataset title (default: file name)")
    p_gen.add_argument("--abstract", default=None, help="Dataset abstract")
    p_gen.add_argument("--contact-email", default=None, help="Point of contact e-mail")
    p_gen.set_defaults(func=_cmd_metadata_generate)

    p_tiles = subparsers.add_parser("tiles", help="Validate an MBTiles or PMTiles v3 archive")
    p_tiles.add_argument("input", help="Tile archive (.mbtiles or .pmtiles)")
    p_tiles.add_argument("--max-decode", type=int, default=2000,
                         help="Fully decompress at most this many MBTiles tiles (default: 2000)")
    _add_check_output_args(p_tiles)
    p_tiles.set_defaults(func=_cmd_tiles)


def app() -> None:
    parser = argparse.ArgumentParser(
        prog="geolint",
        description="GeoLint - Geospatial data linting and validation",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    p_validate = subparsers.add_parser("validate", help="Validate a geospatial file")
    p_validate.add_argument(
        "input",
        help="Input file, postgresql:// URI, WFS:/OAPIF: service "
             "(see 'geolint info --list-formats')",
    )
    p_validate.add_argument("--report", help="Optional path to write text report")
    p_validate.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON report to stdout",
    )
    p_validate.add_argument(
        "--profile",
        choices=["rfc7946", "geopackage", "geoparquet"],
        default=None,
        help="Check conformance against a target spec profile",
    )
    p_validate.add_argument(
        "--fail-on-nonconformance",
        action="store_true",
        default=False,
        help="Exit non-zero when a --profile check fails (for CI gates)",
    )
    p_validate.add_argument(
        "--config",
        default=None,
        help="Path to a geolint config (geolint.toml/.geolint.yml); else auto-discovered",
    )
    p_validate.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Treat warning-severity findings as failures (exit non-zero)",
    )
    p_validate.add_argument(
        "--baseline",
        default=None,
        help="Suppress findings listed in this baseline file",
    )
    p_validate.add_argument(
        "--write-baseline",
        default=None,
        metavar="PATH",
        help="Write current findings to a baseline file and exit",
    )
    p_validate.add_argument(
        "--sarif",
        default=None,
        metavar="PATH",
        help="Write findings as SARIF 2.1.0 (for GitHub code scanning)",
    )
    p_validate.add_argument(
        "--error-layer",
        default=None,
        metavar="PATH",
        help="Write flagged features as a GeoJSON error layer for QGIS triage",
    )
    # Multi-layer / inter-layer options (additive; trigger multi-layer mode).
    p_validate.add_argument(
        "--layer",
        action="append",
        default=None,
        help="Select a GeoPackage layer (repeatable)",
    )
    p_validate.add_argument(
        "--against",
        action="append",
        default=None,
        help="Additional layer/file for inter-layer checks (repeatable)",
    )
    p_validate.add_argument(
        "--must-not-overlap",
        action="append",
        default=None,
        metavar="A:B",
        help="Assert layer A does not overlap layer B (repeatable)",
    )
    p_validate.add_argument(
        "--must-be-covered-by",
        action="append",
        default=None,
        metavar="A:B",
        help="Assert layer A is covered by layer B (repeatable)",
    )
    # Topology rules (repeatable A:B; any of them switches to multi-layer mode).
    for flag, helptext in (
        ("--must-not-intersect", "Assert features of A do not intersect B (A:A checks one layer)"),
        ("--must-be-inside", "Assert features of A lie properly inside polygons of B"),
        ("--boundary-must-be-covered-by",
         "Assert polygon boundaries of A are covered by lines or polygon edges of B"),
        ("--point-covered-by-line", "Assert points of A lie on lines of B"),
        ("--endpoint-covered-by", "Assert line endpoints of A are covered by points of B"),
    ):
        p_validate.add_argument(
            flag, action="append", default=None, metavar="A:B",
            help=f"{helptext} (repeatable)",
        )
    p_validate.add_argument(
        "--rule-tolerance",
        type=float,
        default=0.0,
        metavar="T",
        help="Tolerance (layer CRS units) for the topology rule flags (default: 0)",
    )
    p_validate.add_argument(
        "--coverage-gaps",
        action="append",
        default=None,
        metavar="LAYER",
        help="Check a layer for coverage gaps (repeatable)",
    )
    p_validate.add_argument(
        "--coverage-gaps-all",
        action="store_true",
        default=False,
        help="Check every polygon layer for coverage gaps",
    )
    p_validate.add_argument(
        "--crs-policy",
        choices=["error", "align"],
        default="error",
        help="How to handle differing CRS across layers (default: error)",
    )
    p_validate.add_argument(
        "--target-crs",
        default=None,
        help="Target CRS for --crs-policy align (e.g. EPSG:3857)",
    )
    p_validate.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Run checks past the feature-count safety caps",
    )
    p_validate.add_argument(
        "--encoding",
        default=None,
        metavar="ENC",
        help="Text encoding override for shapefile attributes (e.g. UTF-8, CP1252)",
    )
    p_validate.add_argument(
        "--exceptions",
        default=None,
        metavar="PATH",
        help="Per-feature exceptions file (default: .geolint-exceptions.json if present)",
    )
    p_validate.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="Processes for the pairwise topology checks (default 1; raises feature caps)",
    )
    p_validate.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Check a spatially stratified random sample of N features (quick look)",
    )
    _add_source_args(p_validate)
    p_validate.set_defaults(func=_cmd_validate)

    p_fix = subparsers.add_parser(
        "fix", help="Repair, transform, and export a single geospatial file"
    )
    p_fix.add_argument(
        "input",
        help="Input file, postgresql:// URI, WFS:/OAPIF: service "
             "(see 'geolint info --list-formats')",
    )
    p_fix.add_argument(
        "--output", "-o", required=True,
        help="Path to output file, or a postgresql:// URI (with --output-table)",
    )
    p_fix.add_argument(
        "--format",
        "-f",
        choices=sorted(SUPPORTED_OUTPUT_FORMATS),
        default=None,
        help="Output format (default: inferred from output extension)",
    )
    p_fix.add_argument(
        "--assign-crs",
        help="Assign CRS without reprojecting (e.g. EPSG:4326)",
    )
    p_fix.add_argument("--target-crs", help="Reproject to this CRS (e.g. EPSG:3857)")
    p_fix.add_argument(
        "--swap-axes",
        action="store_true",
        default=False,
        help="Swap x/y of every geometry (fixes data stored as lat/lon); Z is kept",
    )
    p_fix.add_argument(
        "--transformation",
        default=None,
        metavar="N|PIPELINE",
        help=("Datum transformation for --target-crs: an index from "
              "'geolint info INPUT --transformations TARGET' or a PROJ pipeline string"),
    )
    p_fix.add_argument(
        "--no-ballpark",
        action="store_false",
        dest="allow_ballpark",
        default=True,
        help="Refuse ballpark-only datum transformations (fail instead)",
    )
    p_fix.add_argument(
        "--no-fix-invalid",
        action="store_false",
        dest="fix_invalid",
        default=True,
        help="Do not fix invalid geometries",
    )
    p_fix.add_argument(
        "--no-remove-empty",
        action="store_false",
        dest="remove_empty",
        default=True,
        help="Do not remove empty geometries",
    )
    p_fix.add_argument(
        "--remove-duplicates",
        action="store_true",
        default=False,
        help="Remove duplicate geometries",
    )
    p_fix.add_argument(
        "--clean-vertices",
        action="store_true",
        default=False,
        help="Clean redundant vertices",
    )
    p_fix.add_argument(
        "--normalize-winding",
        action="store_true",
        default=False,
        help="Normalize polygon winding order",
    )
    p_fix.add_argument(
        "--explode-multipart",
        action="store_true",
        default=False,
        help="Explode multipart geometries into single parts",
    )
    p_fix.add_argument(
        "--simplify",
        type=float,
        default=None,
        help="Simplify geometries with the given tolerance",
    )
    p_fix.add_argument(
        "--precision", type=float, default=None, metavar="GRID",
        help="Snap coordinates to a grid of this size (CRS units), then re-validate",
    )
    p_fix.add_argument(
        "--force-2d", action="store_true", default=False, help="Drop Z and M values",
    )
    p_fix.add_argument(
        "--remove-spikes", action="store_true", default=False,
        help="Remove spike vertices from polygon rings and lines",
    )
    p_fix.add_argument(
        "--remove-small-holes", type=float, default=None, metavar="AREA",
        help="Remove polygon holes with area below AREA (CRS units squared)",
    )
    p_fix.add_argument(
        "--remove-tiny-parts", type=float, default=None, metavar="AREA",
        help="Remove polygon parts below AREA from multipart features (largest part kept)",
    )
    p_fix.add_argument(
        "--snap",
        type=float,
        default=None,
        metavar="TOL",
        help="Snap vertices of all features to each other within TOL (CRS units)",
    )
    p_fix.add_argument(
        "--snap-to",
        default=None,
        metavar="PATH",
        help="Snap vertices and edges to a reference layer (same CRS; needs --snap-to-tolerance)",
    )
    p_fix.add_argument(
        "--snap-to-tolerance",
        type=float,
        default=None,
        metavar="TOL",
        help="Snap distance for --snap-to (CRS units)",
    )
    p_fix.add_argument(
        "--fix-dangles",
        type=float,
        default=None,
        metavar="TOL",
        help="Line layers: extend undershoots and trim overshoots up to TOL",
    )
    p_fix.add_argument(
        "--clean-coverage",
        action="store_true",
        default=False,
        help="Polygon layers: remove overlaps and fill enclosed gaps between polygons",
    )
    p_fix.add_argument(
        "--max-gap-area",
        type=float,
        default=None,
        metavar="A",
        help="With --clean-coverage, only fill gaps up to this area (CRS units)",
    )
    p_fix.add_argument(
        "--coverage-simplify",
        type=float,
        default=None,
        metavar="TOL",
        help="Polygon coverages: simplify while keeping shared borders shared",
    )
    p_fix.add_argument("--report", help="Optional path to write JSON report")
    p_fix.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON report to stdout",
    )
    p_fix.add_argument(
        "--encoding",
        default=None,
        metavar="ENC",
        help="Text encoding override for shapefile attributes (e.g. UTF-8, CP1252)",
    )
    _add_source_args(p_fix)
    p_fix.add_argument(
        "--output-table",
        default=None,
        metavar="SCHEMA.NAME",
        help="Target table when --output is a postgresql:// URI",
    )
    p_fix.add_argument(
        "--if-exists",
        choices=["fail", "replace", "append"],
        default="fail",
        help="What to do when the PostGIS output table exists (default: fail)",
    )
    p_fix.set_defaults(func=_cmd_fix)

    p_info = subparsers.add_parser(
        "info", help="Inspect a geospatial file and report its properties"
    )
    p_info.add_argument(
        "input", nargs="?", default=None,
        help="Input file, postgresql:// URI, or WFS:/OAPIF: service",
    )
    p_info.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON to stdout",
    )
    p_info.add_argument(
        "--infer-crs",
        action="store_true",
        help="Suggest a CRS if none is present",
    )
    p_info.add_argument(
        "--list-profiles",
        action="store_true",
        help="List available conformance profiles and exit",
    )
    p_info.add_argument(
        "--fast",
        action="store_true",
        help="Use the DuckDB backend for a quick count/bbox (Parquet only)",
    )
    p_info.add_argument(
        "--encoding",
        default=None,
        metavar="ENC",
        help="Text encoding override for shapefile attributes (e.g. UTF-8, CP1252)",
    )
    p_info.add_argument(
        "--transformations",
        default=None,
        metavar="TARGET_CRS",
        help="List candidate datum transformations from the input CRS to TARGET_CRS",
    )
    p_info.add_argument(
        "--list-formats",
        action="store_true",
        help="List supported input/output formats and data sources and exit",
    )
    _add_source_args(p_info)
    p_info.set_defaults(func=_cmd_info)

    p_batch = subparsers.add_parser("batch", help="Batch process and export multiple files")
    p_batch.add_argument("inputs", nargs="+", help="Paths to input files")
    p_batch.add_argument("--output", "-o", required=True, help="Output directory")
    p_batch.add_argument(
        "--no-unify-crs",
        action="store_false",
        dest="unify_crs",
        default=True,
        help="Do not unify CRS across datasets",
    )
    p_batch.add_argument("--target-crs", default="EPSG:4326")
    p_batch.add_argument(
        "--crs-strategy",
        choices=["manual", "use_most_common", "auto_detect"],
        default="auto_detect",
    )
    p_batch.add_argument(
        "--no-fix-geometries",
        action="store_false",
        dest="fix_geometries",
        default=True,
        help="Do not fix geometries",
    )
    p_batch.add_argument("--merge", action="store_true", default=False)
    p_batch.add_argument(
        "--format",
        "-f",
        choices=sorted(SUPPORTED_OUTPUT_FORMATS),
        default="gpkg",
        help="Output format (default: gpkg)",
    )
    p_batch.add_argument("--report", help="Optional path to write JSON batch report")
    p_batch.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="Validate input files in N parallel processes (default 1)",
    )
    p_batch.set_defaults(func=_cmd_batch)

    p_network = subparsers.add_parser(
        "network", help="Analyse the connectivity and flow direction of a line layer"
    )
    p_network.add_argument("input", help="Path to a line dataset")
    p_network.add_argument(
        "--tolerance", type=float, default=0.0, metavar="T",
        help="Snap distance for joining endpoints into one node (default: 0)",
    )
    p_network.add_argument(
        "--intersections", action="store_true", default=False,
        help="Also treat lines that cross or touch away from endpoints as connected",
    )
    p_network.add_argument(
        "--no-direction", action="store_false", dest="direction", default=True,
        help="Skip the flow direction check",
    )
    p_network.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON to stdout",
    )
    p_network.add_argument(
        "--error-layer", default=None, metavar="PATH",
        help="Write disconnected, direction-flip and dangle features as GeoJSON",
    )
    p_network.add_argument(
        "--force", action="store_true", default=False,
        help="Run past the line feature-count safety cap",
    )
    p_network.set_defaults(func=_cmd_network)

    from geolint.cli.exceptions_cmd import register as _register_exceptions
    _register_exceptions(subparsers)

    p_web = subparsers.add_parser("web", help="Launch the Streamlit web UI")
    p_web.set_defaults(func=_cmd_web)

    p_shell = subparsers.add_parser("shell", help="Start the interactive REPL shell")
    p_shell.add_argument("input", nargs="?", help="Optional file to load on startup")
    p_shell.set_defaults(func=_cmd_shell)

    p_wizard = subparsers.add_parser("wizard", help="Run the guided interactive wizard")
    p_wizard.add_argument("input", nargs="?", help="Optional file to load on startup")
    p_wizard.set_defaults(func=_cmd_wizard)

    # Dataset comparison commands: diff, quality, edgematch.
    from geolint.cli.compare import add_compare_parsers
    add_compare_parsers(subparsers)
    from geolint.raster.cli import add_raster_parser
    add_raster_parser(subparsers)
    _add_metadata_tiles_parsers(subparsers)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        from geolint.interactive.repl import run_repl
        sys.exit(run_repl())
    sys.exit(args.func(args))


if __name__ == "__main__":
    app()

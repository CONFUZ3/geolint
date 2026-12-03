"""
The ``geolint raster`` subcommand: ``validate``, ``info`` and ``fix``.

Registered from :mod:`geolint.cli.main` through :func:`add_raster_parser`.
This module imports nothing from rasterio at import time, so the core CLI keeps
working without the ``raster`` extra; each command reports an install hint
when rasterio is missing.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from geolint.raster import RASTER_INSTALL_HINT, rasterio_available

_STATUS_ORDER = {"fail": 0, "error": 1, "skip": 2, "pass": 3}


def _missing_dep() -> int:
    print(RASTER_INSTALL_HINT)
    return 1


def _exists(path: str) -> bool:
    return path.startswith("/vsi") or "://" in path or Path(path).exists()


# --------------------------------------------------------------------------- #
# validate
# --------------------------------------------------------------------------- #

def build_report(files: List[str], config, *, require_cog: bool = False,
                 consistency: bool = False, cog: bool = True) -> Dict:
    """Run raster validation over ``files`` and attach findings."""
    from geolint.core.findings import collect_findings, summarize
    from geolint.raster.checks import check_consistency, validate_raster

    file_reports = [validate_raster(f, config, require_cog=require_cog, cog=cog)
                    for f in files]
    raster = {"files": file_reports}
    if consistency:
        readable = [r["file"] for r in file_reports if r["status"] == "ok"]
        raster["consistency"] = check_consistency(readable, config)
    report = {"raster": raster}
    findings = collect_findings(report, config)
    report["findings"] = findings
    report["summary"] = summarize(findings)
    return report


def _raster_sarif(findings: List[Dict], files: List[str]) -> Dict:
    """One SARIF run with each result attached to the file it concerns."""
    from geolint.core.sarif import to_sarif

    sarif = to_sarif([], files[0] if files else "")
    run = sarif["runs"][0]
    rules = {}
    for path in dict.fromkeys([f.get("file") or (files[0] if files else "") for f in findings]):
        group = [f for f in findings if (f.get("file") or (files[0] if files else "")) == path]
        part = to_sarif(group, path)["runs"][0]
        for rule in part["tool"]["driver"]["rules"]:
            rules.setdefault(rule["id"], rule)
        run["results"].extend(part["results"])
    run["tool"]["driver"]["rules"] = list(rules.values())
    return sarif


def _fmt_stat(v):
    return "-" if v is None else f"{v:.6g}"


def _print_text(report: Dict, findings: List[Dict], suppressed: int, verbose: bool) -> None:
    for fr in report["raster"]["files"]:
        print(f"\n{fr['file']}")
        meta = fr.get("metadata") or {}
        if meta:
            print(f"  {meta.get('driver')} {meta.get('width')}x{meta.get('height')}, "
                  f"{meta.get('count')} band(s) {', '.join(meta.get('dtypes') or [])}, "
                  f"CRS {meta.get('crs') or '(none)'}, nodata {meta.get('nodata')}")
        summ = fr.get("summary", {})
        print(f"  checks: {summ.get('pass', 0)} pass, {summ.get('fail', 0)} fail, "
              f"{summ.get('skip', 0)} skip, {summ.get('error', 0)} error")
        shown = sorted(fr["checks"], key=lambda r: _STATUS_ORDER.get(r["status"], 9))
        for r in shown:
            if r["status"] in ("fail", "error") or verbose:
                print(f"  [{r['status']:5s}] [{r['severity']:7s}] {r['check_id']}: {r['message']}")
        for st in fr.get("statistics", []):
            sampled = (f" (sampled at {st['read_shape'][0]}x{st['read_shape'][1]})"
                       if st.get("sampled") else "")
            print(f"  band {st['band']}: min={_fmt_stat(st['min'])} max={_fmt_stat(st['max'])} "
                  f"mean={_fmt_stat(st['mean'])} std={_fmt_stat(st['std'])} "
                  f"valid={st['valid_count']}/{st['pixel_count']}{sampled}")
    cons = report["raster"].get("consistency")
    if cons is not None:
        state = "CONSISTENT" if cons.get("consistent") else "INCONSISTENT"
        print(f"\nConsistency ({cons.get('file_count', 0)} rasters, reference "
              f"{cons.get('reference')}): {state}")
        if cons.get("note"):
            print(f"  {cons['note']}")
        for r in cons.get("checks", []):
            if r["status"] == "fail" or verbose:
                print(f"  [{r['status']:5s}] [{r['severity']:7s}] {r['check_id']}: {r['message']}")

    if not findings:
        msg = "No findings."
        if suppressed:
            msg += f" ({suppressed} suppressed by baseline)"
        print(f"\n{msg}")
        return
    counts = {"error": 0, "warning": 0, "info": 0}
    for f in findings:
        counts[f["severity"]] = counts.get(f["severity"], 0) + 1
    print(f"\nFindings: {counts['error']} error, {counts['warning']} warning, "
          f"{counts['info']} info" + (f" ({suppressed} suppressed)" if suppressed else ""))


def cmd_validate(args: argparse.Namespace) -> int:
    if not rasterio_available():
        return _missing_dep()
    from geolint.core.config import load_config
    from geolint.core.findings import (
        apply_baseline, exit_code, load_baseline, summarize, write_baseline,
    )

    missing = [f for f in args.files if not _exists(f)]
    if missing:
        for f in missing:
            print(f"Error: input not found: {f}")
        return 1
    try:
        config = load_config(Path(args.config) if args.config else None)
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}")
        return 1

    try:
        report = build_report(args.files, config, require_cog=args.require_cog,
                              consistency=args.consistency, cog=not args.no_cog)
    except Exception as exc:  # noqa: BLE001
        print(f"Raster validation failed: {exc}")
        return 1

    findings = report["findings"]
    unreadable = any(fr["status"] == "error" for fr in report["raster"]["files"])

    if args.write_baseline:
        if unreadable:
            print("Cannot write baseline: a raster failed to open")
            return 1
        write_baseline(args.write_baseline, findings)
        print(f"Baseline written to {args.write_baseline} ({len(findings)} findings)")
        return 0

    suppressed = 0
    if args.baseline:
        findings, suppressed = apply_baseline(findings, load_baseline(args.baseline))
        report["findings"] = findings
        report["summary"] = summarize(findings)
        report["suppressed"] = suppressed
    report["config"] = config.source

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_text(report, findings, suppressed, args.verbose)

    if args.sarif:
        sarif_path = Path(args.sarif)
        sarif_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sarif_path, "w", encoding="utf-8") as fh:
            json.dump(_raster_sarif(findings, args.files), fh, indent=2)
        if not args.json:
            print(f"SARIF written to {sarif_path}")

    if unreadable:
        return 1
    return exit_code(findings, strict=args.strict)


# --------------------------------------------------------------------------- #
# info
# --------------------------------------------------------------------------- #

def cmd_info(args: argparse.Namespace) -> int:
    if not rasterio_available():
        return _missing_dep()
    from geolint.raster.info import format_info, raster_info

    if not _exists(args.input):
        print(f"Error: input not found: {args.input}")
        return 1
    try:
        info = raster_info(args.input)
    except Exception as exc:  # noqa: BLE001
        print(f"Info failed: {exc}")
        return 1
    if args.json:
        print(json.dumps(info, indent=2, default=str))
    else:
        print(format_info(info))
    return 0


# --------------------------------------------------------------------------- #
# fix
# --------------------------------------------------------------------------- #

def cmd_fix(args: argparse.Namespace) -> int:
    if not rasterio_available():
        return _missing_dep()
    from geolint.raster.fix import fix_raster, parse_nodata_arg

    if not Path(args.input).exists():
        print(f"Error: input not found: {args.input}")
        return 1
    try:
        nodata = parse_nodata_arg(args.set_nodata) if args.set_nodata is not None else None
        report = fix_raster(args.input, args.output, to_cog=args.to_cog, set_nodata=nodata,
                            assign_crs=args.assign_crs, compress=args.compress)
    except Exception as exc:  # noqa: BLE001
        print(f"Fix failed: {exc}")
        return 1

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(f"Output path: {report['output']}")
        print("Operations performed:")
        for op in report["operations"] or ["(copy only)"]:
            print(f"  - {op}")
        if args.to_cog:
            cog = report.get("cog", {})
            if report.get("verified"):
                print("COG verification: passed")
            else:
                print("COG verification: FAILED")
                for msg in cog.get("errors", []) + cog.get("warnings", []):
                    print(f"  - {msg}")
    if args.to_cog and not report.get("verified"):
        return 1
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #

def add_raster_parser(subparsers) -> argparse.ArgumentParser:
    """Register ``geolint raster ...`` on the main CLI's subparsers."""
    p_raster = subparsers.add_parser(
        "raster", help="Validate, inspect and fix rasters (GeoTIFF / COG)",
        description="Raster linting (requires the 'raster' extra: pip install \"geolint[raster]\")",
    )
    sub = p_raster.add_subparsers(dest="raster_command")

    def _no_subcommand(_args):
        p_raster.print_help()
        return 1

    p_raster.set_defaults(func=_no_subcommand)

    v = sub.add_parser("validate", help="Check one or more rasters")
    v.add_argument("files", nargs="+", help="Raster files to validate")
    v.add_argument("--json", action="store_true", help="Print a JSON report to stdout")
    v.add_argument("--sarif", default=None, metavar="PATH",
                   help="Write findings as SARIF 2.1.0")
    v.add_argument("--config", default=None,
                   help="Path to a geolint config (geolint.toml); else auto-discovered")
    v.add_argument("--strict", action="store_true", default=False,
                   help="Treat warning-severity findings as failures")
    v.add_argument("--require-cog", action="store_true", default=False,
                   help="Report raster_cog failures as errors")
    v.add_argument("--no-cog", action="store_true", default=False,
                   help="Skip the Cloud Optimized GeoTIFF layout checks")
    v.add_argument("--consistency", action="store_true", default=False,
                   help="Also check that all files share CRS, resolution, dtype, bands, "
                        "nodata and pixel grid")
    v.add_argument("--baseline", default=None, help="Suppress findings listed in this baseline")
    v.add_argument("--write-baseline", default=None, metavar="PATH",
                   help="Write current findings to a baseline file and exit")
    v.add_argument("--verbose", "-v", action="store_true", default=False,
                   help="Also list passing and skipped checks")
    v.set_defaults(func=cmd_validate)

    i = sub.add_parser("info", help="Describe a raster")
    i.add_argument("input", help="Raster file")
    i.add_argument("--json", action="store_true", help="Print JSON to stdout")
    i.set_defaults(func=cmd_info)

    f = sub.add_parser("fix", help="Write a repaired copy of a raster")
    f.add_argument("input", help="Input raster")
    f.add_argument("--output", "-o", required=True, help="Output GeoTIFF path")
    f.add_argument("--to-cog", action="store_true", default=False,
                   help="Write a Cloud Optimized GeoTIFF (GDAL COG driver) and verify it")
    f.add_argument("--set-nodata", default=None, metavar="V",
                   help="Declare V as the nodata value (pixels are not rewritten); 'nan' allowed")
    f.add_argument("--assign-crs", default=None, metavar="CRS",
                   help="Assign a CRS without reprojecting (e.g. EPSG:32633)")
    f.add_argument("--compress", choices=["deflate", "lzw", "zstd"], default=None,
                   help="Compression codec for the output")
    f.add_argument("--json", action="store_true", help="Print a JSON report to stdout")
    f.set_defaults(func=cmd_fix)
    return p_raster

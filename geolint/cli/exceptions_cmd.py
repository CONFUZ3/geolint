"""
``geolint exceptions`` subcommands: add / list / remove / prune per-feature exceptions.
"""

import argparse
import json
from datetime import date
from pathlib import Path


def _known_check(check_id: str) -> bool:
    from geolint.core.config import DEFAULT_SEVERITIES
    if check_id.startswith(('contract.', 'conformance.')):
        return True
    return check_id in DEFAULT_SEVERITIES and check_id not in ('contract', 'conformance')


def _load_config(args):
    from geolint.core.config import load_config
    return load_config(Path(args.config) if getattr(args, 'config', None) else None)


def _paths(args, config):
    from geolint.core.exceptions import resolve_exceptions_path
    return resolve_exceptions_path(args.file, config, for_write=True)


def _id_column(args, config, doc):
    from geolint.core.exceptions import exceptions_settings
    return (getattr(args, 'id_column', None)
            or exceptions_settings(config).get('id_column')
            or doc.get('id_column'))


def _load_data(path):
    from geolint.core.validation import is_remote, load_dataset
    source = path if is_remote(path) else Path(path)
    return load_dataset(source)


def _cmd_add(args) -> int:
    from geolint.core.exceptions import (
        UNSUPPORTED_CHECKS, add_entry, load_exceptions, new_entry,
        parse_date, resolve_feature, save_exceptions,
    )
    config = _load_config(args)
    path = _paths(args, config)
    doc = load_exceptions(path)

    if not _known_check(args.check):
        print(f"Error: unknown check id: {args.check}")
        return 1
    if args.check in UNSUPPORTED_CHECKS:
        print(f"Error: '{args.check}' is reported per dataset, not per feature; "
              "a per-feature exception can never match it (use --baseline instead)")
        return 1
    if not (args.reason or '').strip():
        print("Error: --reason must not be empty")
        return 1
    expires = parse_date(args.expires) if args.expires else None
    if expires is not None and expires < date.today():
        print(f"Warning: expiry date {expires.isoformat()} is already in the past; "
              "the exception will be ignored")

    id_column = _id_column(args, config, doc)
    gdf = _load_data(args.data)
    key = resolve_feature(gdf, args.feature, id_column)
    entry = new_entry(args.check, key, args.reason, author=args.author, expires=expires)
    action, index = add_entry(doc, entry)
    if args.id_column:
        doc['id_column'] = args.id_column
    save_exceptions(path, doc)
    print(f"{action.capitalize()} exception #{index}: {args.check} @ {key} in {path}")
    return 0


def _status(entry, today):
    from geolint.core.exceptions import is_expired
    return 'expired' if is_expired(entry, today) else 'active'


def _cmd_list(args) -> int:
    from geolint.core.exceptions import load_exceptions
    config = _load_config(args)
    path = _paths(args, config)
    doc = load_exceptions(path)
    today = date.today()
    items = [{'index': i, 'status': _status(e, today), **e}
             for i, e in enumerate(doc['exceptions'])]
    if args.json:
        print(json.dumps({'file': str(path), 'id_column': doc.get('id_column'),
                          'exceptions': items}, indent=2, default=str))
        return 0
    if not items:
        print(f"No exceptions in {path}")
        return 0
    print(f"{len(items)} exception(s) in {path}:")
    for it in items:
        extra = []
        if it.get('author'):
            extra.append(f"by {it['author']}")
        if it.get('created'):
            extra.append(f"created {it['created']}")
        if it.get('expires'):
            extra.append(f"expires {it['expires']}")
        print(f"  #{it['index']:<3d} [{it['status']:7s}] {it['check_id']} @ {it['feature']}")
        print(f"        reason: {it['reason']}" + (f" ({', '.join(extra)})" if extra else ''))
    return 0


def _cmd_remove(args) -> int:
    from geolint.core.exceptions import (
        KEY_PREFIXES, load_exceptions, remove_entries, resolve_feature, save_exceptions,
    )
    config = _load_config(args)
    path = _paths(args, config)
    if not path.exists():
        print(f"Error: exceptions file not found: {path}")
        return 1
    doc = load_exceptions(path)

    if args.index is None and args.check is None and args.feature is None:
        print("Error: give --index N, or --check and/or --feature")
        return 1
    feature = args.feature
    if feature is not None and not str(feature).startswith(KEY_PREFIXES):
        if not args.data:
            print("Error: --feature without a key prefix (id:, geom:, row:) needs --data "
                  "to resolve a row number or id value")
            return 1
        feature = resolve_feature(_load_data(args.data), feature, _id_column(args, config, doc))
    removed = remove_entries(doc, index=args.index, check_id=args.check, feature=feature)
    if not removed:
        print("No matching exceptions; nothing removed.")
        return 1
    save_exceptions(path, doc)
    for e in removed:
        print(f"Removed: {e['check_id']} @ {e['feature']}")
    return 0


def _cmd_prune(args) -> int:
    from geolint.core.exceptions import apply_exceptions, load_exceptions, save_exceptions
    from geolint.core.validation import is_remote, run_validation

    config = _load_config(args)
    path = _paths(args, config)
    if not path.exists():
        print(f"Error: exceptions file not found: {path}")
        return 1
    doc = load_exceptions(path)
    source = args.data if is_remote(args.data) else Path(args.data)
    if not is_remote(args.data) and not Path(args.data).exists():
        print(f"Error: input not found: {args.data}")
        return 1
    report, gdf = run_validation(source, config=config, workers=args.workers)
    if report.get('validation', {}).get('status') == 'error':
        print(report['errors'][0] if report.get('errors') else "Failed to load dataset")
        return 1
    _, summary = apply_exceptions(report.get('findings', []), doc['exceptions'], gdf,
                                  report=report, config=config)
    drop = {s['index']: s.get('stale_reason', 'stale') for s in summary['stale']}
    if args.expired:
        for s in summary['expired']:
            drop.setdefault(s['index'], 'expired')
    if not drop:
        print("No stale exceptions.")
        return 0
    for i in sorted(drop):
        e = doc['exceptions'][i]
        verb = 'Would remove' if args.dry_run else 'Removed'
        print(f"{verb}: {e['check_id']} @ {e['feature']} ({drop[i]})")
    if not args.dry_run:
        doc['exceptions'] = [e for i, e in enumerate(doc['exceptions']) if i not in drop]
        save_exceptions(path, doc)
        print(f"{len(drop)} exception(s) pruned from {path}")
    return 0


def _cmd_exceptions(args) -> int:
    handler = getattr(args, 'exc_func', None)
    if handler is None:
        args.exc_parser.print_help()
        return 1
    try:
        return handler(args)
    except (ValueError, IndexError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}")
        return 1


def register(subparsers) -> argparse.ArgumentParser:
    """Add the ``exceptions`` command group to the top-level subparsers."""
    p = subparsers.add_parser(
        "exceptions",
        help="Manage per-feature exceptions (accepted flagged features)",
        description="Manage per-feature exceptions stored in .geolint-exceptions.json",
    )
    p.set_defaults(func=_cmd_exceptions, exc_parser=p)
    sub = p.add_subparsers(dest="exceptions_command")

    def common(sp):
        sp.add_argument("--file", default=None, metavar="PATH",
                        help="Exceptions file (default: config [exceptions] file, "
                             "else .geolint-exceptions.json)")
        sp.add_argument("--config", default=None,
                        help="Path to a geolint config; else auto-discovered")

    p_add = sub.add_parser("add", help="Accept one flagged feature for one check")
    p_add.add_argument("data", help="Dataset the feature belongs to")
    p_add.add_argument("--check", required=True, metavar="ID", help="Check id, e.g. slivers")
    p_add.add_argument("--feature", required=True, metavar="ROW_OR_KEY",
                       help="0-based row number, id value (with --id-column), or a full key")
    p_add.add_argument("--reason", required=True, help="Why this feature is acceptable")
    p_add.add_argument("--author", default=None, help="Who accepted it")
    p_add.add_argument("--expires", default=None, metavar="YYYY-MM-DD",
                       help="Last day the exception applies")
    p_add.add_argument("--id-column", default=None,
                       help="Key features by this column instead of a geometry hash")
    common(p_add)
    p_add.set_defaults(exc_func=_cmd_add)

    p_list = sub.add_parser("list", help="List exceptions")
    p_list.add_argument("--json", action="store_true", help="Print JSON")
    common(p_list)
    p_list.set_defaults(exc_func=_cmd_list)

    p_rm = sub.add_parser("remove", help="Remove exceptions")
    p_rm.add_argument("--index", type=int, default=None, help="Index shown by 'list'")
    p_rm.add_argument("--check", default=None, metavar="ID", help="Remove entries for this check")
    p_rm.add_argument("--feature", default=None, metavar="ROW_OR_KEY",
                      help="Stored key, or a row number / id value together with --data")
    p_rm.add_argument("--data", default=None, help="Dataset used to resolve --feature")
    p_rm.add_argument("--id-column", default=None, help="Id column for resolving --feature")
    common(p_rm)
    p_rm.set_defaults(exc_func=_cmd_remove)

    p_prune = sub.add_parser("prune", help="Drop exceptions that no longer match a flagged feature")
    p_prune.add_argument("data", help="Dataset to validate")
    p_prune.add_argument("--expired", action="store_true", default=False,
                         help="Also drop expired exceptions")
    p_prune.add_argument("--dry-run", action="store_true", default=False,
                         help="Show what would be removed without writing")
    p_prune.add_argument("--workers", type=int, default=1, help="Processes for pairwise checks")
    common(p_prune)
    p_prune.set_defaults(exc_func=_cmd_prune)
    return p

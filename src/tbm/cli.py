"""``tbm`` command line."""

from __future__ import annotations

import argparse
import sys

from .config import Settings
from .pipeline import Pipeline, run_all
from .source import SourceError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tbm", description="X bookmarks -> organized notes (Fortress Notes / Obsidian)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="fetch, enrich, summarize, organize and export (the usual command)")
    run.add_argument("--refresh", action="store_true", help="re-enrich bookmarks already enriched")
    run.add_argument("--regroup", action="store_true", help="design the folders from scratch")
    run.add_argument("--no-fetch", action="store_true", help="work from the archive only (no X requests for the list)")
    run.add_argument(
        "--backup", action="store_true", help="also write the Markdown vault + index.html (for use without Fortress)"
    )
    fe = sub.add_parser("fetch", help="fetch new bookmarks from X into the archive")
    fe.add_argument("--full", action="store_true", help="re-read the whole list (e.g. after moving bookmarks between X folders)")
    en = sub.add_parser("enrich", help="unroll threads, resolve quotes, fetch links and pictures")
    en.add_argument("--refresh", action="store_true")
    dg = sub.add_parser("digest", help="summarize and title each bookmark with the LLM")
    dg.add_argument("--redo", action="store_true", help="summarize everything again (e.g. after changing LLM_MODEL)")
    org = sub.add_parser("organize", help="group bookmarks into folders (new ones go into existing folders)")
    org.add_argument("--regroup", action="store_true", help="design the folders from scratch")
    ex = sub.add_parser("export", help="write the Fortress import file and/or Markdown vault")
    ex.add_argument(
        "--format",
        choices=["fortress", "markdown", "html", "all"],
        default="fortress",
        help="fortress (default): the .zip to import; all: also the Markdown/HTML backup",
    )
    ub = sub.add_parser("unbookmark", help="remove exported bookmarks from your X bookmarks")
    ub.add_argument("--yes", action="store_true", help="actually do it (otherwise only says how many)")
    tg = sub.add_parser("tag", help="correct or add kinds / places / topics for bookmarks (saved in tags.toml)")
    tg.add_argument("refs", nargs="+", help="tweet ids or x.com status URLs")
    tg.add_argument("--kind", action="append", dest="kinds", help="set the kinds (repeatable; replaces the automatic ones)")
    tg.add_argument("--place", action="append", dest="places", help='set the places, e.g. "Kyoto, Japan" (repeatable)')
    tg.add_argument("--add-topic", action="append", default=[], dest="add")
    tg.add_argument("--remove-topic", action="append", default=[], dest="remove")
    tg.add_argument("--clear", action="store_true", help="drop earlier manual changes for these bookmarks first")
    sub.add_parser("tags", help="list kinds, places and topics with counts")
    sub.add_parser("status", help="counts of what's in the archive")
    args = ap.parse_args(argv)

    settings = Settings.load()
    p = Pipeline(settings)
    try:
        if args.cmd == "run":
            run_all(settings, refresh=args.refresh, regroup=args.regroup, skip_fetch=args.no_fetch, backup=args.backup)
        elif args.cmd == "fetch":
            p.fetch(full=args.full)
        elif args.cmd == "enrich":
            p.enrich(args.refresh)
        elif args.cmd == "digest":
            p.digest(args.redo)
        elif args.cmd == "organize":
            p.organize(args.regroup)
        elif args.cmd == "export":
            p.export(formats=("fortress", "markdown", "html") if args.format == "all" else (args.format,))
        elif args.cmd == "unbookmark":
            p.unbookmark(args.yes)
        elif args.cmd == "tag":
            p.tag(args.refs, args.kinds, args.places, args.add, args.remove, args.clear)
        elif args.cmd == "tags":
            p.list_facets()
        elif args.cmd == "status":
            p.status()
    except SourceError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved, run the same command again to continue.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

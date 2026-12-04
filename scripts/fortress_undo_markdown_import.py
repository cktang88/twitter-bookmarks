"""Move to Fortress's Trash the notes made by importing out/vault as Markdown files.

Fortress's Markdown import puts every file into one folder (it ignores subfolders),
so importing out/vault gives a flat pile in All Notes. The import that keeps the
folders is out/x-bookmarks.fortress.zip (File › Import › Notes Package (.zip)…). Run
this first so you don't end up with every note twice.

Only notes that came from a Markdown import AND whose title is one of out/vault's
notes are touched; they go to the Trash (restorable until you empty it).

    1. Quit Fortress Notes (the app's backend needs a token you don't have).
    2. In fortress-notes:   ./start.sh --backend        (leave it running)
    3. In twitter-bookmarks: uv run python scripts/fortress_undo_markdown_import.py
       (a dry run: says what it would trash), then again with --yes.
    4. Stop the backend (Ctrl-C), open Fortress: File › Import › Notes Package (.zip)….
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx


def vault_titles(vault: Path) -> set[str]:
    titles = set()
    for path in vault.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        title = path.stem
        if text.startswith("---\n"):
            for line in text.split("\n---", 1)[0].splitlines()[1:]:
                if line.startswith("title:"):
                    raw = line[len("title:") :].strip()
                    try:
                        title = json.loads(raw) if raw.startswith('"') else raw.strip("'")
                    except json.JSONDecodeError:
                        title = raw
                    break
        titles.add(" ".join(str(title).split()))
    return titles


def documents(items: list[dict]):
    for item in items:
        if item.get("kind") == "folder":
            yield from documents(item.get("children") or [])
        else:
            yield item


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--vault", type=Path, default=Path("out/vault"), help="the vault you imported (default: out/vault)")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Fortress backend (default: ./start.sh --backend)")
    ap.add_argument("--yes", action="store_true", help="actually move them to the Trash")
    args = ap.parse_args()

    if not args.vault.is_dir():
        print(f"No vault at {args.vault}: pass --vault <the folder you imported>.", file=sys.stderr)
        return 2
    titles = vault_titles(args.vault)
    headers = {"X-Fortress-Token": os.environ["FORTRESS_TOKEN"]} if os.environ.get("FORTRESS_TOKEN") else {}
    with httpx.Client(base_url=args.url, headers=headers, timeout=60) as http:
        try:
            nav = http.get("/api/navigation")
        except httpx.ConnectError:
            print(f"Nothing answers at {args.url}. Quit Fortress, then run ./start.sh --backend in fortress-notes.",
                  file=sys.stderr)
            return 2
        if nav.status_code == 401:
            print("The backend wants the app's token: quit Fortress and use ./start.sh --backend instead.", file=sys.stderr)
            return 2
        nav.raise_for_status()
        docs = list(documents(nav.json()["items"]))
        doomed = [d for d in docs if d.get("source") == "markdown_import" and " ".join(d["title"].split()) in titles]
        print(f"{len(titles)} notes in {args.vault}; {len(doomed)} of Fortress's {len(docs)} notes came from importing them.")
        for d in doomed[:5]:
            print(f"  - {d['title']}")
        if len(doomed) > 5:
            print(f"  … and {len(doomed) - 5} more")
        if not args.yes:
            print("Dry run: nothing changed. Run again with --yes to move them to the Trash.")
            return 0
        failed = 0
        for i, d in enumerate(doomed, 1):
            r = http.delete(f"/api/block-documents/{d['id']}")
            failed += r.status_code not in (204, 404)
            if i % 100 == 0 or i == len(doomed):
                print(f"  {i}/{len(doomed)} moved to the Trash")
        print(f"Done{f' ({failed} failed)' if failed else ''}. They're in Fortress's Trash (restorable until you empty it).")
        return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

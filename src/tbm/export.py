"""Writers.

* ``fortress``: a Fortress Notes manifest zip (``manifest.json`` + ``assets/``),
  the format of fortress-notes' OneNote importer (format version 1). Import it
  with File › Import › From OneNote… › Import a file (or ``POST /api/import/onenote``).
  Folders become nested folders, notes keep their pictures, source URL and date,
  and re-importing a newer export refreshes notes in place (notes you edited in
  Fortress are left alone). Fortress then adds search and related notes itself.
* ``markdown`` + ``html`` (the backup for anyone not using Fortress): an
  Obsidian-style vault, and an ``index.html`` in it to browse and search the
  folders as cards — one self-contained file, no server.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .document import build_hub, build_note, page_guid
from .facets import Facets, Hub
from .grouping import Node
from .models import Bookmark
from .store import Store

_MIME = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp", "gif": "image/gif"}


def _blocks_text(blocks: list[dict]) -> int:
    return sum(len(b.get("text") or "") for b in blocks)


def _assets_in(blocks: list[dict]) -> list[str]:
    out = []
    for b in blocks:
        for key in ("asset", "thumbnail_asset"):
            if b.get(key):
                out.append(b[key])
    return out


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Corpus:
    """Everything the writers need, computed once."""

    def __init__(self, bookmarks: list[Bookmark], tree: Node, facets: Facets | None = None):
        self.by_id = {b.id: b for b in bookmarks}
        self.tree = tree
        self.facets = facets or Facets()
        self.titles = {b.id: (b.digest.title if b.digest else b.post.text[:80] or f"Post {b.id}") for b in bookmarks}
        self.folder = {m: " › ".join(path) for path, leaf in tree.leaves() for m in leaf.members}
        self.notes = {b.id: self._note(b) for b in bookmarks}
        self.hub_notes = {
            k: build_hub(h, [self.by_id[m] for m in h.members if m in self.by_id], self.titles, self.folder)
            for k, h in self.facets.hubs.items()
        }
        self.md_paths: dict[str, str] = {}  # set by write_markdown: id -> path relative to the vault

    def _note(self, b: Bookmark, native_kinds: bool = False) -> list[dict]:
        f = self.facets
        hubs = f.hubs_of(b.id)
        with_hub = {h.label for h in hubs}
        rare = [t for t in f.topics.get(b.id, []) if t not in with_hub]
        kinds = self.kinds(b.id) if native_kinds else None
        return build_note(b, hubs, f.creator.get(b.id, ""), rare, kinds)

    def kinds(self, bookmark_id: str) -> list[str]:
        """The bookmark's kinds, without the default "Post"."""
        return [k for k in self.facets.kinds.get(bookmark_id, []) if k != "Post"]

    def fortress_note(self, bookmark_id: str) -> list[dict]:
        """The note as Fortress gets it: kinds are Fortress's own (sidebar, Kind menu,
        ``kind:`` search), so the note names them without linking kind hubs."""
        return self._note(self.by_id[bookmark_id], native_kinds=True)

    def ordered(self, members: list[str]) -> list[Bookmark]:
        bms = [self.by_id[m] for m in members if m in self.by_id]
        return sorted(bms, key=lambda b: b.post.created_at, reverse=True)


# --- Fortress manifest --------------------------------------------------------------------


def _page(bm: Bookmark, blocks: list[dict], title: str, order: int, path: list[str], kinds: list[str]) -> dict:
    guid = page_guid(bm.id)
    created = bm.post.created_at or _now()
    return {
        "id": guid,
        "link_target_id": guid,
        "title": title,
        "title_derived": False,
        "level": 0,
        "parent_id": None,
        "order": order,
        "created": created,
        "updated": created,
        "author": f"@{bm.post.handle}" if bm.post.handle else None,
        "source_path": [*path, title],
        "source_url": bm.post.url,
        "height": None,
        "items": [
            {
                "id": "i0",
                "kind": "outline",
                "x": 0.0,
                "y": 0.0,
                "width": None,
                "width_set_by_user": False,
                "est_width": 0.0,
                "est_height": 0.0,
                "is_background": False,
                "source_url": None,
                "blocks": blocks,
            }
        ],
        "layout": [{"kind": "item", "item": "i0"}],
        "stats": {"blocks": len(blocks), "text_chars": _blocks_text(blocks)},
        "x_bookmark": {"id": bm.id, "handle": bm.post.handle, "url": bm.post.url},
        # Fortress note kinds (an optional manifest page field: fortress-onenote SCHEMA.md).
        **({"kinds": kinds} if kinds else {}),
    }


def _hub_page(hub: Hub, blocks: list[dict], order: int, path: list[str], corpus: Corpus) -> dict:
    dates = sorted(corpus.by_id[m].post.created_at for m in hub.members if m in corpus.by_id and corpus.by_id[m].post.created_at)
    created = dates[0] if dates else _now()
    return {
        "id": hub.guid,
        "link_target_id": hub.guid,
        "title": hub.label,
        "title_derived": False,
        "level": 0,
        "parent_id": None,
        "order": order,
        "created": created,
        "updated": dates[-1] if dates else created,
        "author": None,
        "source_path": [*path, hub.label],
        "source_url": None,
        "height": None,
        "items": [
            {
                "id": "i0",
                "kind": "outline",
                "x": 0.0,
                "y": 0.0,
                "width": None,
                "width_set_by_user": False,
                "est_width": 0.0,
                "est_height": 0.0,
                "is_background": False,
                "source_url": None,
                "blocks": blocks,
            }
        ],
        "layout": [{"kind": "item", "item": "i0"}],
        "stats": {"blocks": len(blocks), "text_chars": _blocks_text(blocks)},
    }


def _index_group(corpus: Corpus, path: list[str]) -> dict | None:
    """The "Index" folder: hub notes "By place" (Kyoto, Japan…) and "By topic" (AI…).
    Kinds need no hubs in Fortress: they are its own (Kinds in the sidebar)."""
    here = [*path, "Index"]
    sections = []
    for group, name in (("Places", "By place"), ("Topics", "By topic")):
        hubs = sorted((h for h in corpus.facets.hubs.values() if h.group == group), key=lambda h: (-len(h.members), h.label))
        if not hubs:
            continue
        pages = [_hub_page(h, corpus.hub_notes[h.key], i, [*here, name], corpus) for i, h in enumerate(hubs)]
        sections.append(
            {
                "kind": "section",
                "id": f"tbm-index-{group.lower()}",
                "file_identity": None,
                "name": name,
                "color": None,
                "path": [*here, name],
                "in_toc": True,
                "pages": pages,
                "warnings": [],
            }
        )
    if not sections:
        return None
    return {
        "kind": "section_group",
        "id": "tbm-index",
        "file_identity": None,
        "name": "Index",
        "path": here,
        "children": sections,
    }


def write_fortress(corpus: Corpus, store: Store, out: Path, notebook_name: str) -> dict:
    """Write ``out`` (a .zip). Returns a small report."""
    assets: dict[str, dict] = {}
    pages_total = 0
    sections = 0

    def entry(node: Node, path: list[str]) -> dict:
        nonlocal pages_total, sections
        name = node.name or "Bookmarks"
        here = [*path, name]
        if node.is_leaf:
            sections += 1
            pages = []
            for order, bm in enumerate(corpus.ordered(node.members)):
                blocks = corpus.fortress_note(bm.id)
                for a in _assets_in(blocks):
                    assets.setdefault(a, {})
                pages.append(_page(bm, blocks, corpus.titles[bm.id], order, here, corpus.kinds(bm.id)))
            pages_total += len(pages)
            return {
                "kind": "section",
                "id": f"tbm-{node.id}",
                "file_identity": None,
                "name": name,
                "color": None,
                "path": here,
                "in_toc": True,
                "pages": pages,
                "warnings": [],
            }
        return {
            "kind": "section_group",
            "id": f"tbm-{node.id}",
            "file_identity": None,
            "name": name,
            "path": here,
            "children": [entry(c, here) for c in node.children],
        }

    root = corpus.tree
    children = [entry(c, [notebook_name]) for c in root.children] if not root.is_leaf else [entry(root, [notebook_name])]
    index = _index_group(corpus, [notebook_name])
    if index:
        children.append(index)
        sections += len(index["children"])
        pages_total += sum(len(c["pages"]) for c in index["children"])

    asset_bytes = 0
    for name in list(assets):
        path = store.media_path(name)
        if not path.exists():
            del assets[name]
            continue
        data = path.read_bytes()
        ext = name.rsplit(".", 1)[-1]
        assets[name] = {
            "path": f"assets/{name}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "mime": _MIME.get(ext, "application/octet-stream"),
            "ext": ext,
        }
        asset_bytes += len(data)

    manifest = {
        "format": "fortress-onenote-manifest",
        "format_version": 1,
        "generator": {"name": "twitter-bookmarks", "version": __version__, "parser": "twitter-cli"},
        "units": {"text_offsets": "code_points", "geometry": "half_inch", "px_per_geometry_unit": 48.0},
        "input": {"kind": "directory", "name": "x-bookmarks"},
        "notebooks": [
            {
                "id": "x-bookmarks",
                "file_identity": None,
                "name": notebook_name,
                "color": None,
                "source_kind": "x_bookmarks",
                "source_path": "",
                "children": children,
                "report": {
                    "counts": {"pages": pages_total, "sections": sections},
                    "tags_by_label": {},
                    "warnings": [],
                    "failed_sections": [],
                    "missing_data": [],
                    "layout_notes": [],
                },
            }
        ],
        "assets": assets,
        "report": {
            "export_errors": [],
            "input_warnings": [],
            "skipped": [],
            "notebooks": 1,
            "sections": sections,
            "sections_failed": 0,
            "pages": pages_total,
            "assets": len(assets),
            "assets_bytes": asset_bytes,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        # "format" must be near the start: Fortress sniffs the first 4 KB for it.
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        for name in assets:
            z.write(store.media_path(name), f"assets/{name}", compress_type=zipfile.ZIP_STORED)
    tmp.replace(out)
    return {"pages": pages_total, "sections": sections, "assets": len(assets), "bytes": out.stat().st_size}


# --- Markdown vault -----------------------------------------------------------------------

_UNSAFE = re.compile(r'[\\/:*?"<>|#^\[\]]+')


def _file_stem(title: str) -> str:
    stem = _UNSAFE.sub(" ", title).strip(" .")
    return re.sub(r"\s+", " ", stem)[:100] or "Untitled"


def _escape(text: str) -> str:
    return re.sub(r"([*_`\[\]<>])", r"\\\1", text)


def _inline(block: dict, names: dict[str, str]) -> str:
    text = block.get("text") or ""
    marks = block.get("marks") or []
    links = sorted((m for m in marks if m["type"] == "link"), key=lambda m: m["start"])
    bold = [(m["start"], m["end"]) for m in marks if m["type"] == "bold"]
    italic = [(m["start"], m["end"]) for m in marks if m["type"] == "italic"]
    out, pos = [], 0

    def styled(seg: str, a: int, b: int) -> str:
        s = _escape(seg)
        if any(x <= a and b <= y for x, y in bold) and s.strip():
            s = f"**{s}**"
        if any(x <= a and b <= y for x, y in italic) and s.strip():
            s = f"*{s}*"
        return s

    for m in links:
        if m["start"] < pos:
            continue
        out.append(styled(text[pos : m["start"]], pos, m["start"]))
        label = text[m["start"] : m["end"]]
        if m.get("note_ref") in names:
            target = names[m["note_ref"]]
            out.append(f"[[{target}]]" if target == label else f"[[{target}|{label}]]")
        elif label == m["href"]:
            out.append(label)
        else:
            out.append(f"[{styled(label, m['start'], m['end'])}](<{m['href']}>)")
        pos = m["end"]
    out.append(styled(text[pos:], pos, len(text)))
    return "".join(out)


def _markdown(blocks: list[dict], names: dict[str, str], assets: str = "assets/") -> str:
    lines: list[str] = []
    prev = ""
    for b in blocks:
        indent = b.get("indent", 0)
        quote = "> " * indent
        kind = b["type"]
        if prev == "list_item" and kind != "list_item":
            lines.append("")
        prev = kind
        if kind == "heading":
            lines += [f"{quote}{'#' * b.get('level', 2)} {_inline(b, names)}", quote.rstrip()]
        elif kind == "list_item":
            lines.append(f"{quote}- {_inline(b, names)}")
        elif kind == "quote":
            lines += [f"{'> ' * (indent + 1)}{_inline(b, names)}", "> " * (indent + 1)]
        elif kind == "paragraph":
            body = _inline(b, names).replace("\n", f"  \n{quote}")
            lines += [f"{quote}{body}", quote.rstrip()]
        elif kind == "image":
            alt = (b.get("alt_text") or "").replace("]", " ").replace("\n", " ")
            lines += [f"{quote}![{alt}]({assets}{b['asset']})", quote.rstrip()]
        elif kind == "embed":
            if b.get("thumbnail_asset"):
                lines += [
                    f"{quote}[![{b.get('alt_text') or 'Video'}]({assets}{b['thumbnail_asset']})](<{b['url']}>)",
                    quote.rstrip(),
                ]
            else:
                lines += [f"{quote}[{b.get('alt_text') or 'Video'}](<{b['url']}>)", quote.rstrip()]
    text = "\n".join(lines)
    return re.sub(r"\n(?:>? ?\n){2,}", "\n\n", text).strip() + "\n"


def write_markdown(corpus: Corpus, store: Store, out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)
    names: dict[str, str] = {}  # bookmark id / hub key -> note name (unique across the vault)
    used: set[str] = set()
    hubs = sorted(corpus.facets.hubs.values(), key=lambda h: ["Kinds", "Places", "Topics"].index(h.group))
    for key, title in [*((h.key, h.label) for h in hubs), *corpus.titles.items()]:
        stem, n = _file_stem(title), 2
        base = stem
        while stem.lower() in used:
            stem, n = f"{base} {n}", n + 1
        used.add(stem.lower())
        names[key] = stem

    def tags(bid: str) -> list[str]:
        f = corpus.facets
        out = [f"kind/{_tag(k)}" for k in f.kinds.get(bid, []) if k != "Post"]
        return out + [f"place/{_tag(p)}" for p in f.places.get(bid, [])] + [f"topic/{_tag(t)}" for t in f.topics.get(bid, [])]

    def rec(node: Node, folder: Path) -> None:
        if node.is_leaf:
            folder.mkdir(parents=True, exist_ok=True)
            for bm in corpus.ordered(node.members):
                blocks = corpus.notes[bm.id]
                front = {
                    "title": corpus.titles[bm.id],
                    "created": bm.post.created_at,
                    "source": bm.post.url,
                    "author": f"@{bm.post.handle}",
                    "tags": tags(bm.id),
                }
                head = "---\n" + "".join(f"{k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in front.items() if v) + "---\n\n"
                corpus.md_paths[bm.id] = (folder / f"{names[bm.id]}.md").relative_to(out).as_posix()
                (folder / f"{names[bm.id]}.md").write_text(
                    head + _markdown(blocks, names, "../" * len(folder.relative_to(out).parts) + "assets/"), encoding="utf-8"
                )
                for a in _assets_in(blocks):
                    src = store.media_path(a)
                    if src.exists() and not (out / "assets" / a).exists():
                        shutil.copyfile(src, out / "assets" / a)
            return
        for c in node.children:
            rec(c, folder / _file_stem(c.name or "Bookmarks"))

    rec(corpus.tree, out)
    for hub in corpus.facets.hubs.values():
        folder = out / "Index" / {"Kinds": "By kind", "Places": "By place"}.get(hub.group, "By topic")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{names[hub.key]}.md").write_text(
            f"---\ntitle: {json.dumps(hub.label)}\n---\n\n" + _markdown(corpus.hub_notes[hub.key], names), encoding="utf-8"
        )
    return {"notes": len(corpus.by_id), "hubs": len(corpus.facets.hubs), "dir": str(out)}


def _tag(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower().replace("&", "and")).strip("-")


# --- HTML (browse and search the backup) --------------------------------------------------


def _copy_assets(store: Store, out: Path, names: list[str]) -> None:
    (out / "assets").mkdir(parents=True, exist_ok=True)
    for a in names:
        src, dst = store.media_path(a), out / "assets" / a
        if src.exists() and not dst.exists():
            shutil.copyfile(src, dst)


def write_html(corpus: Corpus, store: Store, out: Path) -> dict:
    """``out/index.html``: folders on the left, bookmarks as cards, instant search."""
    items, assets = [], []

    def thumb(bm: Bookmark) -> str:
        for p in bm.all_posts():
            for m in p.media:
                if m.asset or m.poster_asset:
                    return m.asset or m.poster_asset
        return ""

    def rec(node: Node, path: list[str]) -> dict:
        if node.is_leaf:
            ids = []
            for bm in corpus.ordered(node.members):
                t = thumb(bm)
                if t:
                    assets.append(t)
                d = bm.digest
                items.append(
                    {
                        "id": bm.id,
                        "folder": " › ".join(path),
                        "title": corpus.titles[bm.id],
                        "summary": d.summary if d else bm.post.text[:300],
                        "points": d.key_points if d else [],
                        "author": bm.post.handle,
                        "name": bm.post.name,
                        "date": bm.post.created_at[:10],
                        "url": bm.post.url,
                        "thumb": f"assets/{t}" if t else "",
                        "note": corpus.md_paths.get(bm.id, ""),
                        "thread": len(bm.thread),
                        "links": [{"title": lk.title or lk.url, "url": lk.final_url or lk.url} for lk in bm.links],
                        "text": " ".join(p.text for p in bm.all_posts())[:2000],
                        "kinds": [k for k in corpus.facets.kinds.get(bm.id, []) if k != "Post"],
                        "topics": corpus.facets.topics.get(bm.id, []),
                        "places": corpus.facets.places.get(bm.id, []),
                        "creator": corpus.facets.creator.get(bm.id, ""),
                    }
                )
                ids.append(bm.id)
            return {"name": path[-1] if path else "All", "path": " › ".join(path), "ids": ids}
        return {
            "name": path[-1] if path else "All",
            "path": " › ".join(path),
            "children": [rec(c, [*path, c.name]) for c in node.children],
        }

    tree = rec(corpus.tree, [])
    _copy_assets(store, out, assets)
    facets = [
        {"group": h.group, "label": h.label, "key": h.key, "ids": h.members}
        for h in sorted(
            corpus.facets.hubs.values(), key=lambda h: (["Kinds", "Places", "Topics"].index(h.group), -len(h.members), h.label)
        )
    ]
    data = json.dumps({"tree": tree, "items": items, "facets": facets}, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML.replace("__DATA__", data).replace("__TITLE__", "X Bookmarks")
    path = out / "index.html"
    path.write_text(html, encoding="utf-8")
    return {"path": str(path), "items": len(items)}


_HTML = (Path(__file__).parent / "browse.html").read_text(encoding="utf-8")

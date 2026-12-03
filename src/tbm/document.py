"""One bookmark -> one note, as a flat list of blocks in the Fortress manifest's
block format (tools/fortress-onenote/SCHEMA.md in fortress-notes): ``type``,
``indent``, ``text`` + code-point ``marks``, ``object_id``. The Markdown exporter
renders the same blocks, so both outputs say exactly the same thing.

Every block gets a stable ``object_id`` derived from the bookmark and what the
block is, so re-importing an updated export refreshes the same blocks in place.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from .facets import Hub
from .models import Bookmark, Link, Post

NS = uuid.UUID("5d0a1c2e-7c55-4b1e-9a43-2f1f0b7c3a11")
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+[^\s<>\"').,;:!?\]]")
MAX_LINK_TEXT = 15_000


def page_guid(bookmark_id: str) -> str:
    return "{" + str(uuid.uuid5(NS, f"x-bookmark:{bookmark_id}")).upper() + "}"


def note_link(start: int, end: int, guid: str, title: str, ref: str) -> dict:
    """A link to another page of the export (Fortress turns it into a note link).
    ``note_ref`` (bookmark id or hub key) lets the Markdown writer make a wikilink."""
    return {
        "start": start,
        "end": end,
        "type": "link",
        "href": f"onenote:#page-id={guid}",
        "onenote": {
            "page_id": guid,
            "section_id": None,
            "object_id": None,
            "object_ref": None,
            "section_file": None,
            "page_title": title,
        },
        "note_ref": ref,
    }


def url_marks(text: str, offset: int = 0) -> list[dict]:
    return [
        {"start": m.start() + offset, "end": m.end() + offset, "type": "link", "href": m.group(0)} for m in _URL_RE.finditer(text)
    ]


@dataclass
class NoteBuilder:
    bookmark_id: str
    blocks: list[dict] = field(default_factory=list)
    _keys: set[str] = field(default_factory=set)

    def _oid(self, key: str) -> str:
        n, k = 1, key
        while k in self._keys:
            n += 1
            k = f"{key}#{n}"
        self._keys.add(k)
        return "{" + str(uuid.uuid5(NS, f"{self.bookmark_id}/{k}")).upper() + "}&1"

    def text(self, kind: str, text: str, key: str, indent: int = 0, marks: list[dict] | None = None, **extra) -> None:
        text = text.strip("\n")
        if not text.strip():
            return
        block = {"type": kind, "indent": indent, "text": text, "object_id": self._oid(key)}
        all_marks = sorted((marks if marks is not None else url_marks(text)), key=lambda m: m["start"])
        if all_marks:
            block["marks"] = all_marks
        block.update(extra)
        self.blocks.append(block)

    def paragraphs(self, text: str, key: str, indent: int = 0) -> None:
        for i, para in enumerate(p for p in re.split(r"\n\s*\n", text or "") if p.strip()):
            self.text("paragraph", para, f"{key}/p{i}", indent)

    def image(self, asset: str, alt: str, key: str, indent: int = 0) -> None:
        self.blocks.append(
            {
                "type": "image",
                "indent": indent,
                "asset": asset,
                "data_status": "available",
                "alt_text": alt or None,
                "width": None,
                "height": None,
                "hyperlink": None,
                "is_printout_page": False,
                "printout_page_number": None,
                "is_background": False,
                "original_name": None,
                "original_asset": None,
                "object_id": self._oid(key),
            }
        )

    def embed(self, url: str, thumbnail: str, alt: str, key: str, indent: int = 0) -> None:
        self.blocks.append(
            {
                "type": "embed",
                "indent": indent,
                "url": url,
                "thumbnail_asset": thumbnail or None,
                "alt_text": alt or None,
                "object_id": self._oid(key),
            }
        )


def _byline(p: Post) -> tuple[str, list[dict]]:
    who = f"@{p.handle}" + (f" ({p.name})" if p.name and p.name != p.handle else "")
    text = f"{who} · {p.created_at[:10]}" if p.created_at else who
    return text, [{"start": 0, "end": len(who), "type": "bold"}]


def _media(nb: NoteBuilder, p: Post, indent: int) -> None:
    for i, m in enumerate(p.media):
        key = f"post:{p.id}/media{i}"
        if m.kind == "photo" and m.asset:
            nb.image(m.asset, m.alt, key, indent)
        elif m.kind in ("video", "animated_gif"):
            nb.embed(p.url, m.poster_asset, m.alt or ("GIF" if m.kind == "animated_gif" else "Video"), key, indent)
        else:
            nb.text("paragraph", f"[{m.kind}] {m.url}", key, indent)


def _post_body(nb: NoteBuilder, p: Post, indent: int, depth: int = 0) -> None:
    nb.paragraphs(p.text, f"post:{p.id}", indent)
    if p.article_title or p.article_text:
        nb.text("heading", p.article_title or "X Article", f"post:{p.id}/article", indent, level=3)
        nb.paragraphs(p.article_text, f"post:{p.id}/article", indent)
    _media(nb, p, indent)
    if p.quoted is not None and depth < 4:
        _quote(nb, p.quoted, indent, depth + 1, "Quoting")


def _quote(nb: NoteBuilder, p: Post, indent: int, depth: int, verb: str) -> None:
    line, marks = _byline(p)
    prefix = f"{verb} " if verb else ""
    text = prefix + line
    marks = [{**m, "start": m["start"] + len(prefix), "end": m["end"] + len(prefix)} for m in marks]
    marks.append({"start": 0, "end": len(text), "type": "link", "href": p.url})
    nb.text("quote", text, f"quote:{p.id}", indent, marks=marks, variant="quote")
    _post_body(nb, p, indent + 1, depth)


def _link_section(nb: NoteBuilder, link: Link, i: int) -> None:
    url = link.final_url or link.url
    title = link.title or url
    nb.text(
        "heading", title, f"link:{link.url}", 0, marks=[{"start": 0, "end": len(title), "type": "link", "href": url}], level=3
    )
    meta = " · ".join(x for x in [link.site, link.kind if link.kind != "web" else ""] if x)
    if meta:
        nb.text("paragraph", meta, f"link:{link.url}/meta", 0, marks=[{"start": 0, "end": len(meta), "type": "italic"}])
    if link.error and not link.text:
        nb.text("paragraph", f"Could not be read: {link.error}", f"link:{link.url}/error", 0, marks=[])
        return
    body = link.text
    if len(body) > MAX_LINK_TEXT:
        body = body[:MAX_LINK_TEXT].rsplit(" ", 1)[0] + " …"
    nb.paragraphs(body, f"link:{link.url}/text")


def facet_line(
    nb: NoteBuilder,
    hubs: list[Hub],
    creator: str = "",
    other_topics: list[str] | None = None,
    native_kinds: list[str] | None = None,
) -> None:
    """ "Book · by Nick Bostrom · AI · Future": kinds (bold), creator, places, topics —
    each kind/place/topic links to its hub note. ``native_kinds`` (Fortress, which has
    kinds of its own) are written bold without a hub link."""
    parts: list[tuple[str, Hub | None]]
    if native_kinds is not None:
        parts = [(k, None) for k in native_kinds]
        hubs = [h for h in hubs if h.group != "Kinds"]
    else:
        parts = [(h.short or h.label, h) for h in hubs if h.group == "Kinds"]
    n_kinds = len(parts)
    if creator:
        parts.append((f"by {creator}", None))
    parts += [(h.short or h.label, h) for h in hubs if h.group != "Kinds"]
    parts += [(t, None) for t in other_topics or []]  # too rare for a hub, still searchable
    if not parts:
        return
    text, marks = "", []
    for i, (label, h) in enumerate(parts):
        if i:
            text += " · "
        start = len(text)
        text += label
        if h is not None:
            marks.append(note_link(start, len(text), h.guid, h.label, h.key))
        if i < n_kinds:
            marks.append({"start": start, "end": len(text), "type": "bold"})
    nb.text("paragraph", text, "facets", marks=marks)


def build_hub(hub: Hub, bms: list[Bookmark], titles: dict[str, str], folders: dict[str, str]) -> list[dict]:
    """A hub note: every bookmark with this kind/topic, newest first, linked."""
    nb = NoteBuilder(hub.key)
    n = f"{len(bms)} bookmark{'s' if len(bms) != 1 else ''}"
    intro = {"Kinds": f"{n}: {hub.label.lower()}", "Places": f"{n} in or about {hub.label}"}.get(
        hub.group, f"{n} about {hub.label}"
    )
    nb.text("paragraph", intro + ", newest first.", "intro", marks=[])
    for b in sorted(bms, key=lambda b: b.post.created_at, reverse=True):
        title = titles[b.id]
        tail = f" — @{b.post.handle}" + (f" · {folders[b.id]}" if folders.get(b.id) else "")
        nb.text(
            "list_item",
            title + tail,
            f"item:{b.id}",
            marks=[note_link(0, len(title), page_guid(b.id), title, b.id)],
            list={"ordered": False, "style": "bullet", "marker": "•", "restart": None},
        )
    return nb.blocks


def build_note(
    bm: Bookmark,
    hubs: list[Hub] | None = None,
    creator: str = "",
    other_topics: list[str] | None = None,
    native_kinds: list[str] | None = None,
) -> list[dict]:
    """Blocks for ``bm``. (No "Related" section: Fortress shows related notes itself.)"""
    nb = NoteBuilder(bm.id)
    facet_line(nb, hubs or [], creator, other_topics, native_kinds)
    summary, points = bm.digest_shown()
    if summary:
        nb.text("paragraph", summary, "summary", marks=[])
    if points:
        for i, point in enumerate(points):
            nb.text(
                "list_item",
                point,
                f"point{i}",
                marks=[],
                list={"ordered": False, "style": "bullet", "marker": "•", "restart": None},
            )
    # Where it came from.
    src, marks = _byline(bm.post)
    tail = " · View on X"
    text = src + tail
    marks = marks + [{"start": len(src) + 3, "end": len(text), "type": "link", "href": bm.post.url}]
    if bm.x_folders:
        extra = " · X folder: " + ", ".join(bm.x_folders)
        text += extra
    nb.text("paragraph", text, "source", marks=marks)

    thread = bm.thread or [bm.post]
    nb.text("heading", "Thread" if len(thread) > 1 else "Post", "h:post", level=2, marks=[])
    for p in bm.context:
        _quote(nb, p, 0, 1, "Replying to")
    for i, p in enumerate(thread):
        if len(thread) > 1:
            num = f"{i + 1}/{len(thread)}"
            label = num + (" · bookmarked" if p.id == bm.id and len(thread) > 1 else "")
            nb.text(
                "paragraph",
                label,
                f"post:{p.id}/n",
                marks=[
                    {"start": 0, "end": len(num), "type": "link", "href": p.url},
                    {"start": 0, "end": len(num), "type": "bold"},
                ],
            )
        _post_body(nb, p, 0)
    if bm.linked_posts:
        nb.text("heading", "Linked posts", "h:linked", level=2, marks=[])
        for p in bm.linked_posts:
            _quote(nb, p, 0, 1, "")
    if bm.links:
        nb.text("heading", "Links", "h:links", level=2, marks=[])
        for i, link in enumerate(bm.links):
            _link_section(nb, link, i)
    return nb.blocks

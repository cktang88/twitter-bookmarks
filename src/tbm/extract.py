"""Fetch linked pages and keep their readable text (archival: links rot)."""

from __future__ import annotations

import io
import re

import httpx
import trafilatura

from .models import Link
from .source import host

BOT_UA = "twitter-bookmarks/1.0 (personal bookmark archiver; +https://github.com/cktang88/twitter-bookmarks)"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0 Safari/537.36"
MAX_BYTES = 25 * 1024 * 1024
MAX_TEXT = 40_000
_VIDEO_HOSTS = {"youtube.com", "youtu.be", "vimeo.com"}


def http_client(timeout: float = 25.0) -> httpx.Client:
    return httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
        limits=httpx.Limits(max_connections=16),
    )


def _get(client: httpx.Client, url: str) -> httpx.Response:
    try:
        return _get_once(client, url, None)
    except httpx.HTTPStatusError as exc:
        # Some sites (Wikipedia, ...) refuse browser-looking clients that aren't
        # browsers but welcome an honest, identifiable bot. Try once as one.
        if exc.response.status_code in (403, 429):
            return _get_once(client, url, {"User-Agent": BOT_UA})
        raise


def _get_once(client: httpx.Client, url: str, headers: dict | None) -> httpx.Response:
    with client.stream("GET", url, headers=headers) as r:
        r.raise_for_status()
        chunks, size = [], 0
        for chunk in r.iter_bytes():
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError("response larger than 25 MB")
            chunks.append(chunk)
        r._content = b"".join(chunks)  # noqa: SLF001 - make .content/.text work after streaming
        return r


def _pdf_text(data: bytes) -> tuple[str, str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(io.BytesIO(data))
    try:
        title = str((pdf.get_metadata_dict() or {}).get("Title") or "").strip()
        pages = []
        for i in range(min(len(pdf), 40)):
            page = pdf[i]
            pages.append(page.get_textpage().get_text_range())
            if sum(map(len, pages)) > MAX_TEXT:
                break
        return title, "\n\n".join(pages)
    finally:
        pdf.close()


def _reflow_pdf(text: str) -> str:
    """PDF text has a hard break at every wrapped line and U+FFFE at soft hyphens.
    Join wrapped lines into paragraphs; keep short lines (headings, list items)."""
    text = text.replace("\ufffe\r\n", "").replace("\ufffe\n", "").replace("\ufffe", "").replace("\r\n", "\n")
    lines = text.split("\n")
    widths = sorted(len(ln) for ln in lines if ln.strip())
    wrap = widths[len(widths) * 3 // 4] * 0.7 if widths else 60
    paras: list[str] = []
    cur = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            if cur:
                paras.append(cur)
            cur = ""
            continue
        cur = f"{cur} {ln}" if cur else ln
        if len(ln) < wrap or ln.endswith(":"):
            paras.append(cur)
            cur = ""
    if cur:
        paras.append(cur)
    return "\n\n".join(paras)


_KEEP_WS = re.compile(r"(<(pre|code|script|style|textarea)\b.*?</\2\s*>)", re.S | re.I)


def _normalize_html(page: str) -> str:
    """Apply HTML's own whitespace rule before extraction: a newline inside text is
    a space (outside <pre>/<code>/...), and <br><br> is a paragraph break. Without
    this, hand-written HTML (paulgraham.com and the like) comes out with a line
    break at every source line and no paragraph breaks at all."""
    parts = _KEEP_WS.split(page)
    out = []
    i = 0
    while i < len(parts):
        out.append(re.sub(r"\s*\n\s*", " ", parts[i]))
        if i + 1 < len(parts):
            out.append(parts[i + 1])  # the kept element (group 1); skip group 2 (tag name)
        i += 3
    return re.sub(r"(?:<br\s*/?>\s*){2,}", "</p><p>", "".join(out), flags=re.I)


def _paragraphs(text: str) -> str:
    """trafilatura gives one paragraph per line: make them blank-line separated."""
    return re.sub(r"\n+", "\n\n", text.strip())


def _clip(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", (text or "").replace("\r\n", "\n")).strip()
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT].rsplit(" ", 1)[0] + " …"


def fetch_link(client: httpx.Client, url: str) -> Link:
    link = Link(url=url, site=host(url))
    try:
        r = _get(client, url)
    except Exception as exc:  # noqa: BLE001 - any network/HTTP failure is recorded, not fatal
        link.error = f"{type(exc).__name__}: {exc}"[:300]
        return link
    link.final_url = str(r.url)
    link.site = host(link.final_url) or link.site
    ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
    try:
        if ctype == "application/pdf" or r.content[:5] == b"%PDF-":
            link.kind = "pdf"
            link.title, text = _pdf_text(r.content)
            link.text = _clip(_reflow_pdf(text))
            if not link.title:
                link.title = next((ln.strip() for ln in link.text.splitlines() if ln.strip()), "")[:200]
            return link
        if not ctype.startswith(("text/html", "application/xhtml")):
            link.kind = ctype or "file"
            link.title = link.final_url.rsplit("/", 1)[-1][:200]
            return link
        page = r.text
        meta = trafilatura.extract_metadata(page, default_url=link.final_url)
        link.title = ((meta.title if meta else "") or "").strip()[:300]
        description = ((meta.description if meta else "") or "").strip()
        if link.site in _VIDEO_HOSTS:
            link.kind = "video"
            link.text = _clip(description)
            return link
        normalized = _normalize_html(page)

        def run(**opts) -> str:
            return trafilatura.extract(normalized, url=link.final_url, include_comments=False, **opts) or ""

        text = run(include_tables=True, favor_precision=True)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if lines and sum(ln.lstrip().startswith("|") for ln in lines) > len(lines) / 2:
            # Layout tables (old-school sites, e.g. paulgraham.com) aren't data tables.
            text = run(include_tables=False, favor_precision=True)
        if len(text) < 300:  # precision mode drops short pages (changelogs, issues, toots)
            recall = run(include_tables=False, favor_recall=True)
            if len(recall) > len(text):
                text = recall
        link.text = _clip(_paragraphs(text or description))
        if not link.ok:
            link.error = "no readable text"
    except Exception as exc:  # noqa: BLE001
        link.error = f"parse failed: {type(exc).__name__}: {exc}"[:300]
    return link

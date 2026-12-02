"""Stage 2: turn each bookmarked post into everything it means.

* **Threads are unrolled, not skipped.** The conversation is fetched and the
  author's own reply chain around the bookmarked post (up and down) becomes the
  thread; what it replies to (other people) is kept as context. This is
  structural (reply ids + author ids), so it needs no guessing from the text.
* **Quotes** come with the post; stubs (text only) and quotes of quotes are
  fetched, depth-bounded and cycle-safe.
* **X Articles** (long-form posts) get their full text.
* **Links** are fetched and their readable text kept (web pages, PDFs, videos).
* **Pictures** (and video posters) are downloaded once, content-addressed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import httpx

from .extract import fetch_link, http_client
from .models import Bookmark, Media, Post
from .source import Source, SourceError, is_stub
from .store import Store

MAX_QUOTE_DEPTH = 3
MAX_LINKS = 8
MAX_LINKED_POSTS = 3
MAX_CONTEXT = 4
_EXT = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}


def needs_detail(post: Post) -> bool:
    """Only a reply, or a post that has replies, can be part of a thread."""
    return bool(post.reply_to_id) or post.replies > 0


def unroll(focal: Post, conversation: list[Post]) -> tuple[list[Post], list[Post]]:
    """(thread, context) for ``focal`` within ``conversation`` (any order).

    thread  = the author's consecutive self-replies above and below ``focal``.
    context = what the top of that thread replies to (other authors), oldest first.
    """
    by_id = {p.id: p for p in conversation}
    by_id[focal.id] = focal
    author = focal.author_id or focal.handle

    def same_author(p: Post) -> bool:
        return (p.author_id or p.handle) == author

    up: list[Post] = []
    context: list[Post] = []
    cur = focal
    seen = {focal.id}
    while cur.reply_to_id and cur.reply_to_id in by_id and cur.reply_to_id not in seen:
        parent = by_id[cur.reply_to_id]
        seen.add(parent.id)
        if not context and same_author(parent):
            up.insert(0, parent)
        else:
            context.insert(0, parent)
        cur = parent
    down: list[Post] = []
    cur = focal
    while True:
        kids = [p for p in by_id.values() if p.reply_to_id == cur.id and same_author(p) and p.id not in seen]
        if not kids:
            break
        cur = min(kids, key=lambda p: int(p.id))  # the continuation is the author's first reply
        seen.add(cur.id)
        down.append(cur)
    return [*up, focal, *down], context[-MAX_CONTEXT:]


class Enricher:
    def __init__(self, source: Source, store: Store, concurrency: int = 8):
        self.source = source
        self.store = store
        self.concurrency = concurrency
        self._detail_cache: dict[str, list[Post]] = {}

    def _detail(self, tweet_id: str) -> list[Post]:
        if tweet_id not in self._detail_cache:
            self._detail_cache[tweet_id] = self.source.detail(tweet_id)
        return self._detail_cache[tweet_id]

    def _resolve_quotes(self, post: Post, depth: int = 1, seen: set[str] | None = None) -> None:
        seen = seen if seen is not None else {post.id}
        q = post.quoted
        if q is None or depth > MAX_QUOTE_DEPTH:
            return
        if q.id in seen:
            post.quoted = None
            return
        seen.add(q.id)
        if is_stub(q) or (q.quoted is not None and is_stub(q.quoted)):
            try:
                full = self._detail(q.id)[0]
                post.quoted = q = full
            except (SourceError, IndexError) as exc:
                print(f"    quote {q.id} could not be fetched: {exc}")
        self._resolve_quotes(q, depth + 1, seen)

    def enrich(self, bm: Bookmark, http: httpx.Client) -> None:
        errors: list[str] = []
        focal = bm.post
        # 1. Thread + context
        if needs_detail(focal):
            try:
                conversation = self._detail(focal.id)
                if conversation and conversation[0].id == focal.id:
                    focal = conversation[0]  # the detail payload is the most complete
                    if bm.post.quoted and not focal.quoted:
                        focal.quoted = bm.post.quoted
                bm.thread, bm.context = unroll(focal, conversation)
            except SourceError as exc:
                errors.append(str(exc))
                bm.thread, bm.context = [focal], []
        else:
            bm.thread, bm.context = [focal], []
        bm.post = focal
        # 2. Quotes (for every post we show)
        for p in [*bm.context, *bm.thread]:
            self._resolve_quotes(p)
        # 3. Posts linked by URL in the text
        known = {p.id for p in bm.all_posts()}
        wanted = [pid for p in bm.thread for pid in p.post_links if pid not in known]
        bm.linked_posts = []
        for pid in list(dict.fromkeys(wanted))[:MAX_LINKED_POSTS]:
            try:
                linked = self._detail(pid)[0]
                self._resolve_quotes(linked)
                bm.linked_posts.append(linked)
            except (SourceError, IndexError) as exc:
                errors.append(f"linked post {pid}: {exc}")
        # 4. X Articles
        for p in bm.all_posts():
            if p.article_title and not p.article_text:
                full = self.source.article(p.id)
                if full is not None:
                    p.article_text = full.article_text
                    p.article_title = full.article_title or p.article_title
        # 5. Links
        done = {link.url: link for link in bm.links if link.ok}
        urls = list(dict.fromkeys(u for p in bm.all_posts() for u in p.links))[:MAX_LINKS]
        todo = [u for u in urls if u not in done]
        if todo:
            with ThreadPoolExecutor(min(len(todo), self.concurrency)) as pool:
                fetched = dict(zip(todo, pool.map(lambda u: fetch_link(http, u), todo), strict=False))
        else:
            fetched = {}
        bm.links = [done.get(u) or fetched[u] for u in urls]
        # 6. Media
        for p in bm.all_posts():
            for m in p.media:
                self._download(http, m)
        bm.enriched = True
        bm.enrich_error = "; ".join(errors)[:1000]

    def _download(self, http: httpx.Client, m: Media) -> None:
        def get(url: str) -> str:
            if "pbs.twimg.com/media/" in url and "?" not in url:
                url += "?name=large"
            try:
                r = http.get(url)
                r.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"    media download failed ({url}): {exc}")
                return ""
            ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
            ext = _EXT.get(ctype)
            if ext is None:
                return ""
            return self.store.put_media(r.content, ext)

        if m.kind == "photo" and not m.asset:
            m.asset = get(m.url)
        if m.poster_url and not m.poster_asset:
            m.poster_asset = get(m.poster_url)


def enrich_all(source: Source, store: Store, bookmarks: list[Bookmark], concurrency: int, refresh: bool) -> None:
    todo = [b for b in bookmarks if refresh or not b.enriched]
    if not todo:
        return
    print(f"Enriching {len(todo)} bookmark(s) (threads, quotes, articles, links, pictures)…")
    enricher = Enricher(source, store, concurrency)
    with http_client() as http:
        for i, bm in enumerate(todo, 1):
            print(f"  [{i}/{len(todo)}] @{bm.post.handle} {bm.id}")
            try:
                enricher.enrich(bm, http)
            except Exception as exc:  # noqa: BLE001 - one bad bookmark must not stop the run
                bm.enrich_error = f"{type(exc).__name__}: {exc}"[:1000]
                print(f"    failed: {bm.enrich_error}")
            store.save(bm)
            if len(bm.thread) > 1:
                print(f"    thread of {len(bm.thread)} posts")
            for link in bm.links:
                if link.error:
                    print(f"    link {link.url}: {link.error[:120]}")

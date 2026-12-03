"""Stage 2: turn each bookmarked post into everything it means — in phases, so 600+
bookmarks take minutes, not hours:

1. **X phase (rate-limited, kept small).** Only bookmarks where X can add something
   cost an X request: replies, posts that look like threads (🧵, 1/, "thread"…),
   quote stubs, posts linked by URL, X Articles. A plain post already arrived whole
   in the bookmark list. One page per conversation. If X rate-limits us, the rest
   of the X work waits for the next run (``x_done``) and everything else goes on.
2. **Web phase (parallel, across all bookmarks).** Every linked page and picture of
   every bookmark, deduplicated, fetched by one shared pool with a per-site cap.

What each phase does:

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

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from .extract import fetch_link, http_client
from .models import Bookmark, Post
from .source import RateLimited, Source, SourceError, host, is_stub
from .store import Store

MAX_QUOTE_DEPTH = 3
MAX_LINKS = 8
MAX_LINKED_POSTS = 3
MAX_CONTEXT = 4
_EXT = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/gif": "gif"}


WEB_WORKERS = 24
PER_SITE = 4  # parallel requests to one site at most
_THREADY = re.compile(
    r"🧵|👇|⬇️|\bthread\b|\(1/\d*\)|^\s*1\s*[/.)]|\b1/\d+\b|\(cont(?:inued)?\.?\)|a few thoughts|long post",
    re.IGNORECASE | re.MULTILINE,
)


def needs_detail(post: Post, mode: str = "likely") -> bool:
    """Whether to fetch the post's conversation. ``likely`` (default): replies (their
    context, and the thread above them) and posts that look like a thread's start.
    ``all``: also every post that has replies (an author's self-thread without any
    marker; many more requests). ``off``: never."""
    if mode == "off":
        return False
    if post.reply_to_id or _THREADY.search(post.text or ""):
        return True
    return mode == "all" and post.replies > 0


def needs_x(bm: Bookmark, mode: str = "likely") -> bool:
    """Whether this bookmark needs any X request at all."""
    p = bm.post
    stub = p.quoted is not None and (is_stub(p.quoted) or (p.quoted.quoted is not None and is_stub(p.quoted.quoted)))
    article = bool(p.article_title and not p.article_text)
    return needs_detail(p, mode) or stub or bool(p.post_links) or article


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
    def __init__(self, source: Source, store: Store, thread_mode: str = "likely"):
        self.source = source
        self.store = store
        self.thread_mode = thread_mode
        self._detail_cache: dict[str, list[Post]] = {}
        self.requests = 0

    def _detail(self, tweet_id: str) -> list[Post]:
        if tweet_id not in self._detail_cache:
            self.requests += 1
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
            except RateLimited:
                raise
            except (SourceError, IndexError) as exc:
                print(f"    quote {q.id} could not be fetched: {exc}")
        self._resolve_quotes(q, depth + 1, seen)

    def x_part(self, bm: Bookmark) -> None:
        """Thread, context, quotes, linked posts, X Article: whatever needs X.
        Raises RateLimited (the bookmark stays ``x_done = False`` for the next run)."""
        errors: list[str] = []
        focal = bm.post
        bm.thread, bm.context = [focal], []
        if needs_detail(focal, self.thread_mode):
            try:
                conversation = self._detail(focal.id)
                if conversation and conversation[0].id == focal.id:
                    focal = conversation[0]  # the detail payload is the most complete
                    if bm.post.quoted and not focal.quoted:
                        focal.quoted = bm.post.quoted
                bm.thread, bm.context = unroll(focal, conversation)
            except RateLimited:
                raise
            except SourceError as exc:
                errors.append(str(exc))
        bm.post = focal
        for p in [*bm.context, *bm.thread]:
            self._resolve_quotes(p)
        known = {p.id for p in bm.all_posts()}
        wanted = [pid for p in bm.thread for pid in p.post_links if pid not in known]
        bm.linked_posts = []
        for pid in list(dict.fromkeys(wanted))[:MAX_LINKED_POSTS]:
            try:
                linked = self._detail(pid)[0]
                self._resolve_quotes(linked)
                bm.linked_posts.append(linked)
            except RateLimited:
                raise
            except (SourceError, IndexError) as exc:
                errors.append(f"linked post {pid}: {exc}")
        for p in bm.all_posts():
            if p.article_title and not p.article_text:
                full = self.source.article(p.id)
                if full is not None:
                    p.article_text = full.article_text
                    p.article_title = full.article_title or p.article_title
        bm.x_done = True
        bm.enrich_error = "; ".join(errors)[:1000]


class _SiteLimit:
    """At most PER_SITE requests in flight to one site."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sems: dict[str, threading.Semaphore] = {}

    def __call__(self, url: str) -> threading.Semaphore:
        with self._lock:
            return self._sems.setdefault(host(url), threading.Semaphore(PER_SITE))


def _download(http: httpx.Client, store: Store, url: str) -> str:
    if "pbs.twimg.com/media/" in url and "?" not in url:
        url += "?name=large"
    try:
        r = http.get(url)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        return f"!{exc}"
    ext = _EXT.get(r.headers.get("content-type", "").split(";")[0].strip().lower())
    return store.put_media(r.content, ext) if ext else "!not a picture"


def _wanted(bm: Bookmark) -> tuple[list[str], list[str]]:
    """(link urls, picture urls) still to fetch for ``bm``."""
    done = {link.url for link in bm.links if link.ok}
    links = [u for u in list(dict.fromkeys(u for p in bm.all_posts() for u in p.links))[:MAX_LINKS] if u not in done]
    pics = []
    for p in bm.all_posts():
        for m in p.media:
            if m.kind == "photo" and not m.asset:
                pics.append(m.url)
            if m.poster_url and not m.poster_asset:
                pics.append(m.poster_url)
    return links, list(dict.fromkeys(pics))


def _finish(bm: Bookmark, links: dict, media: dict[str, str]) -> None:
    have = {link.url: link for link in bm.links if link.ok}
    urls = list(dict.fromkeys(u for p in bm.all_posts() for u in p.links))[:MAX_LINKS]
    bm.links = [have.get(u) or links[u] for u in urls if u in have or u in links]
    for p in bm.all_posts():
        for m in p.media:
            got = media.get(m.url, "") if m.kind == "photo" and not m.asset else ""
            if got and not got.startswith("!"):
                m.asset = got
            poster = media.get(m.poster_url, "") if m.poster_url and not m.poster_asset else ""
            if poster and not poster.startswith("!"):
                m.poster_asset = poster
    bm.enriched = True


def web_phase(store: Store, bms: list[Bookmark], workers: int = WEB_WORKERS, label: str = "") -> None:
    """Every link and picture of ``bms``, deduplicated, in one parallel pass. Each
    bookmark is saved as soon as its own links and pictures are in, so stopping
    (Ctrl-C) loses at most what was in flight."""
    wanted = {bm.id: _wanted(bm) for bm in bms}
    users: dict[tuple[str, str], list[Bookmark]] = {}
    remaining: dict[str, int] = {}
    for bm in bms:
        links, pics = wanted[bm.id]
        keys = [("link", u) for u in links] + [("media", u) for u in pics]
        remaining[bm.id] = len(keys)
        for key in keys:
            users.setdefault(key, []).append(bm)
    links_out: dict[str, object] = {}
    media_out: dict[str, str] = {}
    for bm in bms:  # nothing to fetch: done already
        if not remaining[bm.id]:
            _finish(bm, links_out, media_out)
            store.save(bm)
    if not users:
        return
    n_links = sum(1 for k in users if k[0] == "link")
    print(f"Fetching {n_links} linked page(s) and {len(users) - n_links} picture(s){label}, {workers} at a time…")
    limit = _SiteLimit()
    started = time.monotonic()
    with http_client() as http:
        pool = ThreadPoolExecutor(workers)

        def get(key: tuple[str, str]):
            kind, u = key
            with limit(u):
                return fetch_link(http, u) if kind == "link" else _download(http, store, u)

        futures = {pool.submit(get, key): key for key in users}
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                key = futures[fut]
                (links_out if key[0] == "link" else media_out)[key[1]] = fut.result()
                for bm in users[key]:
                    remaining[bm.id] -= 1
                    if remaining[bm.id] == 0:
                        _finish(bm, links_out, media_out)
                        store.save(bm)
                if i % 100 == 0 or i == len(futures):
                    print(f"  {i}/{len(futures)} ({time.monotonic() - started:.0f}s)")
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # stop now; saved bookmarks stay saved
            raise
        pool.shutdown(wait=True)
    bad_links = sum(1 for v in links_out.values() if getattr(v, "error", ""))
    bad_media = sum(1 for v in media_out.values() if v.startswith("!"))
    print(f"  done in {time.monotonic() - started:.0f}s: {bad_links} link(s) and {bad_media} picture(s) couldn't be read")


def _x_phase(source: Source, store: Store, x_todo: list[Bookmark], thread_mode: str, stop: threading.Event) -> None:
    enricher = Enricher(source, store, thread_mode)
    for i, bm in enumerate(x_todo, 1):
        if stop.is_set():
            return
        try:
            enricher.x_part(bm)
        except RateLimited as exc:
            print(
                f"  X is rate-limiting ({exc}). {len(x_todo) - i + 1} bookmark(s) will be asked about on the next"
                " run; carrying on with everything else."
            )
            return
        except Exception as exc:  # noqa: BLE001 - one bad bookmark must not stop the run
            bm.enrich_error = f"{type(exc).__name__}: {exc}"[:1000]
            bm.x_done = True
        store.save(bm)
        if i % 10 == 0 or i == len(x_todo):
            print(f"  X: {i}/{len(x_todo)} bookmark(s), {enricher.requests} request(s)")


def enrich_all(
    source: Source, store: Store, bookmarks: list[Bookmark], concurrency: int, refresh: bool, thread_mode: str = "likely"
) -> None:
    todo = [b for b in bookmarks if refresh or not b.enriched or not b.x_done]
    if not todo:
        return
    # X work (serial: X rate-limits it) runs alongside the downloads of every bookmark
    # that doesn't need X; then the X ones' downloads (their threads add links).
    x_todo = [b for b in todo if (refresh or not b.x_done) and needs_x(b, thread_mode)]
    x_ids = {b.id for b in x_todo}
    for b in todo:
        if (refresh or not b.x_done) and b.id not in x_ids:
            b.thread, b.context, b.x_done = [b.post], [], True
    workers = max(8, concurrency * 3)
    x_thread = None
    stop = threading.Event()
    if x_todo:
        print(
            f"Asking X about {len(x_todo)} of {len(todo)} bookmark(s) (replies, likely threads, quotes, linked posts); "
            "the rest came complete with the bookmark list…"
        )
        x_thread = threading.Thread(target=_x_phase, args=(source, store, x_todo, thread_mode, stop), daemon=True)
        x_thread.start()
    try:
        web_phase(store, [b for b in todo if b.id not in x_ids], workers)
        if x_thread is not None:
            while x_thread.is_alive():
                x_thread.join(0.5)
        # (Bookmarks X deferred get their own links and pictures now, the X part next run.)
        web_phase(store, x_todo, workers, " for threads, quotes and linked posts")
    except BaseException:
        stop.set()
        raise
    threads = sum(1 for b in todo if len(b.thread) > 1)
    if threads:
        print(f"  {threads} thread(s) unrolled")

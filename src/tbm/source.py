"""Where tweets come from: X itself (via twitter-cli's client, using your browser
cookies) or a fixture file (offline tests and demos). Both yield ``Post`` objects."""

from __future__ import annotations

import html
import json
import re
from datetime import UTC
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from .models import Media, Post


class SourceError(RuntimeError):
    pass


class RateLimited(SourceError):
    """X said "too many requests": stop asking for now (the work resumes next run)."""


def _is_rate_limit(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None) or (exc.args[0] if exc.args else None)
    return type(exc).__name__ == "RateLimitError" or status == 429 or "rate limit" in str(exc).lower()


class Source(Protocol):
    def bookmarks(self, limit: int = 0, known: set[str] | None = None) -> list[Post]: ...
    def folders(self) -> dict[str, list[str]]: ...  # folder name -> tweet ids
    def detail(self, tweet_id: str) -> list[Post]: ...  # focal post first, then its conversation
    def article(self, tweet_id: str) -> Post | None: ...
    def unbookmark(self, tweet_id: str) -> None: ...


# --- normalising twitter-cli tweets -------------------------------------------------------

_X_HOSTS = {"twitter.com", "x.com"}
_STATUS_RE = re.compile(r"^/(?:[A-Za-z0-9_]{1,20}|i(?:/web)?)/status(?:es)?/(\d+)")
_TCO_RE = re.compile(r"https?://t\.co/[A-Za-z0-9]+")


def host(url: str) -> str:
    try:
        h = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    for prefix in ("www.", "mobile.", "m."):
        if h.startswith(prefix):
            h = h[len(prefix) :]
    return h


def is_x_url(url: str) -> bool:
    return host(url) in _X_HOSTS or host(url) == "t.co"


def status_id(url: str) -> str | None:
    """The tweet id of an x.com/twitter.com status URL, else None."""
    if host(url) not in _X_HOSTS:
        return None
    m = _STATUS_RE.match(urlparse(url).path)
    return m.group(1) if m else None


def clean_text(text: str, urls: list[str]) -> str:
    """Expand t.co links to the tweet's (ordered) expanded URLs; drop the t.co link X
    appends for attached media / quoted posts; unescape HTML entities."""
    text = html.unescape(text or "")
    expanded = list(urls)

    def repl(_m: re.Match) -> str:
        if expanded:
            url = expanded.pop(0)
            # A link to the quoted post (or another status) is shown structurally.
            return "" if status_id(url) else url
        return ""

    text = _TCO_RE.sub(repl, text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def _iso(created_at: str) -> str:
    """twitter-cli gives X's 'Wed Oct 10 20:19:24 +0000 2018' format; make it ISO 8601."""
    from datetime import datetime
    from email.utils import parsedate_to_datetime

    if not created_at:
        return ""
    try:
        return parsedate_to_datetime(created_at).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return created_at


def post_from_tweet(tweet, depth: int = 0) -> Post:
    """twitter_cli.models.Tweet -> Post (recursing into the quoted tweet)."""
    urls = [u for u in (tweet.urls or []) if u]
    quoted = post_from_tweet(tweet.quoted_tweet, depth + 1) if tweet.quoted_tweet and depth < 4 else None
    external = []
    post_links = []
    for u in urls:
        sid = status_id(u)
        if sid:
            if not quoted or sid != quoted.id:
                post_links.append(sid)
        elif not is_x_url(u):
            external.append(u)
    screen = tweet.author.screen_name or "i"
    return Post(
        id=str(tweet.id),
        url=f"https://x.com/{screen}/status/{tweet.id}",
        author_id=str(tweet.author.id or ""),
        handle=tweet.author.screen_name or "",
        name=tweet.author.name or "",
        created_at=_iso(tweet.created_at or ""),
        text=clean_text(tweet.text or "", urls),
        lang=tweet.lang or "",
        media=[
            Media(kind=m.type or "photo", url=m.url, alt=m.alt_text or "", poster_url=m.poster_url or "")
            for m in (tweet.media or [])
            if m.url
        ],
        links=list(dict.fromkeys(external)),
        post_links=list(dict.fromkeys(post_links)),
        article_title=tweet.article_title or "",
        article_text=tweet.article_text or "",
        quoted=quoted,
        reply_to_id=tweet.in_reply_to_status_id or "",
        reply_to_handle=tweet.in_reply_to_screen_name or "",
        conversation_id=tweet.conversation_id or "",
        likes=int(getattr(tweet.metrics, "likes", 0) or 0),
        replies=int(getattr(tweet.metrics, "replies", 0) or 0),
        views=int(getattr(tweet.metrics, "views", 0) or 0),
    )


def is_stub(post: Post) -> bool:
    """A quoted post as the bookmarks endpoint sometimes returns it: text only."""
    return not post.created_at


# --- X ----------------------------------------------------------------------------------


COOKIE_HELP = """\
X needs two cookies from a session you're logged in to. They are never read from
your browser or Keychain; you paste them:

  1. Log in to x.com (a private window is best: logging it out afterwards
     invalidates the cookies).
  2. Open DevTools > Application (Chrome) or Storage (Firefox/Safari) > Cookies
     > https://x.com, and copy the values of `auth_token` and `ct0`.
  3. Put them in .env as TWITTER_AUTH_TOKEN=... and TWITTER_CT0=...,
     or paste them when asked (they're then used for this run only).

They are a full login to your account: keep .env private (it is gitignored)."""


def x_credentials(interactive: bool) -> tuple[str, str]:
    """``(auth_token, ct0)`` from the environment, else typed in (hidden) when interactive."""
    import os
    import sys
    from getpass import getpass

    token = os.environ.get("TWITTER_AUTH_TOKEN", "").strip()
    ct0 = os.environ.get("TWITTER_CT0", "").strip()
    if token and ct0:
        return token, ct0
    if not (interactive and sys.stdin.isatty()):
        raise SourceError("TWITTER_AUTH_TOKEN and TWITTER_CT0 are not set.\n\n" + COOKIE_HELP)
    print(COOKIE_HELP + "\n")
    token = token or getpass("auth_token (hidden): ").strip()
    ct0 = ct0 or getpass("ct0 (hidden): ").strip()
    if not (token and ct0):
        raise SourceError("Both cookies are needed.")
    return token, ct0


class XSource:
    """Your X account, through twitter-cli's GraphQL client, signed in with the two
    cookies you paste (TWITTER_AUTH_TOKEN, TWITTER_CT0). Deliberately never uses
    twitter-cli's browser-cookie reader (no browser profiles, no Keychain)."""

    def __init__(self, interactive: bool = True) -> None:
        token, ct0 = x_credentials(interactive)
        try:
            from twitter_cli.client import TwitterClient
            from twitter_cli.config import load_config

            self.client = TwitterClient(token, ct0, load_config().get("rateLimit"))
        except Exception as exc:  # noqa: BLE001 - surface any sign-in problem the same way
            raise SourceError(
                f"Could not sign in to X with TWITTER_AUTH_TOKEN / TWITTER_CT0: {exc}\n"
                "They may have expired (logged out?): copy fresh ones.\n\n" + COOKIE_HELP
            ) from exc

    def bookmarks(self, limit: int = 0, known: set[str] | None = None) -> list[Post]:
        """Newest first. With ``known`` (ids already archived), stops at the first page
        holding nothing new: everything after it was fetched before."""
        out: list[Post] = []
        seen: set[str] = set()
        cursor = None
        while True:
            want = 100 if not limit else min(100, limit - len(out))
            if want <= 0:
                break
            try:
                batch, cursor = self.client.fetch_bookmarks(want, cursor=cursor, return_cursor=True)
            except Exception as exc:  # noqa: BLE001
                if out:
                    print(f"  bookmark paging stopped early: {exc}")
                    break
                raise SourceError(f"fetching bookmarks failed: {exc}") from exc
            new = [t for t in batch if str(t.id) not in seen]
            for t in new:
                seen.add(str(t.id))
                out.append(post_from_tweet(t))
            print(f"  … {len(out)} bookmarks")
            if not new or not cursor:
                break
            if known is not None and all(str(t.id) in known for t in new):
                print("  (the rest were fetched before)")
                break
        return out

    def folders(self) -> dict[str, list[str]]:
        try:
            folders = self.client.fetch_bookmark_folders()
        except Exception:  # noqa: BLE001 - folders are optional (X Premium)
            return {}
        out: dict[str, list[str]] = {}
        for folder in folders:
            try:
                tweets = self.client.fetch_bookmark_folder_timeline(folder.id, count=2000)
            except Exception as exc:  # noqa: BLE001
                print(f"  folder {folder.name!r} could not be read: {exc}")
                continue
            out[folder.name] = [str(t.id) for t in tweets]
        return out

    def detail(self, tweet_id: str) -> list[Post]:
        # One page: X lists the post, what it replies to, and the author's own
        # continuation first; more pages are other people's replies (and slow).
        try:
            tweets = self.client.fetch_tweet_detail(tweet_id, 20)
        except Exception as exc:  # noqa: BLE001
            if _is_rate_limit(exc):
                raise RateLimited(str(exc)[:200]) from exc
            raise SourceError(f"tweet {tweet_id}: {exc}") from exc
        return [post_from_tweet(t) for t in tweets]

    def article(self, tweet_id: str) -> Post | None:
        try:
            return post_from_tweet(self.client.fetch_article(tweet_id))
        except Exception:  # noqa: BLE001
            return None

    def unbookmark(self, tweet_id: str) -> None:
        self.client.unbookmark_tweet(tweet_id)


# --- fixture ----------------------------------------------------------------------------


class FixtureSource:
    """Tweets from a JSON file in twitter-cli's ``--json`` shape, except that
    ``quotedTweet`` may be a full tweet. Layout::

        {"bookmarks": [<tweet>, ...],          # newest first, as X returns them
         "tweets": [<tweet>, ...],             # other tweets (threads, replies, links)
         "folders": {"<name>": ["<id>", ...]}}
    """

    def __init__(self, path: Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self._bookmarks = [self._tweet(t) for t in data.get("bookmarks", [])]
        self._all = {t.id: t for t in [*self._bookmarks, *(self._tweet(t) for t in data.get("tweets", []))]}
        self._folders = data.get("folders", {})
        self.unbookmarked: list[str] = []

    @classmethod
    def _tweet(cls, d: dict):
        from twitter_cli.serialization import tweet_from_dict

        tweet = tweet_from_dict(d)
        q = d.get("quotedTweet")
        if isinstance(q, dict) and q.get("createdAt"):
            tweet.quoted_tweet = cls._tweet(q)
        return tweet

    def bookmarks(self, limit: int = 0, known: set[str] | None = None) -> list[Post]:
        tweets = self._bookmarks[:limit] if limit else self._bookmarks
        return [post_from_tweet(t) for t in tweets]

    def folders(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._folders.items()}

    def detail(self, tweet_id: str) -> list[Post]:
        focal = self._all.get(tweet_id)
        if focal is None:
            raise SourceError(f"tweet {tweet_id}: not found")
        conv = focal.conversation_id or focal.id
        rest = [t for t in self._all.values() if t.id != focal.id and (t.conversation_id or t.id) == conv]
        return [post_from_tweet(t) for t in [focal, *rest]]

    def article(self, tweet_id: str) -> Post | None:
        t = self._all.get(tweet_id)
        return post_from_tweet(t) if t is not None and t.article_text else None

    def unbookmark(self, tweet_id: str) -> None:
        self.unbookmarked.append(tweet_id)


def open_source(fixture: Path | None) -> Source:
    return FixtureSource(fixture) if fixture else XSource()

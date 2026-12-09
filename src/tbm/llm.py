"""OpenRouter calls (the digest per bookmark here; folder grouping in grouping.py).

Default model: anthropic/claude-haiku-5.5 (LLM_MODEL overrides, e.g.
meta/muse-ember-1.1:free, or typesafe/jev-router to let OpenRouter's router pick
per request). Replies are
schema-constrained JSON (``response_format: json_schema``); pictures attached to
the posts are sent along, so screenshot-only tweets get a real summary.
max_tokens budgets leave room for hidden reasoning (muse-ember spends 1-15k
reasoning tokens before it answers; a cut-off reply is retried with double).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import time
from pathlib import Path

import httpx
from PIL import Image

from .models import Bookmark, Digest, Post

API = "https://openrouter.ai/api/v1/chat/completions"
MAX_IMAGES = 4
MAX_PROMPT_CHARS = 60_000
DIGEST_VERSION = "3"
# What a bookmark *is* (or points to). Cross-cutting: a book about AI is a Book in the
# "AI" folder, and "all books" is one click away (facets.py).
KINDS = [
    "Post",
    "Article",
    "Paper",
    "Book",
    "Video",
    "Podcast",
    "Film & TV",
    "Tool",
    "Course",
    "Restaurant",
    "Place to Visit",
    "Product",
    "Recipe",
    "Person",
    "Company",
    "Music",
    "Game",
    "Artwork",
    "Event",
]


class LLMError(RuntimeError):
    pass


class _Fatal(LLMError):
    pass


class LLM:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is not set (see .env.example)")
        self.model = model
        self.http = httpx.Client(
            timeout=httpx.Timeout(240.0, connect=15.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Title": "twitter-bookmarks",
            },
        )

    def close(self) -> None:
        self.http.close()

    def json(self, system: str, content: list[dict] | str, schema: dict, name: str, max_tokens: int = 8000) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        if self.model.startswith("meta/"):  # Meta's own endpoint first (faster); others if it is down
            body["provider"] = {"order": ["meta"], "allow_fallbacks": True}
        last: Exception | None = None
        for attempt in range(5):
            wait = min(30.0, 2**attempt + random.random())
            try:
                r = self.http.post(API, json=body)
                if r.status_code == 429 and self.model.endswith(":free"):
                    # Free models: 20 requests/min. Wait out the window (or as told).
                    wait = max(60.0, _retry_after(r.headers.get("retry-after")))
                if r.status_code in (408, 409, 429) or r.status_code >= 500:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                if r.status_code >= 400:  # bad request, auth, unknown model: retrying won't help
                    raise _Fatal(f"{self.model}: HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                if "error" in data:
                    raise LLMError(str(data["error"])[:500])
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
                if choice.get("finish_reason") == "length":
                    # Cut off: a long answer (folders for hundreds of bookmarks). Retry with room.
                    body["max_tokens"] = min(32000, int(body["max_tokens"]) * 2)
                    raise LLMError(f"reply cut off at {len(text)} characters (max_tokens now {body['max_tokens']})")
                if not text.strip():
                    raise LLMError(f"empty reply (finish_reason: {choice.get('finish_reason')})")
                try:
                    return json.loads(_strip_fences(text))
                except json.JSONDecodeError as exc:
                    raise LLMError(f"reply is not JSON ({exc}): {text[:200]!r}") from exc
            except _Fatal:
                raise
            except (httpx.HTTPError, LLMError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                last = exc
                time.sleep(wait)
        raise LLMError(f"{self.model}: {last}")


def _retry_after(value: str | None) -> float:
    try:
        return float(value or 0)
    except ValueError:  # an HTTP date: fall back to the minimum wait
        return 0.0


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()


# --- prompt material ----------------------------------------------------------------------


def _post_block(label: str, p: Post, depth: int = 0) -> list[str]:
    who = f"@{p.handle}" + (f" ({p.name})" if p.name else "")
    lines = [f"{'  ' * depth}[{label}] {who}, {p.created_at[:10]}:", p.text or "(no text)"]
    for m in p.media:
        alt = f" alt: {m.alt}" if m.alt else ""
        lines.append(f"[attached {m.kind}{alt}]")
    if p.article_title or p.article_text:
        lines.append(f"[X Article: {p.article_title}]\n{p.article_text[:15000]}")
    if p.quoted:
        lines += _post_block("quoted post", p.quoted, depth + 1)
    return lines


def bookmark_material(bm: Bookmark, limit: int = MAX_PROMPT_CHARS) -> str:
    parts: list[str] = []
    for p in bm.context:
        parts += _post_block("context: replied to", p)
    thread = bm.thread or [bm.post]
    for i, p in enumerate(thread, 1):
        label = (
            "bookmarked post" if len(thread) == 1 else f"thread {i}/{len(thread)}" + (" (bookmarked)" if p.id == bm.id else "")
        )
        parts += _post_block(label, p)
    for p in bm.linked_posts:
        parts += _post_block("linked post", p)
    for link in bm.links:
        head = f"[linked {link.kind}: {link.title or link.url}] {link.final_url or link.url}"
        parts.append(head if link.ok else f"{head} (could not be read: {link.error})")
        if link.text:
            parts.append(link.text[:12000])
    text = "\n".join(parts)
    return text if len(text) <= limit else text[:limit] + "\n[…truncated]"


def _image_parts(bm: Bookmark, media_dir: Path) -> list[dict]:
    out = []
    for p in bm.all_posts():
        for m in p.media:
            name = m.asset or m.poster_asset
            if not name or len(out) >= MAX_IMAGES:
                continue
            try:
                with Image.open(media_dir / name) as im:
                    im = im.convert("RGB")
                    im.thumbnail((1024, 1024))
                    buf = io.BytesIO()
                    im.save(buf, "JPEG", quality=85)
            except (OSError, ValueError):
                continue
            url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            out.append({"type": "image_url", "image_url": {"url": url}})
    return out


# --- digest -------------------------------------------------------------------------------

_DIGEST_SYSTEM = """You file saved X (Twitter) posts into a personal knowledge base.
Given a bookmarked post (with any thread, quoted posts, replies it answers,
attached pictures and the text of linked pages), write:

- title: a specific, descriptive note title (3-10 words, no trailing period, no
  emoji, no @handles unless the person is the subject). Name the actual thing:
  "Tokio vs smol: async runtime benchmarks", not "Interesting thread on Rust".
- summary: short. It sits above the post, so never restate the post. For a plain
  post with nothing else saved (no thread, quote, linked page), return "" — unless
  it is mostly a picture: then one sentence on what the picture shows. Otherwise at
  most 2 sentences (under 40 words) on what the linked/threaded material is.
- key_points: only when there is a lot to read (a long article, paper, thread): at
  most 4, each under 12 words. Otherwise []. Never repeat the summary.
- kinds: 1-2 labels for what the saved thing is or points to:
  "Book" (a post recommending a book), "Film & TV" (a movie or show), "Restaurant"
  (somewhere to eat or drink), "Place to Visit" (a city, building, park, museum,
  trip idea), "Paper" (research), "Tool" (software, a library, an app), "Article"
  (a blog post or essay), "Video", "Podcast", "Course", "Product", "Recipe",
  "Person", "Company", "Music", "Game", "Artwork", "Event"; "Post" when the value is the post
  itself (an opinion, tip, thread, joke, screenshot). Two only when both are true
  (a restaurant in a city worth a trip: ["Restaurant", "Place to Visit"]).
- places: where the thing is, when it is somewhere specific (restaurants, places
  to visit, events, a city guide): "City, Country" (e.g. "Barcelona, Spain"), or
  just the country/region for something country-wide. Empty otherwise.
- creator: who made it, for a book/film/show/paper/music/tool/product/course
  (author, director, artist, maker or company, as commonly credited). Empty if
  unknown or not applicable; never guess.
- topics: 1-4 subject areas someone would browse by, broadest useful level first,
  including cross-cutting angles: a book on AI risk -> ["AI", "Future"]; a photo
  of a brutalist library -> ["Architecture", "Aesthetics"]; a Postgres benchmark
  -> ["Databases", "Postgres"]. Title Case, 1-3 words each, no "Misc"/"Interesting".

The note is about the bookmarked post (and its own thread). Posts marked
"context" are what it replies to: use them to understand it, but title and
summarize what the bookmarked post itself says or adds. Quoted posts, linked
posts and linked pages are part of what was saved.

Only use what is in the material; never invent details. If the post is mostly a
picture, describe what the picture shows. Write in English."""

_DIGEST_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary", "key_points", "kinds", "places", "creator", "topics"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}},
        "kinds": {"type": "array", "items": {"type": "string", "enum": KINDS}},
        "places": {"type": "array", "items": {"type": "string"}},
        "creator": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
    },
}


def digest_input_hash(bm: Bookmark) -> str:
    """Changes when the material changes (not when the model does: use --redigest)."""
    material = bookmark_material(bm)
    images = [m.asset or m.poster_asset for p in bm.all_posts() for m in p.media]
    raw = json.dumps([DIGEST_VERSION, material, images])
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def digest(llm: LLM, bm: Bookmark, media_dir: Path) -> Digest:
    extra = bm.extra_material()
    budget = (
        'LENGTH: plain post, nothing else saved: summary "" (or one sentence if it is mostly a picture), key_points [].'
        if extra == 0
        else f"LENGTH: {extra} characters of saved material beyond the post: summary at most 2 sentences"
        + (", up to 4 key_points." if extra > 1500 else ", key_points [].")
    )
    content = [{"type": "text", "text": bookmark_material(bm) + "\n\n" + budget}, *_image_parts(bm, media_dir)]
    data = llm.json(_DIGEST_SYSTEM, content, _DIGEST_SCHEMA, "bookmark_digest")
    title = " ".join(str(data.get("title") or "").split()).strip(" .")[:120]
    return Digest(
        title=title or (bm.post.text.splitlines() or [f"Post {bm.id}"])[0][:80],
        summary=str(data.get("summary") or "").strip(),
        key_points=[" ".join(str(k).split()) for k in data.get("key_points") or [] if str(k).strip()][:8],
        places=list(dict.fromkeys(" ".join(str(p).split()).strip(" .") for p in data.get("places") or [] if str(p).strip()))[:3],
        creator=" ".join(str(data.get("creator") or "").split())[:80],
        kinds=list(dict.fromkeys(k for k in data.get("kinds") or [] if k in KINDS))[:2] or ["Post"],
        topics=list(dict.fromkeys(" ".join(str(t).split()).strip(" .#") for t in data.get("topics") or [] if str(t).strip()))[:4],
        model=llm.model,
        input_hash=digest_input_hash(bm),
    )

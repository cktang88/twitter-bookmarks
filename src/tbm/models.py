"""Persisted data model. One JSON file per bookmark under ``<cache>/bookmarks/``."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class Media(BaseModel):
    kind: str  # photo | video | animated_gif
    url: str
    alt: str = ""
    poster_url: str = ""
    # Content-addressed file name in <cache>/media/ (``<sha256>.<ext>``) once downloaded.
    asset: str = ""
    poster_asset: str = ""


class Post(BaseModel):
    """One tweet, normalised. ``text`` has t.co links expanded and entities unescaped."""

    id: str
    url: str
    author_id: str = ""
    handle: str = ""
    name: str = ""
    created_at: str = ""  # ISO 8601 UTC
    text: str = ""
    lang: str = ""
    media: list[Media] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)  # external URLs (not x.com)
    post_links: list[str] = Field(default_factory=list)  # ids of x.com/…/status/<id> links in the text
    article_title: str = ""  # X Article (long-form post)
    article_text: str = ""
    quoted: Post | None = None
    reply_to_id: str = ""
    reply_to_handle: str = ""
    conversation_id: str = ""
    likes: int = 0
    replies: int = 0
    views: int = 0


class Link(BaseModel):
    url: str
    final_url: str = ""
    title: str = ""
    site: str = ""
    kind: str = "web"  # web | pdf | video
    text: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.text.strip() or self.title.strip())


class Digest(BaseModel):
    title: str
    summary: str
    key_points: list[str] = Field(default_factory=list)
    kinds: list[str] = Field(default_factory=list)  # 0-2 of llm.KINDS: Book, Restaurant, Place to Visit, ...
    places: list[str] = Field(default_factory=list)  # "Barcelona, Spain" / "Japan" — where it is, if anywhere
    creator: str = ""  # author / director / maker / company behind the thing
    topics: list[str] = Field(default_factory=list)  # 1-4 subject areas, raw (canonicalized in facets.py)
    model: str = ""
    input_hash: str = ""


class Bookmark(BaseModel):
    id: str
    # Position in the newest-first bookmark list at the last fetch (0 = most recent).
    rank: int = 0
    first_seen: str = ""
    x_folders: list[str] = Field(default_factory=list)  # X bookmark folder names
    post: Post
    # The author's own thread around the bookmarked post, oldest first (includes ``post``).
    # Empty until enriched; a single-post bookmark has ``[post]``.
    thread: list[Post] = Field(default_factory=list)
    # What the bookmarked post (or the thread's first post) replies to, oldest first.
    context: list[Post] = Field(default_factory=list)
    # Posts linked from the text (x.com/…/status/<id>) that aren't the quote.
    linked_posts: list[Post] = Field(default_factory=list)
    links: list[Link] = Field(default_factory=list)
    enriched: bool = False  # links and pictures fetched
    x_done: bool = False  # thread / quotes / linked posts asked of X (or not needed)
    enrich_error: str = ""
    digest: Digest | None = None
    unbookmarked: bool = False

    @model_validator(mode="before")
    @classmethod
    def _from_before_x_done(cls, data: object) -> object:
        # Archives written before the X phase was separate: enriched meant X was asked too.
        if isinstance(data, dict) and "x_done" not in data:
            data = {**data, "x_done": bool(data.get("enriched"))}
        return data

    def all_posts(self) -> list[Post]:
        """Every post that carries content for this bookmark, in reading order."""
        out: list[Post] = []
        seen: set[str] = set()

        def add(p: Post | None) -> None:
            while p is not None and p.id not in seen:
                seen.add(p.id)
                out.append(p)
                p = p.quoted

        for p in [*self.context, *(self.thread or [self.post]), *self.linked_posts]:
            add(p)
        return out

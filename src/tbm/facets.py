"""Facets: what cuts across folders — kind, place, topic (and creator).

A bookmark lives in one folder, but it also *is* something (a Book, a Place, a
Paper…) and touches several topics (an AI book is also about the Future; a
building is Architecture and Aesthetics). Fortress Notes deliberately has no tags,
so facets become **hub notes** — "Books", "Places", "AI", "Future" — that list
their bookmarks, and every bookmark note starts with a line linking its hubs
("Book · AI · Future"). Fortress shows a note's hubs in its backlinks and a hub's
notes in the hub, and both are searchable by name. Places get hubs too, because
people look for "restaurants in Kyoto" far more than "restaurants"; the creator
(author, director, maker) is written on the note, so it is searchable. In the
Markdown vault facets are also front-matter tags (``kind/book``,
``place/kyoto-japan``, ``topic/ai``); in index.html, filters.

Topics come from each bookmark's digest and are canonicalized across the whole
collection by one LLM call ("ML", "Machine Learning" -> "Machine Learning"),
preferring names already in use so hubs stay stable across runs.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter
from dataclasses import dataclass, field

from . import tags as tags_mod
from .llm import LLM, LLMError
from .models import Bookmark

NS = uuid.UUID("0b6c4c1e-0f3e-4d38-9d0e-6c1f5a9e2b77")
MAX_TOPIC_HUBS = 80
PLACE_KINDS = {"Restaurant", "Place to Visit", "Event"}  # where a place is part of what the thing is
PLURAL = {
    "Article": "Articles",
    "Paper": "Papers",
    "Book": "Books",
    "Video": "Videos",
    "Podcast": "Podcasts",
    "Film & TV": "Film & TV",
    "Tool": "Tools",
    "Course": "Courses",
    "Restaurant": "Restaurants",
    "Place to Visit": "Places to Visit",
    "Product": "Products",
    "Recipe": "Recipes",
    "Person": "People",
    "Music": "Music",
    "Game": "Games",
    "Artwork": "Art",
    "Event": "Events",
}  # "Post" has no hub: it's the default kind. Custom kinds (from tags.toml) use their own name.


# A topic that merely restates a kind ("Books", "Restaurants") is redundant with the kind's hub.
KIND_WORDS = {k.lower() for k in PLURAL} | {v.lower() for v in PLURAL.values()} | {"film", "films", "movie", "movies"}


@dataclass
class Hub:
    key: str  # "kind:book" / "topic:ai"
    label: str  # "Books" / "AI"
    group: str  # "Kinds" / "Topics"
    members: list[str] = field(default_factory=list)
    short: str = ""  # how a note names it: "Book" (vs the hub's "Books")

    @property
    def guid(self) -> str:
        return "{" + str(uuid.uuid5(NS, self.key)).upper() + "}"


@dataclass
class Facets:
    hubs: dict[str, Hub] = field(default_factory=dict)
    of: dict[str, list[str]] = field(default_factory=dict)  # bookmark id -> hub keys (kind first)
    kinds: dict[str, list[str]] = field(default_factory=dict)
    topics: dict[str, list[str]] = field(default_factory=dict)  # canonical, incl. ones without a hub
    places: dict[str, list[str]] = field(default_factory=dict)
    creator: dict[str, str] = field(default_factory=dict)

    def hubs_of(self, bookmark_id: str) -> list[Hub]:
        return [self.hubs[k] for k in self.of.get(bookmark_id, [])]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


_CANON_SYSTEM = """You tidy the topic labels of a personal knowledge base so each subject
has exactly one name. You get the topics already in use (keep these names) and new
raw labels with how often they occur. Map every raw label to a canonical topic:
- merge synonyms, abbreviations, plurals and spelling variants ("ML", "Machine
  learning" -> "Machine Learning"; "LLMs" -> "LLMs"; "Startup" -> "Startups");
- reuse an existing topic whenever it means the same thing;
- also merge near-synonyms someone browsing wouldn't tell apart ("Startups" and
  "Entrepreneurship"; "Learning" and "Education"; "Food" and "Cooking") into the
  more common name;
- keep genuinely different subjects apart ("AI" and "Future" stay separate;
  "Architecture" and "Aesthetics" stay separate; "AI" and "LLMs" stay separate);
- Title Case (keep acronyms like AI, LLMs, UX), 1-3 words.
Return one entry per raw label."""

_CANON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mapping"],
    "properties": {
        "mapping": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["raw", "topic"],
                "properties": {"raw": {"type": "string"}, "topic": {"type": "string"}},
            },
        }
    },
}


_PLACES_SYSTEM = """You tidy the place names of a personal knowledge base so each place has
exactly one name. You get the places already in use (keep these names) and new raw
names with counts. Map every raw name to a canonical place: "City, Country" in English
("Barcelona" and "Barcelona, Catalonia" -> "Barcelona, Spain"; "NYC" -> "New York,
United States"), or just the country/region when no city is given. Reuse an existing
name whenever it is the same place; keep different cities apart.
Return one entry per raw name."""


def canonicalize(llm: LLM | None, raw_counts: Counter, known: dict[str, str], prefix: str = "") -> dict[str, str]:
    """Extend ``known`` (prefix + raw lower -> canonical) for unseen raw topics (or places, prefix "place:")."""
    mapping = dict(known)
    new = [(r, n) for r, n in raw_counts.most_common() if prefix + r.lower() not in mapping]
    if not new:
        return mapping
    if llm is not None:
        existing = sorted({v for k, v in mapping.items() if k.startswith("place:") == bool(prefix)})
        system = _PLACES_SYSTEM if prefix else _CANON_SYSTEM
        for start in range(0, len(new), 300):
            chunk = new[start : start + 300]
            noun = "Places" if prefix else "Topics"
            lines = [f"{noun} in use: " + (", ".join(existing) or "(none yet)"), "", "New raw labels (count):"]
            lines += [f"- {r} ({n})" for r, n in chunk]
            try:
                data = llm.json(system, "\n".join(lines), _CANON_SCHEMA, "label_mapping", max_tokens=32000)
            except LLMError as exc:
                print(f"  topic tidy-up failed ({exc}); keeping raw topics")
                break
            for m in data.get("mapping") or []:
                raw, topic = str(m.get("raw") or "").strip(), " ".join(str(m.get("topic") or "").split()).strip(" .#")
                if raw and topic:
                    mapping.setdefault(prefix + raw.lower(), topic[:60])
                    if topic not in existing:
                        existing.append(topic)
    for r, _ in new:  # anything still unmapped keeps its own (case-normalized) name
        if prefix + r.lower() not in mapping:
            same = next((c for c in mapping.values() if c.lower() == r.lower()), None)
            mapping[prefix + r.lower()] = same or r
    return mapping


def build(bms: list[Bookmark], mapping: dict[str, str], overrides: dict[str, tags_mod.Override] | None = None) -> Facets:
    """Kinds and canonical topics per bookmark (manual overrides applied last), and the hubs."""
    overrides = overrides or {}
    f = Facets()
    for b in bms:
        d = b.digest
        kinds = list(d.kinds) if d and d.kinds else ["Post"]
        topics = [
            t for t in dict.fromkeys(mapping.get(t.lower(), t) for t in (d.topics if d else [])) if t.lower() not in KIND_WORDS
        ]
        places = list(dict.fromkeys(mapping.get("place:" + p.lower(), p) for p in (d.places if d else [])))
        o = overrides.get(b.id)
        kinds, topics = tags_mod.apply(o, kinds, topics)
        kinds = [k for k in kinds if k != "Post"] or ["Post"]  # "Post" only when nothing more specific
        if o is not None and o.places is not None:
            places = list(o.places)
        elif not PLACE_KINDS & set(kinds):
            places = []  # a film's shooting location or a tool's HQ isn't what you'd look it up by
        place_words = {p.split(",")[0].strip().lower() for p in places} | {p.lower() for p in places}
        topics = [t for t in topics if t.lower() not in place_words]
        f.kinds[b.id], f.topics[b.id], f.places[b.id] = kinds, topics, places
        f.creator[b.id] = d.creator if d else ""
        keys = []
        for kind in kinds:
            if kind == "Post":
                continue
            key = f"kind:{_slug(kind)}"
            f.hubs.setdefault(key, Hub(key, PLURAL.get(kind, kind), "Kinds", short=kind)).members.append(b.id)
            keys.append(key)
        for p in places:  # every place gets a hub: "Kyoto" listing its restaurants and sights
            key = f"place:{_slug(p)}"
            f.hubs.setdefault(key, Hub(key, p, "Places", short=p)).members.append(b.id)
            keys.append(key)
        for t in topics:
            key = f"topic:{_slug(t)}"
            f.hubs.setdefault(key, Hub(key, t, "Topics", short=t)).members.append(b.id)
            keys.append(key)
        f.of[b.id] = keys
    # Topic hubs must be worth browsing: ≥2 bookmarks (more in big collections), the 80 biggest at most.
    manual = {f"topic:{_slug(t)}" for o in overrides.values() for t in o.add_topics}
    floor = max(2, -(-len(bms) // 200))
    ranked = sorted((h for h in f.hubs.values() if h.group == "Topics"), key=lambda h: -len(h.members))
    keep = {h.key for h in ranked[:MAX_TOPIC_HUBS] if len(h.members) >= floor}
    small = {h.key for h in ranked if h.key not in keep and h.key not in manual}
    for k in small:
        del f.hubs[k]
    f.of = {bid: [k for k in keys if k not in small] for bid, keys in f.of.items()}
    return f


def topic_counts(bms: list[Bookmark]) -> Counter:
    return Counter(t for b in bms if b.digest for t in b.digest.topics)


def place_counts(bms: list[Bookmark]) -> Counter:
    return Counter(p for b in bms if b.digest for p in b.digest.places)

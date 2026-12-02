"""Your corrections to the automatic kinds and topics: ``tags.toml``.

Hand-editable, and written by ``tbm tag``. Overrides always win and survive every
re-run (digests can be redone; this file is never touched by the LLM)::

    ["1860000000000007919"]          # @simonw · Anthropic guide: building effective agents
    kinds = ["Article"]              # replaces the automatic kinds (any name: "Wine" works)
    add_topics = ["Future"]          # added to the automatic topics
    remove_topics = ["LLMs"]         # removed from them
    places = ["Kyoto, Japan"]        # replaces the automatic places

Keys are tweet ids; ``tbm tag`` also accepts tweet URLs.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .source import status_id
from .store import atomic_write


@dataclass
class Override:
    kinds: list[str] | None = None  # None = keep the automatic kinds
    add_topics: list[str] = field(default_factory=list)
    remove_topics: list[str] = field(default_factory=list)
    places: list[str] | None = None  # None = keep the automatic places

    def empty(self) -> bool:
        return self.kinds is None and self.places is None and not self.add_topics and not self.remove_topics


def tweet_id(ref: str) -> str:
    ref = ref.strip()
    if ref.isdigit():
        return ref
    sid = status_id(ref)
    if not sid:
        raise ValueError(f"not a tweet id or x.com status URL: {ref}")
    return sid


def clean(values) -> list[str]:
    out = []
    for v in values or []:
        v = " ".join(str(v).split()).strip(" .#")
        if v and v.lower() not in {o.lower() for o in out}:
            out.append(v[:40])
    return out


def load(path: Path) -> dict[str, Override]:
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key, v in data.items():
        if not isinstance(v, dict) or not str(key).isdigit():
            continue
        o = Override(
            kinds=clean(v["kinds"]) if "kinds" in v else None,
            add_topics=clean(v.get("add_topics")),
            remove_topics=clean(v.get("remove_topics")),
            places=clean(v["places"]) if "places" in v else None,
        )
        if not o.empty():
            out[str(key)] = o
    return out


def save(path: Path, overrides: dict[str, Override], labels: dict[str, str]) -> None:
    """Rewrite the file (sorted), with each bookmark's author and title as a comment."""
    head = [
        "# Manual kinds/topics for bookmarks; these always win over the automatic ones.",
        "# kinds replaces the automatic kinds; add_topics / remove_topics adjust the topics.",
        "# Edit by hand or with `tbm tag`, then run `tbm export` (and re-import into Fortress).",
        "",
    ]
    body = []
    for key in sorted(overrides, key=int):
        o = overrides[key]
        if o.empty():
            continue
        comment = labels.get(key, "")
        body.append(f'["{key}"]' + (f"  # {re.sub(r'[\r\n]+', ' ', comment)}" if comment else ""))
        if o.kinds is not None:
            body.append(f"kinds = {json.dumps(o.kinds, ensure_ascii=False)}")
        if o.places is not None:
            body.append(f"places = {json.dumps(o.places, ensure_ascii=False)}")
        if o.add_topics:
            body.append(f"add_topics = {json.dumps(o.add_topics, ensure_ascii=False)}")
        if o.remove_topics:
            body.append(f"remove_topics = {json.dumps(o.remove_topics, ensure_ascii=False)}")
        body.append("")
    atomic_write(path, "\n".join(head + body).encode("utf-8"))


def apply(o: Override | None, kinds: list[str], topics: list[str]) -> tuple[list[str], list[str]]:
    if o is None:
        return kinds, topics
    if o.kinds is not None:
        kinds = list(o.kinds)
    removed = {t.lower() for t in o.remove_topics}
    topics = [t for t in topics if t.lower() not in removed]
    for t in o.add_topics:
        if t.lower() not in {x.lower() for x in topics}:
            topics.append(t)
    return kinds, topics

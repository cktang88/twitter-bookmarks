"""Folders for the bookmarks, by LLM — no embedding model needed.

Fortress Notes does its own ColBERT search and related notes after import, so this
repo only needs a good rough grouping for the folder tree (and the Markdown /
HTML backup). Two cheap passes over titles + one-line summaries:

1. **propose**: the model sees every bookmark (title, summary, @author) and designs a
   folder structure sized to the collection (≈ one folder per dozen notes, a second
   level only where a topic is big).
2. **file**: bookmarks are assigned to those folders in batches of 60, 8 at once, with
   schema-checked output; anything missed is retried once, then goes to "Unsorted".

The **author** is a deliberate signal: people — company and single-topic accounts
especially — mostly post about the same things, so each item carries its @handle,
the proposal sees per-author counts, and when filing, each item is told where that
author's other bookmarks went. Content still wins for personal accounts that post
about everything.

The tree is saved; later runs only file new bookmarks into existing folders (and
split a folder that has grown too big). ``--regroup`` starts over.
"""

from __future__ import annotations

import secrets
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .llm import LLM, LLMError
from .models import Bookmark

BATCH = 60  # bookmarks per filing call (output-bound: smaller is faster)
PARALLEL = 8  # filing calls at once
UNSORTED = "Unsorted"


@dataclass
class Node:
    id: str
    name: str = ""
    members: list[str] = field(default_factory=list)  # leaves only
    children: list[Node] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def all_members(self) -> list[str]:
        return list(self.members) if self.is_leaf else [m for c in self.children for m in c.all_members()]

    def leaves(self, path: tuple[str, ...] = ()):
        """(path, leaf) pairs; the root's own name is not part of the path."""
        if self.is_leaf:
            yield path, self
        for c in self.children:
            yield from c.leaves((*path, c.name))

    def to_dict(self) -> dict:
        d: dict = {"id": self.id, "name": self.name}
        if self.is_leaf:
            d["members"] = self.members
        else:
            d["children"] = [c.to_dict() for c in self.children]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Node:
        return cls(d["id"], d.get("name", ""), list(d.get("members") or []), [cls.from_dict(c) for c in d.get("children") or []])


def _id() -> str:
    return secrets.token_hex(6)


def _line(i: int, bm: Bookmark) -> str:
    title = bm.digest.title if bm.digest else bm.post.text[:100]
    summary = (bm.digest.summary if bm.digest else "").split(". ")[0][:160]
    return f"{i}. [@{bm.post.handle}] {title}" + (f" — {summary}" if summary else "")


def _author_counts(bms: list[Bookmark]) -> str:
    counts = Counter(b.post.handle for b in bms)
    top = [f"@{h} ({n})" for h, n in counts.most_common(40) if n >= 2]
    return ", ".join(top) or "(no author has more than one bookmark)"


# --- pass 1: propose ----------------------------------------------------------------------

_PROPOSE_SYSTEM = """You design the folder structure for someone's saved X (Twitter) posts.
You see every bookmark as: number, [@author], title — summary.

Design folders that someone browsing later would find natural:
- Topic folders, specific to this collection ("Rust Async", "Postgres Internals",
  "Startup Fundraising", "Home Cooking"), never generic ("Tech", "Misc", "Interesting").
- Size them to the collection: aim for roughly 8-20 bookmarks per folder. Use a second
  level (subfolders) only for a topic with more than ~25 bookmarks.
- Folder names: 1-4 words, Title Case. Siblings clearly different; a subfolder never
  repeats its parent's name.
- Authors are a strong hint: most accounts (companies, projects, single-topic people)
  post about the same subject, so their bookmarks usually belong together. Personal
  accounts that post about many things are the exception: there, follow the content.
- Every bookmark must fit some folder; a small catch-all is fine only if truly needed.

Return the folders with a short description each (at most 12 words; it guides filing)."""

_PROPOSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["folders"],
    "properties": {
        "folders": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "description", "subfolders"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "subfolders": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "description"],
                            "properties": {"name": {"type": "string"}, "description": {"type": "string"}},
                        },
                    },
                },
            },
        }
    },
}


def propose(llm: LLM, bms: list[Bookmark], context: str = "") -> list[dict]:
    """[{name, description, subfolders: [{name, description}]}]"""
    sample = bms if len(bms) <= 1500 else bms[:: max(1, len(bms) // 1500)][:1500]
    lines = [
        f"{len(bms)} bookmarks" + (f" (a subset: the folder '{context}', to be split)" if context else "") + ".",
        f"Authors with several bookmarks: {_author_counts(bms)}",
        "",
        *(_line(i, b) for i, b in enumerate(sample)),
    ]
    data = llm.json(_PROPOSE_SYSTEM, "\n".join(lines), _PROPOSE_SCHEMA, "folder_plan", max_tokens=24000)
    folders = []
    seen: set[str] = set()
    for f in data.get("folders") or []:
        name = _clean(f.get("name"))
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        subs, sub_seen = [], set()
        for s in f.get("subfolders") or []:
            sn = _clean(s.get("name"))
            if sn and sn.lower() not in sub_seen and sn.lower() != name.lower():
                sub_seen.add(sn.lower())
                subs.append({"name": sn, "description": str(s.get("description") or "")})
        folders.append({"name": name, "description": str(f.get("description") or ""), "subfolders": subs})
    if not folders:
        raise LLMError("no folders proposed")
    return folders


def _clean(name: object) -> str:
    return " ".join(str(name or "").replace("/", "-").replace("›", "-").split()).strip(" .")[:60]


# --- pass 2: file -------------------------------------------------------------------------

_FILE_SYSTEM = """You file saved X (Twitter) posts into an existing set of folders.
For each bookmark (number, [@author], title — summary) pick the single best folder by
its number. Where it says "author usually in", that author's other bookmarks went
there: prefer that folder unless this bookmark is clearly about something else.
Return one entry per bookmark."""

_FILE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["assignments"],
    "properties": {
        "assignments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["item", "folder"],
                "properties": {"item": {"type": "integer"}, "folder": {"type": "integer"}},
            },
        }
    },
}


def file_into(
    llm: LLM, folders: list[tuple[str, str]], bms: list[Bookmark], author_home: dict[str, str] | None = None
) -> dict[str, int]:
    """bookmark id -> index into ``folders`` ([(path label, description)]). Missing ones are left out."""
    out: dict[str, int] = {}
    menu = "\n".join(f"F{i}. {label}" + (f" — {desc}" if desc else "") for i, (label, desc) in enumerate(folders))
    author_home = dict(author_home or {})

    def run(batch: list[Bookmark]) -> None:
        lines = ["Folders:", menu, "", "Bookmarks:"]
        for i, b in enumerate(batch):
            hint = author_home.get(b.post.handle)
            lines.append(_line(i, b) + (f"  (author usually in: {hint})" if hint else ""))
        lines.append("\nAnswer with folder numbers without the F (F3 -> 3).")
        try:
            data = llm.json(_FILE_SYSTEM, "\n".join(lines), _FILE_SCHEMA, "folder_assignments", max_tokens=16000)
        except LLMError as exc:
            print(f"  filing a batch failed: {exc}")
            return
        for a in data.get("assignments") or []:
            i, f = a.get("item"), a.get("folder")
            if isinstance(i, int) and isinstance(f, int) and 0 <= i < len(batch) and 0 <= f < len(folders):
                out.setdefault(batch[i].id, f)

    def batches(items: list[Bookmark]) -> list[list[Bookmark]]:
        # An author's bookmarks go in the same batch, so the model files them together
        # (batches run at once and can't see each other).
        counts: dict[str, int] = {}
        for b in items:
            counts[b.post.handle] = counts.get(b.post.handle, 0) + 1
        ordered = sorted(items, key=lambda b: (-counts[b.post.handle], b.post.handle))
        return [ordered[i : i + BATCH] for i in range(0, len(ordered), BATCH)]

    def run_all(items: list[Bookmark]) -> None:
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(run, batches(items)))

    run_all(bms)
    missed = [b for b in bms if b.id not in out]
    if missed:
        run_all(missed)
    return out


def author_homes(tree: Node, by_id: dict[str, Bookmark]) -> dict[str, str]:
    """@handle -> the folder (path label) holding most of that author's bookmarks (≥ 2)."""
    where: dict[str, Counter] = defaultdict(Counter)
    for path, leaf in tree.leaves():
        for m in leaf.members:
            if m in by_id:
                where[by_id[m].post.handle][" › ".join(path)] += 1
    out = {}
    for handle, counts in where.items():
        label, n = counts.most_common(1)[0]
        if n >= 2:
            out[handle] = label
    return out


# --- building and maintaining the tree ----------------------------------------------------


def _leaf_menu(tree: Node) -> tuple[list[tuple[str, str]], list[Node]]:
    menu, leaves = [], []
    for path, leaf in tree.leaves():
        menu.append((" › ".join(path), ""))
        leaves.append(leaf)
    return menu, leaves


def build(llm: LLM, bms: list[Bookmark]) -> Node:
    plan = propose(llm, bms)
    root = Node(_id(), "")
    menu: list[tuple[str, str]] = []
    leaves: list[Node] = []
    for f in plan:
        top = Node(_id(), f["name"])
        root.children.append(top)
        if f["subfolders"]:
            for s in f["subfolders"]:
                leaf = Node(_id(), s["name"])
                top.children.append(leaf)
                menu.append((f"{f['name']} › {s['name']}", s["description"]))
                leaves.append(leaf)
        else:
            menu.append((f["name"], f["description"]))
            leaves.append(top)
    placed = file_into(llm, menu, bms)
    for b in bms:
        if b.id in placed:
            leaves[placed[b.id]].members.append(b.id)
    _unsorted(root, [b.id for b in bms if b.id not in placed])
    return prune(root)


def add_new(llm: LLM, tree: Node, new: list[Bookmark], by_id: dict[str, Bookmark]) -> None:
    menu, leaves = _leaf_menu(tree)
    placed = file_into(llm, menu, new, author_homes(tree, by_id))
    for b in new:
        if b.id in placed:
            leaves[placed[b.id]].members.append(b.id)
    _unsorted(tree, [b.id for b in new if b.id not in placed])


def split_big(llm: LLM, tree: Node, by_id: dict[str, Bookmark], limit: int) -> list[str]:
    """Give each leaf with more than ``limit`` bookmarks subfolders (all at once).
    Returns their names."""
    big = [(path, leaf) for path, leaf in tree.leaves() if len(leaf.members) > limit and leaf.name != UNSORTED]
    if not big:
        return []
    homes = author_homes(tree, by_id)

    def plan_one(item: tuple[tuple[str, ...], Node]):
        path, leaf = item
        members = [by_id[m] for m in leaf.members if m in by_id]
        try:
            plan = propose(llm, members, context=" › ".join(path))
        except LLMError as exc:
            print(f"  splitting '{leaf.name}' failed: {exc}")
            return None
        placed = file_into(llm, [(f["name"], f["description"]) for f in plan], members, homes)
        return leaf, members, plan, placed

    with ThreadPoolExecutor(min(PARALLEL, len(big))) as pool:
        results = [r for r in pool.map(plan_one, big) if r is not None]
    split = []
    for leaf, members, plan, placed in results:
        subs = [Node(_id(), f["name"]) for f in plan]
        for b in members:
            subs[placed.get(b.id, 0)].members.append(b.id)
        leaf.members, leaf.children = [], [s for s in subs if s.members]
        split.append(leaf.name)
        prune(leaf)
    return split


def _unsorted(tree: Node, ids: list[str]) -> None:
    if not ids:
        return
    box = next((c for c in tree.children if c.name == UNSORTED and c.is_leaf), None)
    if box is None:
        box = Node(_id(), UNSORTED)
        tree.children.append(box)
    box.members.extend(ids)


def prune(node: Node) -> Node:
    """Drop empty folders; a folder left with a single child absorbs it (keeping its own name)."""
    node.children = [prune(c) for c in node.children if c.all_members()]
    if len(node.children) == 1 and node.name:
        only = node.children[0]
        node.children, node.members = only.children, only.members
    return node


def remove_gone(tree: Node, present: set[str]) -> None:
    for _, leaf in tree.leaves():
        leaf.members = [m for m in leaf.members if m in present]


def fallback(bms: list[Bookmark], min_author: int = 3) -> Node:
    """Without an LLM: your X bookmark folders, then prolific authors, then the rest."""
    root = Node(_id(), "")
    groups: dict[str, list[str]] = defaultdict(list)
    authors = Counter(b.post.handle for b in bms)
    for b in bms:
        if b.x_folders:
            groups[b.x_folders[0]].append(b.id)
        elif authors[b.post.handle] >= min_author:
            groups[f"@{b.post.handle}"].append(b.id)
        else:
            groups[UNSORTED].append(b.id)
    for name in sorted(groups, key=lambda g: (g == UNSORTED, g.lower())):
        root.children.append(Node(_id(), name, groups[name]))
    return prune(root)

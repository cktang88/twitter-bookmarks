"""The stages, each idempotent and resumable:

fetch -> enrich -> digest -> organize -> export   (unbookmark only on request)
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import numpy as np

from . import cluster
from . import llm as llm_mod
from .config import Settings
from .embed import Encoder, embed_all, maxsim_matrix
from .enrich import enrich_all
from .export import Corpus, write_fortress, write_markdown
from .models import Bookmark
from .source import Source, open_source
from .store import Store

FORTRESS_ZIP = "x-bookmarks.fortress.zip"
VAULT_DIR = "vault"


class Pipeline:
    def __init__(self, settings: Settings, source: Source | None = None):
        self.s = settings
        self.store = Store(settings.cache_dir)
        self._source = source

    @property
    def source(self) -> Source:
        if self._source is None:
            self._source = open_source(self.s.fixture)
        return self._source

    # 1. fetch

    def fetch(self) -> list[Bookmark]:
        print("Fetching bookmarks…")
        posts = self.source.bookmarks(self.s.max_bookmarks)
        folders = self.source.folders()
        in_folder: dict[str, list[str]] = {}
        for name, ids in folders.items():
            for tid in ids:
                in_folder.setdefault(tid, []).append(name)
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        new = 0
        for rank, post in enumerate(posts):
            bm = self.store.get(post.id)
            if bm is None:
                bm = Bookmark(id=post.id, rank=rank, first_seen=now, post=post)
                new += 1
            else:
                bm.rank = rank
                if not bm.enriched:
                    bm.post = post
            bm.x_folders = sorted(in_folder.get(post.id, []))
            self.store.save(bm)
        print(f"  {len(posts)} bookmark(s) on X, {new} new; {len(self.store.all())} in the archive")
        return self.store.all()

    # 2. enrich

    def enrich(self, refresh: bool = False) -> None:
        enrich_all(self.source, self.store, self.store.all(), self.s.fetch_concurrency, refresh)

    # 3. digest

    def digest(self, redo: bool = False) -> None:
        bms = self.store.all()
        todo = [b for b in bms if redo or b.digest is None or b.digest.input_hash != llm_mod.digest_input_hash(b)]
        if not todo:
            return
        if not self.s.openrouter_api_key:
            print(f"OPENROUTER_API_KEY is not set: {len(todo)} bookmark(s) left unsummarized (titles fall back to the post text).")
            return
        print(f"Summarizing {len(todo)} bookmark(s) with {self.s.llm_model}…")
        client = llm_mod.LLM(self.s.openrouter_api_key, self.s.llm_model)
        failed = 0
        try:
            with ThreadPoolExecutor(self.s.llm_concurrency) as pool:
                futures = {pool.submit(llm_mod.digest, client, b, self.store.media_dir): b for b in todo}
                for i, fut in enumerate(as_completed(futures), 1):
                    bm = futures[fut]
                    try:
                        bm.digest = fut.result()
                        self.store.save(bm)
                        print(f"  [{i}/{len(todo)}] {bm.digest.title}")
                    except Exception as exc:  # noqa: BLE001 - keep going; retried next run
                        failed += 1
                        print(f"  [{i}/{len(todo)}] {bm.id} failed: {exc}")
        finally:
            client.close()
        if failed:
            print(f"  {failed} digest(s) failed; they'll be retried on the next run (titles fall back to the post text)")

    # 4. organize

    def organize(self, recluster: bool = False) -> tuple[cluster.Node, dict[str, list[str]]]:
        bms = self.store.all()
        if not bms:
            raise SystemExit("Nothing to organize: run `tbm fetch` first.")
        ids = [b.id for b in bms]
        encoder = Encoder(self.s.colbert_model, self.s.colbert_revision, self.s.doc_tokens, self.s.pool_factor, self.s.device)
        vectors = embed_all(self.store, encoder, bms)
        print("Scoring every pair of bookmarks with MaxSim…")
        sim = cluster.csls(maxsim_matrix(vectors), k=min(10, max(2, len(ids) // 4)))

        saved = self.store.read_json("tree.json")
        tree = None
        if saved and saved.get("model") == encoder.model_name and not recluster:
            tree = cluster.Node.from_dict(saved["tree"])
        if tree is not None:
            known = set(tree.all_members())
            fresh = [i for i in ids if i not in known]
            if len(fresh) > max(10, 0.3 * len(ids)):
                print(f"  {len(fresh)} new bookmarks is a lot: rebuilding folders (pass --recluster to force)")
                tree = None
            else:
                placed = cluster.assign_new(tree, ids, sim)
                if placed:
                    print(f"  placed {len(placed)} new bookmark(s) into existing folders")
                tree = _prune(tree)
        if tree is None:
            print("Building folders…")
            tree = cluster.build_tree(ids, sim, self.s.leaf_max, self.s.leaf_min, self.s.max_depth)
        self._name(tree, bms, ids, sim)
        related = cluster.related(ids, sim, self.s.related_per_note)
        self.store.write_json("tree.json", {"model": encoder.model_name, "tree": tree.to_dict()})
        self.store.write_json("related.json", related)
        _print_tree(tree)
        return tree, related

    def _name(self, tree: cluster.Node, bms: list[Bookmark], ids: list[str], sim: np.ndarray) -> None:
        titles = {b.id: (b.digest.title if b.digest else b.post.text[:80]) for b in bms}
        if tree.is_leaf:
            tree.name = tree.name or "All Bookmarks"
            return
        pending = [(tree, [])]
        client = None
        try:
            while pending:
                node, path = pending.pop(0)
                if any(not c.name for c in node.children):
                    groups = [[titles[m] for m in cluster.representatives(c.all_members(), ids, sim)] for c in node.children]
                    try:
                        client = client or llm_mod.LLM(self.s.openrouter_api_key, self.s.llm_model)
                        names = llm_mod.name_groups(client, path, groups)
                    except llm_mod.LLMError as exc:
                        print(f"  naming folders under {' › '.join(path) or 'top'} failed: {exc}")
                        names = [_fallback_name(g) for g in groups]
                    for c, n in zip(node.children, names, strict=False):
                        if not c.name:
                            c.name = n
                _dedupe([c for c in node.children])
                for c in node.children:
                    if not c.is_leaf:
                        pending.append((c, [*path, c.name]))
        finally:
            if client:
                client.close()

    # 5. export

    def export(
        self, tree: cluster.Node | None = None, related: dict | None = None, formats: tuple[str, ...] = ("fortress", "markdown")
    ) -> dict:
        if tree is None:
            saved = self.store.read_json("tree.json")
            if not saved:
                raise SystemExit("No folders yet: run `tbm organize` first.")
            tree = cluster.Node.from_dict(saved["tree"])
            related = self.store.read_json("related.json") or {}
        bms = self.store.all()
        in_tree = set(tree.all_members())
        missing = [b.id for b in bms if b.id not in in_tree]
        if missing:
            print(f"  {len(missing)} bookmark(s) aren't in the folder tree yet: run `tbm organize` to place them")
        corpus = Corpus([b for b in bms if b.id in in_tree], tree, related or {})
        out: dict = {}
        self.s.out_dir.mkdir(parents=True, exist_ok=True)
        if "fortress" in formats:
            path = self.s.out_dir / FORTRESS_ZIP
            out["fortress"] = {"path": str(path), **write_fortress(corpus, self.store, path, self.s.notebook_name)}
            print(
                f"Fortress import file: {path}  ({out['fortress']['pages']} notes, {out['fortress']['sections']} folders, {out['fortress']['assets']} pictures)"
            )
        if "markdown" in formats:
            out["markdown"] = write_markdown(corpus, self.store, self.s.out_dir / VAULT_DIR)
            print(f"Markdown vault: {out['markdown']['dir']}")
        self.store.write_json("exported.json", sorted(in_tree))
        return out

    # 6. unbookmark (explicit only)

    def unbookmark(self, confirm: bool) -> None:
        exported = set(self.store.read_json("exported.json") or [])
        todo = [b for b in self.store.all() if b.id in exported and not b.unbookmarked and b.digest and b.enriched]
        if not todo:
            print("Nothing to un-bookmark.")
            return
        if not confirm:
            print(f"{len(todo)} exported bookmark(s) would be removed from your X bookmarks. Re-run with --yes to do it.")
            return
        for i, bm in enumerate(todo, 1):
            try:
                self.source.unbookmark(bm.id)
                bm.unbookmarked = True
                self.store.save(bm)
                print(f"  [{i}/{len(todo)}] {bm.id} ✓")
            except Exception as exc:  # noqa: BLE001
                print(f"  [{i}/{len(todo)}] {bm.id} failed: {exc}")

    def status(self) -> None:
        bms = self.store.all()
        c = Counter()
        for b in bms:
            c["total"] += 1
            c["enriched"] += b.enriched
            c["summarized"] += b.digest is not None
            c["threads"] += len(b.thread) > 1
            c["unbookmarked"] += b.unbookmarked
            c["with errors"] += bool(b.enrich_error)
        for k, v in c.items():
            print(f"{k:>14}: {v}")


def _prune(node: cluster.Node) -> cluster.Node:
    """Drop emptied folders; a folder left with one child absorbs it (keeping its own id/name)."""
    node.children = [_prune(c) for c in node.children if c.all_members()]
    if len(node.children) == 1:
        only = node.children[0]
        node.children, node.members = only.children, only.members
    return node


def _dedupe(nodes: list[cluster.Node]) -> None:
    seen: Counter = Counter()
    for n in nodes:
        seen[n.name.lower()] += 1
        if seen[n.name.lower()] > 1:
            n.name = f"{n.name} {seen[n.name.lower()]}"


def _fallback_name(titles: list[str]) -> str:
    words = Counter(w for t in titles for w in t.split() if len(w) > 4 and w[0].isupper())
    return " ".join(w for w, _ in words.most_common(2)) or "Bookmarks"


def _print_tree(node: cluster.Node, depth: int = 0) -> None:
    if depth == 0:
        print("Folders:")
    for c in node.children if not node.is_leaf else [node]:
        size = len(c.all_members())
        print(f"  {'  ' * depth}{c.name} ({size})")
        if not c.is_leaf:
            _print_tree(c, depth + 1)


def run_all(settings: Settings, *, refresh: bool = False, recluster: bool = False, skip_fetch: bool = False) -> dict:
    p = Pipeline(settings)
    if not skip_fetch:
        p.fetch()
    p.enrich(refresh)
    p.digest()
    tree, related = p.organize(recluster)
    return p.export(tree, related)

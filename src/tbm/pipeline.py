"""The stages, each idempotent and resumable:

fetch -> enrich -> digest -> organize -> export   (unbookmark only on request)
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from . import facets as facets_mod
from . import grouping
from . import llm as llm_mod
from . import tags as tags_mod
from .config import Settings
from .enrich import enrich_all
from .export import Corpus, write_fortress, write_html, write_markdown
from .grouping import Node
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

    def fetch(self, full: bool = False) -> list[Bookmark]:
        """New bookmarks into the archive. Stops paging at the first page of bookmarks
        already archived (``full`` re-reads the whole list, e.g. for X folder changes);
        never changes what earlier runs enriched."""
        archived = {b.id: b for b in self.store.all()}
        print("Fetching bookmarks…" if full or not archived else "Fetching new bookmarks…")
        posts = self.source.bookmarks(self.s.max_bookmarks, None if full else set(archived))
        unseen = [p for p in posts if p.id not in archived]
        if not full and archived and not unseen:
            print(f"  nothing new; {len(archived)} in the archive")
            return self.store.all()
        if not full and archived:
            # Only new ones: put them above the archive (newest first), leave the rest as is.
            top = min(b.rank for b in archived.values())
            posts = unseen
            ranks = {p.id: top - len(unseen) + i for i, p in enumerate(unseen)}
        else:
            ranks = {p.id: i for i, p in enumerate(posts)}
        folders = self.source.folders()
        in_folder: dict[str, list[str]] = {}
        for name, ids in folders.items():
            for tid in ids:
                in_folder.setdefault(tid, []).append(name)
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        new = 0
        for post in posts:
            rank = ranks[post.id]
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
        enrich_all(self.source, self.store, self.store.all(), self.s.fetch_concurrency, refresh, self.s.threads)

    # 3. digest

    def digest(self, redo: bool = False) -> None:
        bms = self.store.all()
        todo = [b for b in bms if redo or b.digest is None or b.digest.input_hash != llm_mod.digest_input_hash(b)]
        if not todo:
            return
        if not self.s.openrouter_api_key:
            print(
                f"OPENROUTER_API_KEY is not set: {len(todo)} bookmark(s) left unsummarized (titles fall back to the post text)."
            )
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

    def organize(self, regroup: bool = False) -> Node:
        bms = self.store.all()
        if not bms:
            raise SystemExit("Nothing to organize: run `tbm fetch` first.")
        by_id = {b.id: b for b in bms}
        saved = self.store.read_json("tree.json")
        tree = Node.from_dict(saved["tree"]) if saved and not regroup else None
        if not self.s.openrouter_api_key:
            print("No OPENROUTER_API_KEY: grouping by X bookmark folder and author instead.")
            tree = grouping.fallback(bms)
            self._tidy_facets(None, bms)
        else:
            client = llm_mod.LLM(self.s.openrouter_api_key, self.s.llm_model)
            try:
                if tree is not None:
                    grouping.remove_gone(tree, set(by_id))
                    known = set(tree.all_members())
                    new = [b for b in bms if b.id not in known]
                    if len(new) > max(10, 0.3 * len(bms)):
                        print(f"  {len(new)} new bookmarks is a lot: regrouping everything (--regroup forces this)")
                        tree = None
                    elif new:
                        print(f"Filing {len(new)} new bookmark(s) into existing folders…")
                        grouping.add_new(client, tree, new, by_id)
                if tree is None:
                    print(f"Grouping {len(bms)} bookmarks with {self.s.llm_model}…")
                    try:
                        tree = grouping.build(client, bms)
                    except llm_mod.LLMError as exc:
                        print(
                            f"  grouping failed ({exc}); using X folders and authors for now."
                            " Run `tbm organize --regroup` to try again (summaries are saved)."
                        )
                        tree = grouping.fallback(bms)
                split = grouping.split_big(client, tree, by_id, self.s.folder_max)
                if split:
                    print(f"  split into subfolders: {', '.join(split)}")
                self._tidy_facets(client, bms)
            finally:
                client.close()
        tree = grouping.prune(tree)
        self.store.write_json("tree.json", {"tree": tree.to_dict()})
        _print_tree(tree)
        return tree

    def _tidy_facets(self, client, bms: list[Bookmark]) -> None:
        """One name per topic and per place across the collection (saved; reused next run)."""
        saved = self.store.read_json("facets.json") or {}
        mapping = facets_mod.canonicalize(client, facets_mod.topic_counts(bms), saved.get("mapping", {}))
        mapping = facets_mod.canonicalize(client, facets_mod.place_counts(bms), mapping, prefix="place:")
        self.store.write_json("facets.json", {"mapping": mapping})

    def facets(self, bms: list[Bookmark]) -> facets_mod.Facets:
        mapping = (self.store.read_json("facets.json") or {}).get("mapping", {})
        return facets_mod.build(bms, mapping, tags_mod.load(self.s.tags_file))

    # 5. export

    def export(self, tree: Node | None = None, formats: tuple[str, ...] = ("fortress",)) -> dict:
        """The Fortress package (out/x-bookmarks.fortress.zip); with "markdown"/"html" also
        the backup for anyone without Fortress (out/vault, out/vault/index.html)."""
        if tree is None:
            saved = self.store.read_json("tree.json")
            if not saved:
                raise SystemExit("No folders yet: run `tbm organize` first.")
            tree = Node.from_dict(saved["tree"])
        bms = self.store.all()
        in_tree = set(tree.all_members())
        missing = [b.id for b in bms if b.id not in in_tree]
        if missing:
            print(f"  {len(missing)} bookmark(s) aren't in the folder tree yet: run `tbm organize` to place them")
        kept = [b for b in bms if b.id in in_tree]
        corpus = Corpus(kept, tree, self.facets(kept))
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
        if "html" in formats:
            out["html"] = write_html(corpus, self.store, self.s.out_dir / VAULT_DIR)
            print(f"Browsable page: {out['html']['path']}")
        if "markdown" not in formats and (self.s.out_dir / VAULT_DIR).exists():
            print(f"  ({self.s.out_dir / VAULT_DIR} is from an earlier run and not updated: import the .zip, not it)")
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

    # manual kinds / places / topics

    def tag(
        self, refs: list[str], kinds: list[str] | None, places: list[str] | None, add: list[str], remove: list[str], clear: bool
    ) -> None:
        overrides = tags_mod.load(self.s.tags_file)
        by_id = {b.id: b for b in self.store.all()}
        done: list[str] = []
        for ref in refs:
            bid = tags_mod.tweet_id(ref)
            if bid not in by_id:
                print(f"  {ref}: not in the archive (run `tbm fetch` first?) — saved anyway")
            o = tags_mod.Override() if clear else overrides.get(bid, tags_mod.Override())
            if kinds is not None:
                o.kinds = tags_mod.clean(kinds)
            if places is not None:
                o.places = tags_mod.clean(places)
            for t in tags_mod.clean(add):
                o.remove_topics = [x for x in o.remove_topics if x.lower() != t.lower()]
                if t.lower() not in {x.lower() for x in o.add_topics}:
                    o.add_topics.append(t)
            for t in tags_mod.clean(remove):
                o.add_topics = [x for x in o.add_topics if x.lower() != t.lower()]
                if t.lower() not in {x.lower() for x in o.remove_topics}:
                    o.remove_topics.append(t)
            overrides[bid] = o
            done.append(bid)
        labels = {bid: f"@{b.post.handle} · {b.digest.title if b.digest else b.post.text[:60]}" for bid, b in by_id.items()}
        tags_mod.save(self.s.tags_file, overrides, labels)
        f = self.facets([by_id[bid] for bid in done if bid in by_id])
        for bid in f.kinds:
            print(f"  {bid}: {', '.join(f.kinds[bid])} · {'; '.join(f.places[bid]) or '-'} · {', '.join(f.topics[bid]) or '-'}")
        print(f"Saved {self.s.tags_file}. Run `tbm export` (then re-import into Fortress) to apply.")

    def list_facets(self) -> None:
        bms = self.store.all()
        f = self.facets(bms)
        for group in ("Kinds", "Places", "Topics"):
            hubs = sorted((h for h in f.hubs.values() if h.group == group), key=lambda h: (-len(h.members), h.label))
            if hubs:
                print(f"{group}: " + ", ".join(f"{h.label} ({len(h.members)})" for h in hubs))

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


def _print_tree(node: Node, depth: int = 0) -> None:
    if depth == 0:
        print("Folders:")
    for c in node.children if not node.is_leaf else [node]:
        size = len(c.all_members())
        print(f"  {'  ' * depth}{c.name} ({size})")
        if not c.is_leaf:
            _print_tree(c, depth + 1)


def run_all(
    settings: Settings, *, refresh: bool = False, regroup: bool = False, skip_fetch: bool = False, backup: bool = False
) -> dict:
    p = Pipeline(settings)
    if not skip_fetch:
        p.fetch()
    p.enrich(refresh)
    p.digest()
    return p.export(p.organize(regroup), ("fortress", "markdown", "html") if backup else ("fortress",))

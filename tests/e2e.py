"""End-to-end run on the fixture, for real except for X itself.

    uv run python tests/e2e.py [--fortress PATH/TO/fortress-notes] [--keep DIR]

Fetching links, the LLM (OpenRouter; needs OPENROUTER_API_KEY), ColBERT
encoding, clustering and both exports all run for real. With ``--fortress``,
a Fortress Notes backend is started on a scratch notes folder and the export is
imported through its HTTP API, re-imported unchanged, then imported again after
new bookmarks arrive — checking that notes are refreshed in place.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def check(cond: bool, what: str) -> None:
    print(("  ✓ " if cond else "  ✗ ") + what)
    if not cond:
        raise SystemExit(f"FAILED: {what}")


def serve_images() -> http.server.ThreadingHTTPServer:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(FIXTURES / "img"))
    handler.log_message = lambda *a, **k: None  # type: ignore[assignment]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_pipeline(work: Path, fixture: Path, **kw):
    os.environ.update(
        TBM_FIXTURE=str(fixture),
        TBM_CACHE_DIR=str(work / "cache"),
        TBM_OUT_DIR=str(work / "out"),
        TBM_TAGS_FILE=str(work / "tags.toml"),
    )
    from tbm.config import Settings
    from tbm.pipeline import run_all

    return run_all(Settings.load(), **kw)


def extra_fixture(work: Path) -> Path:
    """The fixture plus two new bookmarks (newest first)."""
    data = json.loads((FIXTURES / "bookmarks.json").read_text())
    template = data["bookmarks"][0]

    def new(i, handle, name, text, url):
        t = json.loads(json.dumps(template))
        t.update(
            id=str(1869999999999990000 + i),
            text=text,
            urls=[url],
            conversationId=str(1869999999999990000 + i),
            author={"id": str(900 + i), "name": name, "screenName": handle},
            createdAt="Mon Nov 30 10:00:00 +0000 2026",
        )
        return t

    data["bookmarks"] = [
        new(
            1,
            "jonhoo",
            "Jon Gjengset",
            "Ownership and borrowing in Rust, the chapter everyone should reread https://t.co/z1",
            "https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html",
        ),
        new(
            2,
            "kenji",
            "J. Kenji López-Alt",
            "Why you should salt your steak at least 40 minutes ahead (or right before) https://t.co/z2",
            "https://en.wikipedia.org/wiki/Dry_brining",
        ),
        *data["bookmarks"],
    ]
    path = work / "bookmarks-more.json"
    path.write_text(json.dumps(data))
    return path


class Fortress:
    def __init__(self, repo: Path, notes: Path):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        backend = repo / "backend"
        env = {
            **os.environ,
            "NOTES_DIR": str(notes),
            "WELCOME_NOTE": "false",
            "AUTO_BACKUP_ENABLED": "false",
            "EMBEDDINGS_ENABLED": os.environ.get("E2E_FORTRESS_EMBEDDINGS", "true"),
        }
        self.log = open(notes.parent / "fortress.log", "w")
        self.proc = subprocess.Popen(
            [str(backend / ".venv" / "bin" / "uvicorn"), "app.main:app", "--host", "127.0.0.1", "--port", str(self.port)],
            cwd=backend,
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        self.http = httpx.Client(base_url=self.url, timeout=60)
        for _ in range(120):
            try:
                if self.http.get("/api/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise SystemExit("Fortress backend did not start (see fortress.log)")

    def import_zip(self, path: Path) -> dict:
        with path.open("rb") as f:
            job = self.http.post("/api/import/onenote", files={"file": (path.name, f, "application/zip")}).json()
        for _ in range(240):
            rec = self.http.get(f"/api/import/onenote/{job['job_id']}").json()
            if rec["status"] in ("done", "failed", "cancelled"):
                if rec["status"] != "done":
                    raise SystemExit(f"import {rec['status']}: {rec.get('error')}")
                return rec["result"]
            time.sleep(0.5)
        raise SystemExit("import timed out")

    def tree(self) -> dict:
        def rec(n):
            if n["kind"] == "folder":
                return {"name": n["name"], "children": [rec(c) for c in n.get("children", [])]}
            return {"doc": n["id"], "title": n["title"], "kinds": n.get("kinds")}

        return [rec(i) for i in self.http.get("/api/navigation").json()["items"]]

    def search(self, q: str) -> list[dict]:
        r = self.http.get("/api/unified-search", params={"q": q})
        r.raise_for_status()
        data = r.json()
        return data.get("results", data) if isinstance(data, dict) else data

    def close(self) -> None:
        self.proc.terminate()
        self.proc.wait(10)
        self.log.close()


def flat_docs(nodes, path=()):
    for n in nodes:
        if "doc" in n:
            yield path, n
        else:
            yield from flat_docs(n["children"], (*path, n["name"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fortress", type=Path, help="path to a fortress-notes checkout (backend set up with uv sync)")
    ap.add_argument("--keep", type=Path, help="work in this directory and keep it")
    args = ap.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY"):
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    work = args.keep or Path(tempfile.mkdtemp(prefix="tbm-e2e-"))
    if work.exists() and args.keep:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    srv = serve_images()
    from tbm.store import Store

    t0 = time.time()
    print("== 1. full run on the fixture")
    out = run_pipeline(work, FIXTURES / "bookmarks.json", backup=True)
    store = Store(work / "cache")
    bms = {b.id: b for b in store.all()}
    n = len(json.loads((FIXTURES / "bookmarks.json").read_text())["bookmarks"])
    check(len(bms) == n, f"{n} bookmarks archived")
    check(all(b.enriched and b.digest for b in bms.values()), "every bookmark enriched and summarized")
    threads = [b for b in bms.values() if len(b.thread) > 1]
    check(len(threads) == 3, "3 threads unrolled (start, middle, reply-to-self)")
    check(any(b.context and b.post.handle == "jonhoo" for b in bms.values()), "reply to another author keeps context")
    check(any(b.post.quoted and b.post.quoted.quoted for b in bms.values()), "nested quote resolved")
    check(any(b.linked_posts for b in bms.values()), "post linked by URL resolved")
    check(any(b.post.article_text for b in bms.values()), "X Article text kept")
    check(any(link.kind == "pdf" and len(link.text) > 1000 for b in bms.values() for link in b.links), "PDF text extracted")
    check(
        sum(1 for b in bms.values() for p in b.all_posts() for m in p.media if m.asset or m.poster_asset) >= 6,
        "pictures downloaded",
    )
    tree = store.read_json("tree.json")["tree"]
    leaves = []

    def walk(node):
        if "members" in node:
            leaves.append(node)
        for c in node.get("children", []):
            walk(c)

    walk(tree)
    check(len(leaves) >= 4 and all(node["name"] for node in leaves), f"{len(leaves)} named folders")
    folder_of = {m: leaf["name"] for leaf in leaves for m in leaf["members"]}

    def same_folder(*needles: str) -> bool:
        hits = [b.id for b in bms.values() for nd in needles if nd.lower() in (b.digest.title + b.post.text).lower()]
        return len({folder_of[h] for h in hits}) == 1 and len(hits) >= len(needles)

    check(same_folder("Tokio", "Pin"), "Rust notes share a folder")
    check(same_folder("Maillard", "sous vide"), "cooking notes share a folder")
    check(same_folder("Raft", "Jepsen"), "consensus/database notes share a folder")
    check(
        len({folder_of[b.id] for b in bms.values() if b.post.handle == "typeface_nerd"}) == 1,
        "a single-topic author's bookmarks stay together",
    )
    print(f"     unsorted: {sum(1 for leaf in leaves if leaf['name'] == 'Unsorted' for _ in leaf['members'])}")
    zip_path = Path(out["fortress"]["path"])
    check(zip_path.exists() and out["fortress"]["pages"] > n, "Fortress import file written (notes + hub notes)")
    check(len([p for p in (work / "out" / "vault").rglob("*.md") if "Index" not in p.parts]) == n, "Markdown vault written")
    html = (work / "out" / "vault" / "index.html").read_text()
    check(html.count('"id":') >= n and "</script>" in html, "browsable index.html written")

    print("== 1b. kinds, places, topics (facets) and manual tags")
    from tbm.config import Settings
    from tbm.pipeline import Pipeline

    pipe = Pipeline(Settings.load())
    fac = pipe.facets(list(bms.values()))

    def find(word: str) -> str:
        return next(b.id for b in bms.values() if word.lower() in b.digest.title.lower())

    def hub(key: str):
        return fac.hubs.get(key)

    sup, geb, salk = find("Superintelligence"), find("Gödel"), find("Salk")
    books = hub("kind:book")
    check(books is not None and {sup, geb} <= set(books.members), "Books hub has both books")
    print(f"     (the books live in folders '{folder_of[sup]}' and '{folder_of[geb]}')")
    tsup = [t.lower() for t in fac.topics[sup]]
    check(
        any("ai" in t.split() or "artificial" in t for t in tsup) and any("future" in t or "risk" in t for t in tsup),
        f"an AI book is also about the future: {fac.topics[sup]}",
    )
    check("bostrom" in fac.creator[sup].lower(), f"creator recorded: {fac.creator[sup]}")
    rest = hub("kind:restaurant")
    check(rest is not None and {find("Noma"), find("Can Roca")} <= set(rest.members), "Restaurants hub")
    bcn = next((h for h in fac.hubs.values() if h.group == "Places" and "barcelona" in h.label.lower()), None)
    check(
        bcn is not None and {find("Sagrada"), find("Güell")} <= set(bcn.members),
        f"place hub '{bcn.label if bcn else '?'}' has both Gaudí sights",
    )
    visit = hub("kind:place-to-visit")
    check(visit is not None and find("Sagrada") in visit.members, "Places to Visit hub")
    check(any("architecture" in t.lower() for t in fac.topics[salk]), f"Salk Institute topics: {fac.topics[salk]}")
    pipe.tag([geb], kinds=["Book", "Gift Idea"], places=None, add=["Recommendations"], remove=[], clear=False)
    fac = pipe.facets(list(bms.values()))
    check(fac.kinds[geb] == ["Book", "Gift Idea"] and "kind:gift-idea" in fac.hubs, "manual custom kind gets its own hub")
    check("topic:recommendations" in fac.hubs and geb in fac.hubs["topic:recommendations"].members, "manual topic added")
    out = pipe.export(formats=("fortress", "markdown", "html"))
    note = next((work / "out" / "vault").rglob("Gödel*.md")).read_text()
    check("kind/gift-idea" in note and "[[Gift Idea]]" in note, "manual tags in the Markdown note (tag + hub link)")
    check((work / "out" / "vault" / "Index" / "By kind" / "Books.md").exists(), "hub notes in the vault")

    print("== 2. second run: nothing new, nothing redone")
    digests = {b.id: b.digest.model_dump() for b in bms.values()}
    before = json.dumps(tree, sort_keys=True)
    run_pipeline(work, FIXTURES / "bookmarks.json")
    after = {b.id: b.digest.model_dump() for b in store.all()}
    check(after == digests, "no bookmark summarized again")
    check(json.dumps(store.read_json("tree.json")["tree"], sort_keys=True) == before, "folders unchanged")

    fortress = None
    try:
        if args.fortress:
            print("== 3. import into Fortress Notes")
            notes = work / "fortress-notes"
            notes.mkdir()
            fortress = Fortress(args.fortress.resolve(), notes)
            first_zip = work / "first.zip"
            shutil.copyfile(zip_path, first_zip)
            res = fortress.import_zip(first_zip)
            nb = res["notebooks"][0]
            total = res["pages_total"]  # bookmarks + hub notes
            hubs_n = total - n
            check(hubs_n > 5, f"{hubs_n} hub notes (kinds, places, topics)")
            check(
                nb["pages_created"] == total and not nb["warnings"] and not nb["failed_sections"],
                f"{n} notes created, no warnings",
            )
            check(not nb["low_coverage_pages"], "all text imported (coverage check)")
            check(not res["links"]["unresolved"], "no unresolved links")
            nav = fortress.tree()
            docs = list(flat_docs(nav))
            check(len(docs) == total, "every note is in the folder tree")
            index = [(p, d) for p, d in docs if "Index" in p]
            check({p[-1] for p, _ in index} == {"By place", "By topic"}, "Index › By place / By topic hubs in Fortress")
            bcn = next(d["doc"] for _, d in index if "barcelona" in d["title"].lower())
            bcn_md = fortress.http.get(f"/api/block-documents/{bcn}/markdown").text
            check("Sagrada" in bcn_md and "[[" in bcn_md, "the Barcelona hub links its notes")
            # Kinds are Fortress's own: every note has its kinds, the sidebar counts them,
            # and kind: search lists them.
            kinds_api = fortress.http.get("/api/kinds")
            if kinds_api.status_code == 404:
                print("     (this Fortress has no native kinds: skipping those checks)")
            else:
                counts = {k["kind"]: k["count"] for k in kinds_api.json()["kinds"]}
                books = {d["title"] for _, d in docs if "Book" in (d.get("kinds") or [])}
                check(counts.get("Book", 0) >= 2 and any("Superintelligence" in t for t in books), f"Fortress kinds: {counts}")
                found = fortress.http.get("/api/unified-search", params={"q": "kind:book"}).json()
                check({r["document_title"] for r in found} == books, "kind:book in Fortress search lists the books")
                gift = fortress.http.get("/api/unified-search", params={"q": 'kind:"gift idea"'}).json()
                check(
                    [r["document_title"] for r in gift] == [d["title"] for _, d in docs if "Gift Idea" in (d.get("kinds") or [])]
                    and len(gift) == 1,
                    "a custom kind from tags.toml is a Fortress kind too",
                )
            check(
                {p[-1] for p, _ in docs if len(p) > 1 and "Index" not in p} == {leaf["name"] for leaf in leaves},
                "Fortress folders match the grouping",
            )
            md = fortress.http.get(f"/api/block-documents/{docs[0][1]['doc']}/markdown").text
            check("source: https://x.com/" in md and "View on X" in md, "note has its source URL and the post")
            info = fortress.http.get(f"/api/block-documents/{docs[0][1]['doc']}/info").json()
            if info.get("source") == "onenote_import":
                print("     (this Fortress predates notes packages: notes are labelled OneNote)")
            else:
                check(
                    (info.get("source"), info.get("source_app")) == ("package_import", "twitter-bookmarks"),
                    "notes are labelled 'Imported from twitter-bookmarks', not OneNote",
                )

            res = fortress.import_zip(first_zip)
            check(res["notebooks"][0]["pages_unchanged"] == total, "re-import of the same export changes nothing")

            print("== 4. new bookmarks arrive")
            more = extra_fixture(work)
            out2 = run_pipeline(work, more)
            tree2 = store.read_json("tree.json")["tree"]
            folder_of = {}

            def walk2(node):
                for m in node.get("members", []):
                    folder_of[m] = node["name"]
                for c in node.get("children", []):
                    walk2(c)

            walk2(tree2)
            rust = folder_of["1869999999999990001"]
            cook = folder_of["1869999999999990002"]
            rust_peer = next(b.id for b in bms.values() if "Tokio" in b.digest.title)
            cook_peer = next(b.id for b in bms.values() if "Maillard" in b.digest.title)
            check(rust == folder_of[rust_peer], f"new Rust bookmark filed under '{rust}'")
            check(cook == folder_of[cook_peer], f"new cooking bookmark filed under '{cook}'")
            res = fortress.import_zip(Path(out2["fortress"]["path"]))
            nb = res["notebooks"][0]
            check(nb["pages_created"] >= 2, f"{nb['pages_created']} new notes created (2 bookmarks + any new hubs)")
            check(
                nb["pages_created"] + nb["pages_updated"] + nb["pages_unchanged"] == res["pages_total"],
                "the rest refreshed in place",
            )

            if os.environ.get("E2E_FORTRESS_EMBEDDINGS", "true") == "true":
                print("== 5. Fortress search finds bookmark content (incl. text read from a screenshot)")
                hit = None
                for _ in range(120):
                    try:
                        results = fortress.search("Postgres 18 VACUUM 2.9x faster dead tuples")
                        hit = next((r for r in results if "VACUUM" in json.dumps(r)), None)
                    except httpx.HTTPError:
                        pass
                    if hit:
                        break
                    time.sleep(2)
                check(hit is not None, "search finds the VACUUM screenshot note")
    finally:
        if fortress:
            fortress.close()
        srv.shutdown()
    print(f"\nAll checks passed in {time.time() - t0:.0f}s. Work dir: {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

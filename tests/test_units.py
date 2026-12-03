import json
import zipfile
from pathlib import Path

from tbm import grouping
from tbm.document import build_note, page_guid
from tbm.enrich import unroll
from tbm.export import Corpus, write_fortress, write_html, write_markdown
from tbm.extract import _normalize_html, _reflow_pdf
from tbm.models import Bookmark, Digest, Media, Post
from tbm.source import clean_text, is_x_url, status_id
from tbm.store import Store


def P(id, handle="a", text="", reply_to="", author_id=None, **kw):
    return Post(
        id=id,
        url=f"https://x.com/{handle}/status/{id}",
        handle=handle,
        author_id=author_id or handle,
        text=text,
        reply_to_id=reply_to,
        created_at="2026-01-01T00:00:00Z",
        **kw,
    )


def test_x_url_detection_is_by_host_not_substring():
    # The old code used `"x.com" in url`, which dropped dropbox.com, netflix.com, ...
    assert not is_x_url("https://www.dropbox.com/s/abc")
    assert not is_x_url("https://netflix.com/title/1")
    assert is_x_url("https://x.com/i/article/1") and is_x_url("https://mobile.twitter.com/a/status/1")
    assert status_id("https://twitter.com/jack/status/20?s=20") == "20"
    assert status_id("https://x.com/i/web/status/123") == "123"
    assert status_id("https://example.com/jack/status/20") is None


def test_clean_text_expands_tco_and_drops_status_links():
    text = "Read this https://t.co/aaa and this https://t.co/bbb &amp; more https://t.co/media"
    urls = ["https://example.com/a", "https://x.com/pg/status/9"]
    assert clean_text(text, urls) == "Read this https://example.com/a and this  & more"


def test_unroll_thread_up_down_and_context():
    root = P("1", "other", "question")
    t1 = P("2", "me", "1/3", reply_to="1")
    t2 = P("3", "me", "2/3", reply_to="2")
    t3 = P("4", "me", "3/3", reply_to="3")
    stranger = P("5", "zed", "nice", reply_to="3")
    late_self = P("9", "me", "later aside", reply_to="3")
    thread, context = unroll(t2, [root, t1, t3, stranger, late_self])
    assert [p.id for p in thread] == ["2", "3", "4"]  # earliest self-reply continues
    assert [p.id for p in context] == ["1"]


def test_unroll_single_post():
    p = P("1")
    assert unroll(p, [p]) == ([p], [])


class FakeLLM:
    """Plays the model: proposes folders by author topic, files by keyword, records prompts."""

    model = "fake"

    def __init__(self, skip_first_filing=False):
        self.prompts = []
        self.skip = skip_first_filing

    def json(self, system, content, schema, name, max_tokens=0):
        self.prompts.append((name, content))
        if name == "folder_plan":
            return {
                "folders": [
                    {"name": "Rust", "description": "Rust", "subfolders": []},
                    {"name": "Cooking", "description": "food", "subfolders": []},
                    {"name": "Rust", "description": "duplicate, dropped", "subfolders": []},
                ]
            }
        lines = [ln for ln in content.split("Bookmarks:")[1].splitlines() if ln[:1].isdigit()]
        out = []
        for ln in lines:
            i = int(ln.split(".")[0])
            if self.skip and i == 0:
                continue
            out.append({"item": i, "folder": 1 if ("steak" in ln or "@kenji" in ln) else 0})
        self.skip = False
        return {"assignments": out}


def _gbm(i, handle, title):
    post = P(str(i), handle, title)
    return Bookmark(id=str(i), post=post, digest=Digest(title=title, summary=title))


def test_grouping_build_retries_missed_and_uses_author():
    bms = [_gbm(1, "jonhoo", "Tokio tutorial"), _gbm(2, "kenji", "Salting steak"), _gbm(3, "kenji", "Knife skills")]
    llm = FakeLLM(skip_first_filing=True)
    tree = grouping.build(llm, bms)
    folders = {path[0]: leaf.members for path, leaf in tree.leaves()}
    assert folders == {"Rust": ["1"], "Cooking": ["2", "3"]}  # duplicate folder dropped, missed item retried
    plan_prompt = llm.prompts[0][1]
    assert "@kenji (2)" in plan_prompt and "[@jonhoo] Tokio tutorial" in plan_prompt

    # New bookmarks are filed into the existing folders, with where their author usually goes.
    by_id = {b.id: b for b in bms}
    new = _gbm(4, "kenji", "Pan sauce basics")
    by_id["4"] = new
    grouping.add_new(llm, tree, [new], by_id)
    assert "author usually in: Cooking" in llm.prompts[-1][1]
    assert "4" in dict((p[0], leaf.members) for p, leaf in tree.leaves())["Cooking"]


def test_grouping_fallback_and_prune():
    bms = [_gbm(i, "pg" if i < 4 else f"u{i}", f"t{i}") for i in range(1, 7)]
    bms[5].x_folders = ["Read later"]
    tree = grouping.fallback(bms)
    names = {path[0]: leaf.members for path, leaf in tree.leaves()}
    assert names == {"@pg": ["1", "2", "3"], "Read later": ["6"], "Unsorted": ["4", "5"]}
    root = grouping.Node(
        "r", "", children=[grouping.Node("a", "A", children=[grouping.Node("b", "B", ["1"]), grouping.Node("c", "C")])]
    )
    grouping.prune(root)
    assert [(p, leaf.members) for p, leaf in root.leaves()] == [(("A",), ["1"])]
    assert grouping.Node.from_dict(json.loads(json.dumps(root.to_dict()))).to_dict() == root.to_dict()


def test_pdf_reflow_and_html_normalization():
    pdf = "In Search of an Understandable\nConsensus Algorithm\nAbstract\n" + "\n".join(
        [
            "Raft is a consensus algorithm for managing a replicated log, and it is",
            "as efficient as Paxos but its structure is differ￾",
            "ent from it.",
        ]
    )
    out = _reflow_pdf(pdf)
    assert "it is as efficient" in out and "different from it." in out
    html = "<p>one\ntwo</p><pre>a\nb</pre>x<br><br>y"
    norm = _normalize_html(html)
    assert "one two" in norm and "<pre>a\nb</pre>" in norm and "</p><p>" in norm


def _bm(i, title, **kw):
    post = P(str(i), "pg", f"post {i} https://example.com/{i}", media=[Media(kind="photo", url="u", asset="")])
    return Bookmark(
        id=str(i),
        post=post,
        thread=[post],
        digest=Digest(title=title, summary=f"summary {i}", key_points=["k"]),
        enriched=True,
        **kw,
    )


def test_note_blocks_and_fortress_manifest(tmp_path: Path):
    store = Store(tmp_path / "cache")
    asset = store.put_media(b"\x89PNG fake", "png")
    a, b = _bm(1, "First note"), _bm(2, "Second note")
    a.post.media[0].asset = asset
    quoted = P("7", "q", "quoted text")
    b.post.quoted = quoted
    b.thread = [b.post]
    tree = grouping.Node(
        id="root",
        children=[grouping.Node(id="l1", name="Folder A", members=["1"]), grouping.Node(id="l2", name="Folder B", members=["2"])],
    )
    corpus = Corpus([a, b], tree)
    blocks = build_note(b)
    oids = [bl["object_id"] for bl in blocks]
    assert len(oids) == len(set(oids))  # unique per page
    assert build_note(b) == blocks  # deterministic -> stable re-imports
    quote_i = next(i for i, bl in enumerate(blocks) if bl["type"] == "quote")
    assert blocks[quote_i + 1]["indent"] == 1 and blocks[quote_i + 1]["text"] == "quoted text"

    out = tmp_path / "x.zip"
    report = write_fortress(corpus, store, out, "X Bookmarks")
    assert report == {"pages": 2, "sections": 2, "assets": 1, "bytes": out.stat().st_size}
    with zipfile.ZipFile(out) as z:
        raw = z.read("manifest.json")
        assert b'"fortress-onenote-manifest"' in raw[:4096]
        m = json.loads(raw)
        assert sorted(z.namelist()) == ["assets/" + asset, "manifest.json"]
    nb = m["notebooks"][0]
    assert [c["name"] for c in nb["children"]] == ["Folder A", "Folder B"]
    page = nb["children"][0]["pages"][0]
    assert page["id"] == page["link_target_id"] == page_guid("1")
    assert page["source_url"] == "https://x.com/pg/status/1" and page["created"] == "2026-01-01T00:00:00Z"
    assert m["assets"][asset]["path"] == f"assets/{asset}"

    vault = write_markdown(corpus, store, tmp_path / "vault")
    text = (tmp_path / "vault" / "Folder B" / "Second note.md").read_text()
    assert text.startswith("---\ntitle:") and "quoted text" in text
    assert vault["notes"] == 2

    page = write_html(corpus, store, tmp_path / "vault")
    html = (tmp_path / "vault" / "index.html").read_text()
    data = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert page["items"] == 2 and [c["name"] for c in data["tree"]["children"]] == ["Folder A", "Folder B"]
    first = next(i for i in data["items"] if i["id"] == "1")
    assert first["thumb"] == f"assets/{asset}" and (tmp_path / "vault" / first["thumb"]).exists()
    assert first["note"] == "Folder A/First note.md" and (tmp_path / "vault" / first["note"]).exists()


def _fbm(i, title, kinds, topics, places=(), creator="", handle="x"):
    post = P(str(i), handle, title)
    d = Digest(title=title, summary=title, kinds=list(kinds), topics=list(topics), places=list(places), creator=creator)
    return Bookmark(id=str(i), post=post, thread=[post], digest=d, enriched=True)


def test_facets_hubs_overrides_and_export(tmp_path: Path):
    from tbm import facets as fm
    from tbm import tags as tm

    bms = [
        _fbm(1, "Superintelligence", ["Book"], ["AI", "future"], creator="Nick Bostrom"),
        _fbm(2, "GEB", ["Book"], ["Computing"]),
        _fbm(3, "Sagrada Familia", ["Place to Visit"], ["Architecture", "Aesthetics"], ["Barcelona"]),
        _fbm(4, "Park Guell", ["Place to Visit", "Post"], ["Architecture"], ["Barcelona, Spain"]),
        _fbm(5, "A joke", ["Post"], ["Humor"]),
    ]
    mapping = fm.canonicalize(None, fm.topic_counts(bms), {"future": "Future"})
    mapping = fm.canonicalize(None, fm.place_counts(bms), {**mapping, "place:barcelona": "Barcelona, Spain"}, prefix="place:")
    path = tmp_path / "tags.toml"
    tm.save(
        path,
        {
            "2": tm.Override(kinds=["Book", "Gift Idea"], add_topics=["Recommendations"]),
            "5": tm.Override(remove_topics=["Humor"]),
        },
        {"2": "@x · GEB\nsecond line"},
    )
    overrides = tm.load(path)
    assert overrides["2"].kinds == ["Book", "Gift Idea"] and overrides["5"].remove_topics == ["Humor"]
    f = fm.build(bms, mapping, overrides)

    assert sorted(f.hubs["kind:book"].members) == ["1", "2"] and f.hubs["kind:book"].label == "Books"
    assert f.hubs["kind:gift-idea"].members == ["2"]  # custom kind from tags.toml
    assert "kind:post" not in f.hubs and f.kinds["4"] == ["Place to Visit"] and f.kinds["5"] == ["Post"]
    assert sorted(f.hubs["place:barcelona-spain"].members) == ["3", "4"]  # "Barcelona" canonicalized
    assert f.topics["1"] == ["AI", "Future"]
    assert "topic:ai" not in f.hubs  # a topic needs 2 bookmarks…
    assert "topic:recommendations" in f.hubs  # …unless you added it by hand
    assert sorted(f.hubs["topic:architecture"].members) == ["3", "4"]
    assert f.topics["5"] == [] and f.creator["1"] == "Nick Bostrom"

    tree = grouping.Node(
        "r", "", children=[grouping.Node("a", "Reading", ["1", "2", "5"]), grouping.Node("b", "Travel", ["3", "4"])]
    )
    corpus = Corpus(bms, tree, f)
    line = corpus.notes["1"][0]
    assert (
        line["text"] == "Book · by Nick Bostrom · AI · Future"
        and line["marks"][0]["onenote"]["page_id"] == f.hubs["kind:book"].guid
    )
    assert corpus.notes["3"][0]["text"] == "Place to Visit · Barcelona, Spain · Architecture · Aesthetics"
    store = Store(tmp_path / "cache")
    write_fortress(corpus, store, tmp_path / "x.zip", "X Bookmarks")
    with zipfile.ZipFile(tmp_path / "x.zip") as z:
        m = json.loads(z.read("manifest.json"))
    index = m["notebooks"][0]["children"][-1]
    # Kinds are Fortress's own: pages carry them, and only places and topics get hubs.
    assert index["name"] == "Index" and [c["name"] for c in index["children"]] == ["By place", "By topic"]
    pages = {p["title"]: p for c in m["notebooks"][0]["children"][:-1] for p in c["pages"]}
    assert pages["Superintelligence"]["kinds"] == ["Book"] and pages["GEB"]["kinds"] == ["Book", "Gift Idea"]
    assert "kinds" not in pages["A joke"]  # "Post" is the default, not a kind
    fortress_line = pages["Superintelligence"]["items"][0]["blocks"][0]
    assert fortress_line["text"] == "Book · by Nick Bostrom · AI · Future"
    assert [mk["type"] for mk in fortress_line["marks"]] == ["bold"]  # named, not linked to a hub
    bcn = next(p for p in index["children"][0]["pages"] if p["title"] == "Barcelona, Spain")
    linked = {mk["onenote"]["page_id"] for b in bcn["items"][0]["blocks"] for mk in b.get("marks", []) if mk["type"] == "link"}
    assert linked == {page_guid("3"), page_guid("4")}
    write_markdown(corpus, store, tmp_path / "vault")
    md = (tmp_path / "vault" / "Travel" / "Sagrada Familia.md").read_text()
    assert '"kind/place-to-visit"' in md and '"place/barcelona-spain"' in md and "[[Barcelona, Spain]]" in md
    assert (tmp_path / "vault" / "Index" / "By place" / "Barcelona, Spain.md").exists()
    assert (tmp_path / "vault" / "Index" / "By kind" / "Books.md").exists()  # the vault keeps kind hubs


def test_x_sign_in_uses_pasted_cookies_only(monkeypatch):
    """The X source never loads twitter-cli's browser-cookie reader (browser profiles,
    Keychain): it signs in with TWITTER_AUTH_TOKEN / TWITTER_CT0 or nothing."""
    import sys

    import pytest

    from tbm import source

    monkeypatch.setitem(sys.modules, "twitter_cli.auth", None)  # importing it now fails
    monkeypatch.delenv("TWITTER_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWITTER_CT0", raising=False)
    with pytest.raises(source.SourceError, match="TWITTER_AUTH_TOKEN"):
        source.XSource(interactive=False)

    made = {}

    class FakeClient:
        def __init__(self, auth_token, ct0, rate_limit_config=None, cookie_string=None):
            made.update(auth_token=auth_token, ct0=ct0, cookie_string=cookie_string)

    import twitter_cli.client

    monkeypatch.setattr(twitter_cli.client, "TwitterClient", FakeClient)
    monkeypatch.setenv("TWITTER_AUTH_TOKEN", " tok ")
    monkeypatch.setenv("TWITTER_CT0", "csrf")
    source.XSource(interactive=False)
    assert made == {"auth_token": "tok", "ct0": "csrf", "cookie_string": None}


def test_only_bookmarks_x_can_add_to_cost_an_x_request():
    from tbm.enrich import needs_detail, needs_x

    plain = P("1", "a", "A great article on databases https://example.com", replies=40)
    assert not needs_detail(plain) and needs_detail(plain, "all") and not needs_detail(plain, "off")
    for text in ["Why Rust wins 🧵", "1/ A few lessons", "Lessons (1/5)", "A thread on Postgres", "More below 👇"]:
        assert needs_detail(P("2", "a", text)), text
    assert needs_detail(P("3", "a", "agreed", reply_to="1"))  # a reply: its context
    assert not needs_x(Bookmark(id="1", post=plain))
    linking = P("4", "a", "see this", post_links=["99"])
    assert needs_x(Bookmark(id="4", post=linking))
    stubbed = P("5", "a", "so true")
    stubbed.quoted = Post(id="6", url="u", text="quoted, text only")
    assert needs_x(Bookmark(id="5", post=stubbed))


def test_rate_limit_defers_x_work_and_the_rest_still_runs(tmp_path: Path):
    from tbm import enrich
    from tbm.source import RateLimited

    class Source:
        calls = 0

        def detail(self, tweet_id):
            Source.calls += 1
            if Source.calls > 1:
                raise RateLimited("429")
            return [P(tweet_id, "a", "1/ first 🧵"), P("101", "a", "2/ second", reply_to=tweet_id)]

        def article(self, tweet_id):
            return None

    store = Store(tmp_path)
    bms = [Bookmark(id=str(i), post=P(str(i), "a", f"{i}/ a thread 🧵")) for i in (1, 2, 3)]
    bms.append(Bookmark(id="4", post=P("4", "a", "plain post")))
    enrich.enrich_all(Source(), store, bms, concurrency=2, refresh=False)
    saved = {b.id: b for b in store.all()}
    assert saved["1"].x_done and len(saved["1"].thread) == 2  # unrolled before the limit
    assert not saved["2"].x_done and not saved["3"].x_done  # deferred to the next run
    assert saved["4"].x_done and saved["4"].thread == [saved["4"].post]  # never needed X
    assert all(b.enriched for b in saved.values())  # links/pictures phase ran for all
    assert Source.calls == 2
    # Next run: only the deferred ones are asked.
    Source.calls = -10
    enrich.enrich_all(Source(), store, store.all(), concurrency=2, refresh=False)
    assert all(b.x_done for b in store.all()) and Source.calls == -8


def test_archives_from_before_the_x_phase_keep_their_progress():
    old_done = {"id": "1", "post": {"id": "1", "url": "u", "text": "t"}, "thread": [{"id": "1", "url": "u"}], "enriched": True}
    old_todo = {"id": "2", "post": {"id": "2", "url": "u", "text": "t"}, "enriched": False}
    assert Bookmark.model_validate(old_done).x_done  # already enriched: not asked again
    assert not Bookmark.model_validate(old_todo).x_done  # not yet: enriched on the next run
    new = Bookmark.model_validate({**old_todo, "x_done": True})
    assert new.x_done and Bookmark.model_validate_json(new.model_dump_json()).x_done


def test_fetch_adds_only_new_bookmarks_and_keeps_the_archive(tmp_path: Path, monkeypatch):
    from tbm.config import Settings
    from tbm.pipeline import Pipeline

    class Src:
        posts = [P("3", "a", "three"), P("2", "a", "two")]

        def bookmarks(self, limit=0, known=None):
            return list(self.posts)

        def folders(self):
            return {}

    pipe = Pipeline(Settings(cache_dir=tmp_path), source=Src())
    pipe.fetch()
    two = pipe.store.get("2")
    two.enriched, two.x_done, two.digest = True, True, Digest(title="kept", summary="s")
    pipe.store.save(two)
    assert pipe.fetch() and [b.id for b in pipe.store.all()] == ["3", "2"]  # nothing new: untouched
    Src.posts = [P("4", "a", "four"), P("3", "a", "three"), P("2", "a", "two changed")]
    pipe.fetch()
    saved = {b.id: b for b in pipe.store.all()}
    assert [b.id for b in pipe.store.all()] == ["4", "3", "2"]  # new on top
    assert saved["2"].digest.title == "kept" and saved["2"].post.text == "two" and saved["2"].enriched


def test_summaries_are_never_longer_than_they_need_to_be():
    from tbm.models import Link

    long = Digest(title="t", summary="One. Two sentences here. Three is too many.", key_points=["a", "b", "c", "d", "e"])
    plain = Bookmark(id="1", post=P("1", "a", "A short opinion"), digest=long)
    assert plain.digest_shown() == ("", [])  # the post is the note
    pic = Bookmark(id="2", post=P("2", "a", "look", media=[Media(kind="photo", url="u")]), digest=long)
    assert pic.digest_shown() == ("One.", [])  # one sentence on the picture
    short_link = Bookmark(id="3", post=P("3", "a", "read"), digest=long, links=[Link(url="u", title="T", text="x" * 400)])
    assert short_link.digest_shown() == ("One. Two sentences here.", [])
    long_link = Bookmark(id="4", post=P("4", "a", "read"), digest=long, links=[Link(url="u", title="T", text="x" * 5000)])
    assert long_link.digest_shown() == ("One. Two sentences here.", ["a", "b", "c", "d"])

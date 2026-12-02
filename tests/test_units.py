import json
import zipfile
from pathlib import Path

import numpy as np

from tbm import cluster
from tbm.document import build_note, page_guid
from tbm.enrich import unroll
from tbm.export import Corpus, write_fortress, write_markdown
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


def test_csls_removes_hub_bias():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.4, (6, 6))
    sim = (base + base.T) / 2
    sim[0, :] = sim[:, 0] = 0.8  # a hub close to everything
    np.fill_diagonal(sim, 1.0)
    adj = cluster.csls(sim, k=2)

    def margin(m, i):  # how far the hub beats the best non-hub neighbour of i
        others = [m[i, j] for j in range(1, 6) if j != i]
        return m[i, 0] - max(others)

    for i in range(1, 6):
        assert margin(adj, i) < margin(sim, i)


def _blobs(sizes, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    centers = rng.normal(size=(len(sizes), 32))
    x = centers[labels] + 0.15 * rng.normal(size=(len(labels), 32))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T, labels


def test_build_tree_recovers_groups_and_respects_sizes():
    sim, labels = _blobs([12, 10, 9, 7])
    ids = [str(i) for i in range(len(labels))]
    tree = cluster.build_tree(ids, sim, leaf_max=12, leaf_min=3, max_depth=3)
    leaves = list(tree.leaves())
    assert sorted(m for leaf in leaves for m in leaf.members) == sorted(ids)
    for leaf in leaves:
        assert len({labels[int(m)] for m in leaf.members}) == 1  # pure
        assert len(leaf.members) <= 12
    # round trip + incremental placement
    again = cluster.Node.from_dict(json.loads(json.dumps(tree.to_dict())))
    new_sim, new_labels = _blobs([12, 10, 9, 7, 0])
    placed = cluster.assign_new(again, ids, new_sim)
    assert placed == []


def test_assign_new_places_into_most_similar_leaf():
    sim, labels = _blobs([8, 8])
    ids = [str(i) for i in range(16)]
    tree = cluster.Node(id="r", children=[cluster.Node(id="a", members=ids[:7]), cluster.Node(id="b", members=ids[8:15])])
    placed = cluster.assign_new(tree, ids, sim)
    assert set(placed) == {"7", "15"}
    a, b = tree.children
    assert "7" in a.members and "15" in b.members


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
    tree = cluster.Node(
        id="root",
        children=[cluster.Node(id="l1", name="Folder A", members=["1"]), cluster.Node(id="l2", name="Folder B", members=["2"])],
    )
    corpus = Corpus([a, b], tree, {"1": ["2"], "2": ["1"]})
    blocks = build_note(b, corpus.titles, ["1"])
    oids = [bl["object_id"] for bl in blocks]
    assert len(oids) == len(set(oids))  # unique per page
    assert build_note(b, corpus.titles, ["1"]) == blocks  # deterministic -> stable re-imports
    quote_i = next(i for i, bl in enumerate(blocks) if bl["type"] == "quote")
    assert blocks[quote_i + 1]["indent"] == 1 and blocks[quote_i + 1]["text"] == "quoted text"
    related = blocks[-1]
    assert related["marks"][0]["onenote"]["page_id"] == page_guid("1")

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
    assert "[[First note]]" in text and text.startswith("---\ntitle:")
    assert vault["notes"] == 2

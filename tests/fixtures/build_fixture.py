"""Build tests/fixtures/bookmarks.json (+ screenshot PNGs) for the offline end-to-end run.

Tweets use twitter-cli's ``--json`` shape. The set covers: plain posts with
links (web, PDF, video, a 403 and a 402), photos, a screenshot-only post, a
video, a thread bookmarked at its start and one bookmarked in the middle, a
reply to someone else, quote tweets (one whose quote is a stub, one nested), a
post linking another post by URL, an X Article, and X bookmark folders.
Picture URLs point at ``http://127.0.0.1:8765/`` (served by the e2e test).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
IMG = "http://127.0.0.1:8765"
_base = datetime(2026, 11, 20, 15, 0, tzinfo=UTC)
_n = 0
_people = {
    "simonw": ("Simon Willison", "12497"),
    "karpathy": ("Andrej Karpathy", "33836629"),
    "pg": ("Paul Graham", "183749519"),
    "brandur": ("Brandur", "16217313"),
    "matklad": ("Alex Kladov", "1009431787"),
    "jonhoo": ("Jon Gjengset", "1225409"),
    "kenji": ("J. Kenji López-Alt", "17592297"),
    "jsrailton": ("Rail Builder", "555001"),
    "typeface_nerd": ("Type Nerd", "555002"),
    "andy_matuschak": ("Andy Matuschak", "12406242"),
    "liftcoach": ("Lift Coach", "555003"),
    "aphyr": ("Kyle Kingsbury", "15018289"),
    "sivers": ("Derek Sivers", "2206131"),
    "danluu": ("Dan Luu", "555005"),
    "bookworm": ("Book Worm", "555006"),
    "foodie_travels": ("Foodie Travels", "555007"),
    "archdaily_like": ("Architecture Daily", "555008"),
    "cinephile": ("Cinephile", "555009"),
    "dbrand": ("dbrand", "555004"),
    "you": ("You", "1"),
}


def tid() -> str:
    global _n
    _n += 1
    return str(1860000000000000000 + _n * 7919)


def when(hours: float) -> str:
    return (_base - timedelta(hours=hours)).strftime("%a %b %d %H:%M:%S +0000 %Y")


def t(handle, text, hours, urls=(), media=(), quoted=None, reply_to=None, conv=None, id=None, replies=0, **extra):
    name, uid = _people[handle]
    i = id or tid()
    d = {
        "id": i,
        "text": text,
        "author": {"id": uid, "name": name, "screenName": handle},
        "metrics": {"likes": 100, "retweets": 10, "replies": replies, "quotes": 1, "views": 5000, "bookmarks": 50},
        "createdAt": when(hours),
        "media": list(media),
        "urls": list(urls),
        "isRetweet": False,
        "lang": "en",
        "conversationId": conv or i,
    }
    if reply_to:
        d["inReplyToStatusId"] = reply_to["id"]
        d["inReplyToUserId"] = reply_to["author"]["id"]
        d["inReplyToScreenName"] = reply_to["author"]["screenName"]
    if quoted:
        d["quotedTweet"] = quoted
    d.update(extra)
    return d


def photo(url, alt=""):
    return {"type": "photo", "url": url, "altText": alt or None}


def stub(tweet):
    return {
        "id": tweet["id"],
        "text": tweet["text"],
        "author": {"screenName": tweet["author"]["screenName"], "name": tweet["author"]["name"]},
    }


def screenshots() -> None:
    def card(name, title, lines, color):
        im = Image.new("RGB", (1000, 560), "white")
        d = ImageDraw.Draw(im)
        try:
            big = ImageFont.truetype("DejaVuSans-Bold.ttf", 44)
            small = ImageFont.truetype("DejaVuSans.ttf", 30)
        except OSError:
            big = small = ImageFont.load_default()
        d.rectangle([0, 0, 1000, 90], fill=color)
        d.text((30, 20), title, fill="white", font=big)
        for i, line in enumerate(lines):
            d.text((40, 130 + i * 60), line, fill="black", font=small)
        im.save(HERE / "img" / name)

    (HERE / "img").mkdir(exist_ok=True)
    card(
        "pg-vacuum.png",
        "Postgres 18 VACUUM benchmark",
        [
            "table: 500M rows, 30% dead tuples",
            "PG 16:  41 min",
            "PG 18:  14 min  (2.9x faster)",
            "async I/O + improved dead-tuple storage",
            "io_method = worker (default)",
        ],
        "#336791",
    )
    card(
        "rust-errors.png",
        "Rust error handling cheat sheet",
        [
            "library:  thiserror  -> typed enums",
            "binary:   anyhow     -> context chains",
            "never:    Box<dyn Error> in public APIs",
            'use ? everywhere, add .context("...")',
            "panic only for bugs, not for I/O",
        ],
        "#B7410E",
    )
    card(
        "deadlift.png",
        "Deadlift: 5 cues",
        [
            "1. bar over mid-foot",
            "2. shins to the bar",
            "3. chest up, lats tight ('bend the bar')",
            "4. push the floor away",
            "5. hips and shoulders rise together",
        ],
        "#222222",
    )
    card(
        "kerning.png",
        "Kerning vs tracking",
        [
            "kerning: space between ONE pair (AV, To)",
            "tracking: uniform spacing across a word",
            "track ALL CAPS +5 to +12%",
            "never track lowercase body text",
            "optical vs metric kerning",
        ],
        "#7A3E9D",
    )


def build() -> dict:
    bms, others = [], []

    # --- AI / LLMs ---------------------------------------------------------------------
    bms.append(
        t(
            "simonw",
            "Anthropic's write-up on building effective agents is the best practical guide I've read: start with simple workflows (prompt chaining, routing, orchestrator-workers) and only reach for autonomous agents when you need them https://t.co/a1",
            2,
            urls=["https://www.anthropic.com/research/building-effective-agents"],
        )
    )
    bms.append(
        t(
            "karpathy",
            "Lilian Weng's LLM-powered autonomous agents post holds up: planning, memory, tool use. Still the clearest map of the space https://t.co/b2",
            30,
            urls=["https://lilianweng.github.io/posts/2023-06-23-agent/"],
        )
    )
    bms.append(
        t(
            "simonw",
            "ColBERT late interaction keeps one vector per token and scores with MaxSim. That's why it generalizes so well out of domain compared to single-vector embeddings. Paper: https://t.co/c3 and PyLate makes it easy: https://t.co/c4",
            55,
            urls=["https://arxiv.org/abs/2004.12832", "https://github.com/lightonai/pylate"],
        )
    )
    bms.append(
        t(
            "karpathy",
            "The Unreasonable Effectiveness of Recurrent Neural Networks, ten years on. Char-level models taught a lot of us what language models could do https://t.co/d5",
            80,
            urls=["https://karpathy.github.io/2015/05/21/rnn-effectiveness/"],
        )
    )
    bms.append(
        t(
            "karpathy",
            "[1hr Talk] Intro to Large Language Models — LLM OS, scaling laws, jailbreaks and prompt injection https://t.co/e6",
            120,
            urls=["https://www.youtube.com/watch?v=zjkBMFhNj_g"],
        )
    )
    # thread bookmarked at its start
    th1 = t(
        "simonw",
        "Prompt injection is still unsolved, and agents with tools make it worse. A thread on what I've learned 🧵",
        10,
        replies=3,
    )
    th2 = t(
        "simonw",
        "The core problem: an LLM can't reliably tell your instructions apart from instructions hidden in the content it reads (web pages, emails, PDFs).",
        9.9,
        reply_to=th1,
        conv=th1["id"],
    )
    th3 = t(
        "simonw",
        "The lethal trifecta: private data + untrusted content + a way to exfiltrate. Any agent with all three can be tricked into leaking your data.",
        9.8,
        reply_to=th2,
        conv=th1["id"],
    )
    th4 = t(
        "simonw",
        "Mitigations that actually help: remove one leg of the trifecta, run untrusted content through a quarantined model with no tools, and require human approval for actions.",
        9.7,
        reply_to=th3,
        conv=th1["id"],
    )
    noise = t("karpathy", "great thread, the trifecta framing is very useful", 9.5, reply_to=th1, conv=th1["id"])
    bms.append(th1)
    others += [th2, th3, th4, noise]

    # --- Rust ----------------------------------------------------------------------------
    bms.append(
        t(
            "jonhoo",
            "The Tokio tutorial is genuinely excellent for learning async Rust: spawning, shared state, channels, framing https://t.co/f7",
            15,
            urls=["https://tokio.rs/tokio/tutorial"],
        )
    )
    bms.append(
        t(
            "matklad",
            "withoutboats on Pin is the explanation that finally made it click for me: why self-referential futures need it and why the API looks the way it does https://t.co/g8",
            40,
            urls=["https://without.boats/blog/pin/"],
        )
    )
    bms.append(
        t("jonhoo", "Saving this for every new Rust dev I mentor https://t.co/h9", 70, media=[photo(f"{IMG}/rust-errors.png")])
    )
    bms.append(
        t(
            "matklad",
            "Fearless concurrency chapter of the Rust book: threads, message passing with channels, Mutex<T> and Arc<T>, Send and Sync https://t.co/i1",
            140,
            urls=["https://doc.rust-lang.org/book/ch16-00-concurrency.html"],
        )
    )
    # thread bookmarked in the middle
    r1 = t("matklad", "Some notes on making Rust builds faster (1/4)", 200, replies=2)
    r2 = t(
        "matklad",
        "(2/4) Biggest win is usually splitting the workspace so that changing a leaf crate doesn't rebuild the world. Watch your dependency graph's depth, not its size.",
        199.9,
        reply_to=r1,
        conv=r1["id"],
        replies=1,
    )
    r3 = t(
        "matklad",
        "(3/4) Use a faster linker (mold or lld), turn off debuginfo for dependencies, and avoid heavy proc macros in hot crates.",
        199.8,
        reply_to=r2,
        conv=r1["id"],
    )
    r4 = t(
        "matklad",
        "(4/4) And measure: cargo build --timings shows exactly which crates serialize the build.",
        199.7,
        reply_to=r3,
        conv=r1["id"],
    )
    bms.append(r2)
    others += [r1, r3, r4]
    # a reply to someone else: their thread is context
    bms.append(
        t(
            "jonhoo",
            "Adding to this: put sccache in CI and cache ~/.cargo/registry; cold builds went from 14 to 4 minutes for us.",
            199.5,
            reply_to=r4,
            conv=r1["id"],
        )
    )

    # --- Databases -----------------------------------------------------------------------
    bms.append(
        t(
            "brandur",
            "Postgres as a job queue works great if you use SKIP LOCKED and keep transactions short. Wrote up the pitfalls https://t.co/j2",
            20,
            urls=["https://brandur.org/postgres-queues"],
        )
    )
    bms.append(t("brandur", "Huge improvement in VACUUM in the latest Postgres", 45, media=[photo(f"{IMG}/pg-vacuum.png")]))
    bms.append(
        t(
            "aphyr",
            "Every database claims serializability until you test it. The Jepsen analyses archive: https://t.co/k3",
            90,
            urls=["https://jepsen.io/analyses"],
        )
    )
    raft = t(
        "aphyr",
        "If you only read one consensus paper, read Raft. Designed for understandability, and it shows https://t.co/l4",
        160,
        urls=["https://raft.github.io/raft.pdf"],
    )
    bms.append(raft)
    bms.append(
        t(
            "brandur",
            "SQLite's own page on when to use it (and when not to) is refreshingly honest https://t.co/m5",
            110,
            urls=["https://sqlite.org/whentouse.html"],
        )
    )
    bms.append(
        t(
            "simonw",
            "Fly's tour of SQLite internals, starting at the B-tree, is a delight https://t.co/n6",
            130,
            urls=["https://fly.io/blog/sqlite-internals-btree/"],
        )
    )
    bms.append(
        t(
            "brandur",
            "Good intro to how MVCC works in Postgres: each transaction sees a snapshot, readers never block writers https://t.co/o7",
            175,
            urls=["https://www.postgresql.org/docs/current/mvcc-intro.html"],
        )
    )
    # quote whose quoted tweet is a stub in the bookmarks payload
    bms.append(
        t(
            "aphyr",
            "This is the right way to think about it. Most 'consensus' bugs I find are really membership-change bugs.",
            60,
            quoted=stub(raft),
        )
    )

    # --- Startups ------------------------------------------------------------------------
    pg1 = t(
        "pg",
        "Do things that don't scale. Recruit users manually, one at a time; it's how almost every startup gets going https://t.co/p8",
        25,
        urls=["https://paulgraham.com/ds.html"],
    )
    bms.append(pg1)
    bms.append(
        t(
            "pg",
            "The way to get startup ideas is not to try to think of startup ideas. Look for problems, preferably ones you have yourself https://t.co/q9",
            95,
            urls=["https://paulgraham.com/startupideas.html"],
        )
    )
    bms.append(t("sivers", "No more yes. It's either HELL YEAH! or no. https://t.co/r1", 150, urls=["https://sive.rs/hellyeah"]))
    # nested quote: quotes a quote of pg1
    q1 = t("sivers", "This applies to solo creators too: your first 100 fans come one conversation at a time.", 24, quoted=pg1)
    others.append(q1)
    bms.append(t("you", "Two good reminders in one", 23, quoted=q1))
    # links another post by URL in the text
    bms.append(t("andy_matuschak", "Pairs well with this: https://t.co/s2", 22, urls=[f"https://x.com/pg/status/{pg1['id']}"]))

    # --- Learning / tools for thought ----------------------------------------------------
    bms.append(
        t(
            "andy_matuschak",
            "Gwern's essay on spaced repetition is still the most thorough review of the evidence https://t.co/t3",
            35,
            urls=["https://www.gwern.net/Spaced-repetition"],
        )
    )
    bms.append(
        t(
            "andy_matuschak",
            "Nicky Case's 'How To Remember Anything Forever-ish' is the friendliest intro to spaced repetition, with comics https://t.co/u4",
            100,
            urls=["https://ncase.me/remember/"],
        )
    )
    art = t(
        "andy_matuschak",
        "New essay: why books don't work as a medium for understanding, and what might",
        65,
        urls=["https://x.com/i/article/1860000000000999999"],
        articleTitle="Why books don't work",
        articleText=(
            "Picture some serious non-fiction tomes. The Selfish Gene; Thinking, Fast and Slow; Guns, Germs, and Steel; etc. "
            "Have you ever had a book like this — one you'd read — come up in conversation, only to discover that you'd absorbed what amounts to a few sentences?\n\n"
            "Books are easy to read and hard to remember. The core problem is that a lecture or a book transmits words, and understanding is not a matter of receiving words. "
            "Readers need to actively engage: retrieval practice, spaced repetition, and elaboration are what make ideas stick.\n\n"
            "What if a medium could build those practices in? Mnemonic media embed review prompts in the text itself so that reading becomes the first step of remembering."
        ),
    )
    bms.append(art)

    # --- Cooking -------------------------------------------------------------------------
    bms.append(
        t(
            "kenji",
            "Browning = flavor. The Maillard reaction, explained: amino acids + reducing sugars above ~140°C https://t.co/v5",
            50,
            urls=["https://en.wikipedia.org/wiki/Maillard_reaction"],
        )
    )
    bms.append(
        t(
            "kenji",
            "My complete guide to sous vide steak: temperatures, timing, and how to get a great sear after https://t.co/w6",
            85,
            urls=["https://www.seriouseats.com/the-food-lab-complete-guide-to-sous-vide-steak"],
        )
    )
    bms.append(
        t(
            "danluu",
            "Dan Luu's notes on cocktail ideas — flavour pairings and ratios that work https://t.co/x7",
            145,
            urls=["https://danluu.com/cocktail-ideas/"],
        )
    )
    bms.append(
        t(
            "kenji",
            "Weeknight trick: smash burgers in a carbon steel pan. Press hard in the first 30 seconds, don't touch after.",
            105,
            media=[photo("https://picsum.photos/id/292/900/600", "A burger patty searing in a pan")],
        )
    )

    # --- Fitness -------------------------------------------------------------------------
    bms.append(t("liftcoach", "Five cues that fix most deadlifts", 33, media=[photo(f"{IMG}/deadlift.png")]))
    bms.append(
        t(
            "liftcoach",
            "Progressive overload in one sentence: do a little more than last time — weight, reps or sets — and recover well. Most people stall because they never write anything down.",
            75,
        )
    )
    liftq = t("liftcoach", "Zone 2 cardio 3x/week did more for my lifting recovery than any supplement.", 180)
    others.append(liftq)
    # a reply (by the same author) to an earlier post: the earlier post is the thread's start
    bms.append(
        t(
            "liftcoach",
            "And to be clear: 'zone 2' just means you can still hold a conversation. Nose-breathing pace.",
            179.5,
            reply_to=liftq,
            conv=liftq["id"],
        )
    )

    # --- Typography / design -------------------------------------------------------------
    bms.append(
        t(
            "typeface_nerd",
            "Butterick's Practical Typography is free online and will make every document you write look better https://t.co/y8",
            28,
            urls=["https://practicaltypography.com/"],
        )
    )
    bms.append(t("typeface_nerd", "Kerning ≠ tracking. Save this.", 58, media=[photo(f"{IMG}/kerning.png")]))
    bms.append(
        t(
            "typeface_nerd",
            "A short video on how optical kerning works in modern font engines",
            88,
            media=[
                {
                    "type": "video",
                    "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/1280x720/x.mp4",
                    "posterUrl": "https://picsum.photos/id/180/1280/720",
                    "durationMs": 42000,
                }
            ],
        )
    )

    # --- Books, film, restaurants, places to visit: kinds that cut across folders ----------
    W = "https://en.wikipedia.org/wiki/"
    bms.append(
        t(
            "bookworm",
            "Finally read Bostrom's Superintelligence. Dated in places but the core argument about control still lands — essential if you think about where AI is heading https://t.co/b1",
            18,
            urls=[W + "Superintelligence:_Paths,_Dangers,_Strategies"],
        )
    )
    bms.append(
        t(
            "bookworm",
            "Gödel, Escher, Bach is the book that made me want to study computer science. Strange loops, formal systems, and canons https://t.co/b2",
            48,
            urls=[W + "G%C3%B6del,_Escher,_Bach"],
        )
    )
    bms.append(
        t(
            "cinephile",
            "Arrival is still the best film about language and time. Villeneuve at his best https://t.co/b3",
            78,
            urls=[W + "Arrival_(film)"],
        )
    )
    bms.append(
        t(
            "foodie_travels",
            "Noma in Copenhagen: worth booking months ahead. New Nordic, foraged everything https://t.co/b4",
            26,
            urls=[W + "Noma_(restaurant)"],
        )
    )
    bms.append(
        t(
            "foodie_travels",
            "El Celler de Can Roca in Girona — the Roca brothers' tasting menu was the best meal of my life https://t.co/b5",
            56,
            urls=[W + "El_Celler_de_Can_Roca"],
        )
    )
    bms.append(
        t(
            "archdaily_like",
            "Gaudí's Sagrada Família in Barcelona: go early, the light through the stained glass is unreal https://t.co/b6",
            38,
            urls=[W + "Sagrada_Fam%C3%ADlia"],
        )
    )
    bms.append(
        t(
            "archdaily_like",
            "Park Güell, Barcelona — Gaudí's mosaics and serpentine bench, best at sunset https://t.co/b7",
            68,
            urls=[W + "Park_G%C3%BCell"],
        )
    )
    bms.append(
        t(
            "archdaily_like",
            "Louis Kahn's Salk Institute: concrete, a channel of water, and the Pacific. Pure geometry and light https://t.co/b8",
            98,
            urls=[W + "Salk_Institute_for_Biological_Studies"],
        )
    )

    # retweet (twitter-cli reports the original's content for retweets)
    bms.append(
        t(
            "pg",
            "Startups take off when founders talk to users every single week. Not a survey — a conversation.",
            12,
            isRetweet=True,
            retweetedBy="sivers",
        )
    )

    folders = {
        "Read later": [bms[1]["id"], bms[20]["id"]],
        "Recipes": [b["id"] for b in bms if b["author"]["screenName"] == "kenji"],
    }
    return {"bookmarks": bms, "tweets": others, "folders": folders}


if __name__ == "__main__":
    screenshots()
    data = build()
    (HERE / "bookmarks.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(data['bookmarks'])} bookmarks, {len(data['tweets'])} other tweets")

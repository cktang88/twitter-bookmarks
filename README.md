# twitter-bookmarks

Turn your X bookmarks into an organized, searchable notebook for
[Fortress Notes](https://github.com/cktang88/fortress-notes): one note per bookmark,
filed into folders, with cross-cutting **kinds** (Books, Restaurants, Places to Visit…),
**places** and **topics**. The output is one file, `out/x-bookmarks.fortress.zip`, that
Fortress imports. (Not using Fortress? `tbm run --backup` also writes an Obsidian-style
vault with a browsable `index.html`.)

```bash
uv sync
cp .env.example .env          # add OPENROUTER_API_KEY, and your x.com cookies (below)
uv run tbm run                # fetch → enrich → summarize → organize → export
```

**Signing in to X**: paste two cookies, `auth_token` and `ct0` (DevTools ›
Application/Storage › Cookies › https://x.com), into `.env` as `TWITTER_AUTH_TOKEN` and
`TWITTER_CT0`, or leave them empty and `tbm` asks for them (hidden input, used for that
run only). Nothing reads your browser's cookie store or the Keychain. They are a full
login: keep `.env` private, and use a private-window session you log out of afterwards
if you want them to stop working once you're done.

Then in Fortress: **File › Import › Notes Package (.zip)…** and choose
`out/x-bookmarks.fortress.zip`. Its folders become folders; notes say "Imported from
twitter-bookmarks". Run `tbm` again later and import the new .zip: notes are refreshed in
place, new ones added, and notes you edited in Fortress are left alone. (An older Fortress
without that menu item imports the same file via File › Import › From OneNote… › Import
a File.)

Already imported the `out/vault` folder as Markdown files? That import ignores
subfolders, so everything landed in All Notes. `scripts/fortress_undo_markdown_import.py`
moves exactly those notes to Fortress's Trash (see its instructions; dry run first).

## What you get

**Each note**: a specific title, summary and key points (Claude Haiku 5.5 via OpenRouter;
it also reads attached pictures), then the post — or the whole **thread**, unrolled, with
what it replies to, **quoted posts** (nested), **posts linked by URL**, **X Articles** in
full, **pictures** (Fortress OCRs them, so search finds text in screenshots), and the
**readable text of every linked page** and PDF, since links rot. The post's date is the
note's date and its URL the note's source.

**Folders**: each bookmark lives in one folder, designed from your collection.

**Kinds, places, topics** — because one folder isn't enough (an AI book is also about the
future; a building is architecture *and* aesthetics; you want "all books" whatever their
folder, and "restaurants in Kyoto"):

- **Kind** — what it is: Article, Paper, Book, Video, Podcast, Film & TV, Music, Tool,
  Course, Restaurant, Place to Visit, Event, Product, Recipe, Person, Company, Game,
  Artwork (or Post). Up to two (a restaurant worth a trip is both).
- **Place** — "Barcelona, Spain", for restaurants, places to visit and events.
- **Creator** — author, director, maker ("by Nick Bostrom"), written on the note.
- **Topics** — 1-4 per note, cross-cutting, one name per subject across the collection
  ("ML" and "Machine Learning" become one).

In Fortress, **kinds are native**: every note carries its kinds, the sidebar lists
them (all your Books, whatever their folder), each note's Kind menu edits them, and
`kind:book` in search filters by them. Places and topics become **hub notes** in an
*Index* folder — *By place* (Barcelona, Spain…), *By topic* (AI, Future…) — each
listing its bookmarks, and every note starts with a line naming its facets:
**Book** · by Nick Bostrom · AI · Future (places and topics link to their hubs, which
then show up in the note's backlinks). A kind you change in Fortress stays yours:
re-imports only update kinds still as the last import set them.

In the backup (`--backup`) Markdown vault, facets are front-matter tags (`kind/book`,
`place/barcelona-spain`, `topic/ai`) plus hub notes for kinds too; in `index.html`
they are filters.

**Your corrections win.** Kinds, places and topics are automatic, but you can fix or add
any of them (custom kinds too: "Gift Idea", "Wine"):

```bash
uv run tbm tag https://x.com/bookworm/status/123 --kind Book --kind "Gift Idea" --add-topic Recommendations
uv run tbm tag 1860000000000007919 --place "Kyoto, Japan" --remove-topic Travel
uv run tbm tags                # every kind/place/topic with counts
uv run tbm export              # then re-import into Fortress
```

They're stored in `tags.toml` (edit it by hand if you prefer); the LLM never touches it.

## How it works

| Stage | What happens |
| --- | --- |
| `fetch` | The bookmark list via [twitter-cli](https://github.com/public-clis/twitter-cli)'s client, signed in with the two x.com cookies you paste (`TWITTER_AUTH_TOKEN`, `TWITTER_CT0`; never read from your browser or Keychain). X bookmark folders are recorded. |
| `enrich` | For posts that are replies or have replies, the conversation is fetched and the author's own reply chain around the bookmarked post becomes the thread — from reply ids and author ids, not guessed from the text. Quote stubs are fetched (depth 3, cycle-safe); links are fetched in parallel and their text extracted (trafilatura, with HTML whitespace normalized; PDFs with pdfium, reflowed); pictures are downloaded once, content-addressed. |
| `digest` | One structured-output LLM call per bookmark: title, summary, key points, kinds, places, creator, topics. Cached by a hash of its material — re-runs only summarize what changed. |
| `organize` | Folders from two LLM passes over titles + summaries: design a structure sized to the collection, then file bookmarks into it in batches (schema-checked; misses retried, else *Unsorted*); oversized folders get subfolders. **The author is a signal**: most accounts — companies, projects, single-topic people — post about the same thing, so the model sees per-author counts and, when filing, where each author's other bookmarks went (personal accounts that post about everything follow the content). New bookmarks go into existing folders; `--regroup` starts over. Topics and places are canonicalized across the collection. |
| `export` | The Fortress package (.zip). With `--backup` / `--format all`, also a Markdown vault and `index.html`. |
| `unbookmark` | Only when you ask: removes exported bookmarks from X (`--yes` to actually do it). |

Every stage is idempotent and resumable (atomic writes; per-bookmark state in `.cache/`).
No embedding model ships here: Fortress does its own late-interaction (ColBERT) search and
related notes once imported. Without an API key everything still runs; titles fall back to
the post text and folders to your X bookmark folders and prolific authors.

## Commands

```bash
uv run tbm run [--regroup] [--refresh] [--no-fetch]
uv run tbm fetch | enrich [--refresh] | digest [--redo] | organize [--regroup]
uv run tbm export [--format fortress|markdown|html|all]
uv run tbm tag REF... [--kind K]... [--place P]... [--add-topic T]... [--remove-topic T]... [--clear]
uv run tbm tags | status
uv run tbm unbookmark [--yes]
```

Settings are in [`.env.example`](.env.example): the LLM (`anthropic/claude-haiku-5.5` by
default; see [Model](#model); `typesafe/jev-router` lets OpenRouter pick per request), folder size, paths.

### Model

Uses `anthropic/claude-haiku-5.5` via OpenRouter. To use Meta's muse-ember, set
`LLM_MODEL=meta/muse-ember-1.1:free`: `meta/` models are sent to Meta's endpoint first
(`provider.order: ["meta"]`, fallbacks allowed), and `:free` models default to
`LLM_CONCURRENCY=2` and wait at least 60 s (or `Retry-After`) after HTTP 429. The
`max_tokens` budgets are sized for muse-ember's reasoning (digest 8000, folders
24000/16000, topic tidy-up 32000; caps only, Haiku uses far less).

Eval 2026-12-09 with the repo's prompts and schemas on `tests/fixtures/bookmarks.json`
(enriched). Reasoning effort: the app sends none, so each model's default.

| Use case | n | muse-ember-1.1:free | claude-haiku-5.5 |
|---|---|---|---|
| digest (schema-valid, kinds/places/creator right, picture described) | 10 | 10/10; 5.4 s median; 2,650 out tok median | 9/10; 2.3 s median; 165 out tok median |
| organize (all 47 filed, no Unsorted, valid JSON) | 1 run | pass; 154 s; ~12k out tok median per call | pass; 34 s; 1,880 out tok median per call |

Digest: muse-ember is better. Haiku's miss was a vague summary of a picture, and it also
broke prompt rules muse-ember kept (key points over 12 words, a creator on plain posts,
extra kinds). Organize: one run per model, at the older, smaller token budgets. muse-ember's
folders glued unrelated topics together ("Cooking, Restaurants and Fitness") in both the
eval and the review runs, a quality loss; in review the topic tidy-up still ran out of
tokens at 16000 in 2 of 3 muse runs, hence 32000. Haiku stays the default for folder quality
and speed.

muse-ember-1.1:free is free only until Dec 15 2026 and limited to 20 requests/min and
1000/day: 500 bookmarks take 25+ minutes, and more than ~1000 need runs on several days
(failed digests are retried next run). Haiku 5.5 costs $0.10/$0.50 per M input/output
tokens (this eval: $0.0047 digest + $0.0052 organize).

## Tests

```bash
uv run pytest                                             # unit tests
uv run python tests/e2e.py                                # whole pipeline on a fixture
uv run python tests/e2e.py --fortress ../fortress-notes   # …and import into a real Fortress backend
```

The end-to-end test runs everything for real except X itself: 47 fixture bookmarks in
twitter-cli's JSON shape (threads, replies, nested and stub quotes, an X Article, PDFs,
screenshots, a video, failing links, books, a film, restaurants, places to visit). It checks
folders (same-topic notes together, a single-topic author's bookmarks together), facets
(the Books hub spans folders, the AI book is also about the future, Barcelona's hub has both
Gaudí sights, a manual custom kind gets its own hub), then imports into a Fortress backend
on a scratch folder: hubs and links resolve, a re-import changes nothing, new bookmarks are
filed into the right folders, and Fortress search finds text that only appears in a
screenshot.

## Notes

- The first fetch makes one X request per bookmark that is or could be part of a thread;
  twitter-cli paces requests (≈2.5 s each), so a large first run takes a while. Later runs
  only do new bookmarks.
- Dependencies follow a 7-day supply-chain cooldown (`exclude-newer = "7 days"` in
  `pyproject.toml`, as in fortress-notes), so the lockfile also resolves under a global
  uv `exclude-newer`. The one exception is twitter-cli 0.9.0 (needed for threads); see
  the comment there.

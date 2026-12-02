# twitter-bookmarks

Turn your X bookmarks into an organized, searchable notebook — one note per bookmark,
filed into folders that come from the content itself — and import it into
[Fortress Notes](https://github.com/cktang88/fortress-notes) (or open it as an Obsidian vault).

```bash
uv sync
cp .env.example .env          # add OPENROUTER_API_KEY
uv run tbm run                # fetch → enrich → summarize → organize → export
```

Then in Fortress: **File › Import › From OneNote… › Import a file** and drop
`out/x-bookmarks.fortress.zip`. (It's Fortress's manifest format, the one its OneNote
importer reads; Fortress labels the notes as an import from that path.)

## What a note contains

- A specific **title**, a short **summary** and **key points** (Claude Haiku 5.5 via
  OpenRouter, which also reads attached pictures — screenshot-only posts get real summaries).
- The **post**, or the whole **thread** if it was one — unrolled, with the bookmarked post
  marked; if it was a reply, the posts it replies to; **quoted posts** (nested quotes too)
  and **posts linked by URL**; **X Articles** in full.
- **Pictures** (and video posters) stored in the note; Fortress OCRs them, so search finds
  the text in screenshots.
- The **readable text of every linked page** (web pages, PDFs), kept because links rot.
- **Related notes** as real note links.
- The post's date as the note's date, and its URL as the note's source.

## How it works

| Stage | What happens |
| --- | --- |
| `fetch` | The bookmark list via [twitter-cli](https://github.com/public-clis/twitter-cli)'s client, using your browser's x.com cookies (no API key). X bookmark folders are recorded. |
| `enrich` | For posts that are replies or have replies, the conversation is fetched and the author's own reply chain around the bookmarked post becomes the thread — from reply ids and author ids, not guessed from the text. Quote stubs are fetched (depth 3, cycle-safe); links are fetched in parallel and their text extracted (trafilatura, PDFs with pdfium); pictures are downloaded once, content-addressed. |
| `digest` | One structured-output LLM call per bookmark (title, summary, key points), cached by a hash of its material — re-runs only summarize what changed. |
| `organize` | Each bookmark is encoded by a late-interaction model ([mLateOn](https://huggingface.co/lightonai/mLateOn) via [PyLate](https://github.com/lightonai/pylate)): a vector per token, not one per note. Every pair is scored with ColBERT **MaxSim**, then corrected for hubness (CSLS) so long, generic notes don't look similar to everything. Folders are built top-down by spectral clustering on that similarity graph, choosing the number of folders per level by silhouette score; small groups fold into their nearest sibling; depth follows the data. The LLM names each level's folders together, so siblings get distinct names. |
| `export` | A Fortress manifest zip and an Obsidian-style vault from the same notes. |
| `unbookmark` | Only when you ask: removes exported bookmarks from X (`--yes` to actually do it). |

Every stage is idempotent and resumable (atomic writes; per-bookmark state in `.cache/`).
On later runs, **new bookmarks are filed into the existing folders** (most similar folder)
instead of reshuffling everything; `tbm run --recluster` rebuilds the tree. Re-importing
into Fortress refreshes notes in place — stable page and block ids — and leaves notes you
edited in Fortress alone.

## Commands

```bash
uv run tbm run [--recluster] [--refresh] [--no-fetch]
uv run tbm fetch | enrich [--refresh] | digest [--redo] | organize [--recluster]
uv run tbm export [--format fortress|markdown|both]
uv run tbm unbookmark [--yes]
uv run tbm status
```

Settings are in [`.env.example`](.env.example) (LLM model — e.g. `typesafe/jev-router` —,
embedding model, folder sizes, paths).

## Tests

```bash
uv run pytest                                             # unit tests
uv run python tests/e2e.py                                # whole pipeline on a fixture
uv run python tests/e2e.py --fortress ../fortress-notes   # …and import into a real Fortress backend
```

The end-to-end test runs everything for real except X itself: 39 fixture bookmarks in
twitter-cli's JSON shape (threads, replies, nested and stub quotes, an X Article, PDFs,
screenshots, a video, links that fail). With `--fortress` it starts a Fortress backend on a
scratch folder, imports the export, checks folders, links and text coverage, re-imports it
(nothing changes), adds new bookmarks (filed into the right folders, the rest refreshed in
place) and searches Fortress for text that only appears in a screenshot.

## Notes

- First fetch makes one X request per bookmark that is or could be part of a thread;
  twitter-cli paces requests (≈2.5 s each), so a large first run takes a while. Later runs
  only do new bookmarks.
- `sentence-transformers` stays at PyLate's pin (5.3.0): newer releases load mLateOn's
  projection layers incorrectly. Everything else is on current releases.

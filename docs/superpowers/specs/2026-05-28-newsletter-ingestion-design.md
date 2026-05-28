# Newsletter Ingestion Design

**Date:** 2026-05-28
**Status:** Approved (pending spec review)

## Goal

Add ANTM newsletter scans as a second knowledge source alongside the
wellspringquestions.com site mirror. Newsletters are multi-page PDFs exported
from the user's iCloud Notes account (one PDF per issue). They must be OCR'd to
text and ingested into the same Qdrant collection so a single query searches both
sources, with citations that name the issue and page.

## Constraint that shapes the architecture

Apple Vision OCR is macOS-only and cannot run inside the Linux `app` container.
Work therefore splits into a host stage (OCR) and a container stage (ingest),
mirroring the existing `scripts/scrape.sh` (host) + `src.ingest` (container)
pattern. The two stages communicate through cached text files on disk.

## Inputs

- PDFs at `sword-and-trowel/{season}-YYYY.pdf`, e.g. `winter-2013.pdf`. (The
  newsletter is titled *Sword and Trowel*; `sword-and-trowel/` is the input dir
  and is gitignored so private scans are never committed.)
- Seasons: `winter | spring | summer | fall` (accept `autumn` as alias for `fall`).
- Each PDF is one issue, with multiple scanned pages. Scans are image-only
  (no text layer) in the common case, but a text layer is used when present.

## Stage 1 — OCR (host)

Script: `scripts/ocr_newsletters.py` (host Python; not run in Docker).

1. Walk `sword-and-trowel/*.pdf`.
2. For each PDF, open with **PyMuPDF** (`fitz`). For each page:
   - If the page has a real embedded text layer (`page.get_text()` returns
     meaningful text above a small char threshold), use that text directly and
     skip OCR.
   - Otherwise render the page to a PNG at ~300 DPI and OCR it with Apple Vision.
3. Write each page's text to `data/newsletters_text/{season}-YYYY/page-NN.txt`
   (NN zero-padded, 1-based). This cache means re-ingest never re-OCRs; OCR only
   runs when the `.txt` is missing or `--force` is passed.
4. Print a per-issue summary (pages OCR'd, pages from text layer, pages failed).

### OCR engine

Apple Vision, invoked one of two ways (decided at implementation time based on
the user's install constraints — note the standing rule to avoid `chown`-ing
Homebrew on this multi-user Mac):

- **Preferred:** a small self-contained Swift helper compiled with `swiftc`
  (`VNRecognizeTextRequest` over the rendered PNG). No Homebrew dependency.
- **Fallback:** `ocrit` via Homebrew, if a brew install succeeds cleanly.

The PNG rendering is done by PyMuPDF either way, so the OCR helper only needs to
turn one image into text.

## Stage 2 — Ingest (container)

CLI: `src/ingest_newsletters.py` (new Click command, run in the `app` container
exactly like `src.ingest`).

1. Walk `data/newsletters_text/*/page-NN.txt`, grouped by issue directory.
2. Parse the issue directory name `{season}-YYYY`:
   - `title` = `"Sword and Trowel — {Season} {YYYY}"` (season title-cased).
   - `source_id` = `"newsletter://{season}-YYYY"`.
   - Season order index (`winter=0, spring=1, summer=2, fall=3`) + year give a
     stable sort key for logging/ordering; not required for correctness.
3. Concatenate or process pages in page order. Each page's text is chunked with
   the existing `chunk_text` (same `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS`).
   Chunking is per-page so a chunk never straddles two pages and page-level
   citation stays accurate.
4. For each chunk, embed with the existing `EmbedClient` and upsert via `Store`.

### Identity and dedup

- `point_id` = `uuid5(NAMESPACE, "newsletter://{season}-YYYY#pNN-cK")` where NN is
  the page number and K the chunk index within that page. Stable across re-runs.
- Dedup by content hash is unchanged: a page whose OCR text hasn't changed
  produces the same chunk hashes and is skipped.

### Payload

Reuse the existing point payload, adding one field:

- `url` = `source_id` (`newsletter://winter-2013`).
- `title` = `"Sword and Trowel — Winter 2013, p.2"` (page appended).
- `source` = `"newsletter"` (new field).

`source` distinguishes newsletter points from site points in citations and
enables optional future filtering. This requires a minimal change to
`Store.upsert` to accept an optional `source` parameter defaulting to `"site"`,
so existing site ingestion is unaffected and pre-existing points (no `source`
field) are treated as `"site"` at query time.

## Untouched components

`src/chunk.py`, `src/embed.py`, `src/query.py`, `src/parse.py`, and the existing
`src/ingest.py` are unchanged. `src/store.py` gets only the additive optional
`source` parameter. Newsletters flow into the same `wellspring` collection, so
queries search site + newsletters together with no `query.py` changes (citation
formatting may optionally surface `source`/`title` more richly, but is not
required for correctness).

## New dependency

- `PyMuPDF` added to `pyproject.toml`. Used host-side in Stage 1 for PDF page
  rendering and text-layer detection. The Apple Vision OCR tool is a host-only
  binary, not a Python dependency.

## Workflow (end to end)

```bash
# 1. Export issues from iCloud Notes as PDFs into sword-and-trowel/
#    named like winter-2013.pdf

# 2. OCR on the host (Mac)
python scripts/ocr_newsletters.py            # writes data/newsletters_text/

# 3. Ingest in the container
docker compose run --rm app python -m src.ingest_newsletters

# 4. Query (unchanged) — answers now cite both sources
docker compose run --rm app python -m src.query "What did the 2013 winter issue say about ...?"
```

## Error handling

- Missing `sword-and-trowel/` or no PDFs: Stage 1 exits with a clear message.
- A PDF that fails to open: log and skip, continue with the rest.
- A page that fails OCR: log, write no `.txt` for that page, count as failed; the
  rest of the issue still ingests.
- Stage 2 with no `data/newsletters_text/`: clear message telling the user to run
  Stage 1 first.

## Testing

- `chunk` / `embed` / `store` already covered by existing behavior; the new
  `source` param is exercised by a small unit test on `Store.upsert` payload.
- Filename/issue parsing (`{season}-YYYY` → title / id / sort key, including the
  `autumn`→`fall` alias and a malformed-name fallback) gets focused unit tests.
- An end-to-end smoke test on one small fixture PDF (a 1-2 page text-layer PDF so
  no Apple Vision is needed in CI) verifies Stage 1 → text files → Stage 2 →
  points in a throwaway collection.

## Out of scope (YAGNI)

- Separate newsletters collection / per-source query routing.
- Sidecar metadata files.
- Automated extraction from iCloud Notes (manual PDF export is the input).
- Image preprocessing (deskew/denoise) beyond what Apple Vision does itself —
  add later only if OCR quality is poor.

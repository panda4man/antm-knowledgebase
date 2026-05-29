from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import click
import fitz  # PyMuPDF

# A function that takes a PNG file path and returns recognized text.
OcrFn = Callable[[str], str]

DEFAULT_MIN_TEXT_CHARS = 50
DEFAULT_DPI = 300


def extract_or_ocr_page(page, ocr_fn: OcrFn, min_text_chars: int = DEFAULT_MIN_TEXT_CHARS) -> str:
    """Return a page's text, preferring an embedded text layer, else OCR.

    If the embedded text layer has at least ``min_text_chars`` non-whitespace
    characters, it is used directly. Otherwise the page is rendered to a PNG and
    passed to ``ocr_fn``.
    """
    layer = page.get_text("text").strip()
    if len("".join(layer.split())) >= min_text_chars:
        return layer

    pix = page.get_pixmap(dpi=DEFAULT_DPI)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    try:
        pix.save(tmp.name)
        return ocr_fn(tmp.name).strip()
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def process_pdf(
    pdf_path: Path,
    out_dir: Path,
    ocr_fn: OcrFn,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    force: bool = False,
) -> int:
    """Extract every page of ``pdf_path`` to ``out_dir/page-NN.txt``.

    Returns the number of pages processed. Existing page files are kept unless
    ``force`` is True.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    try:
        for i, page in enumerate(doc, 1):
            txt_path = out_dir / f"page-{i:02d}.txt"
            if txt_path.exists() and not force:
                continue
            text = extract_or_ocr_page(page, ocr_fn=ocr_fn, min_text_chars=min_text_chars)
            txt_path.write_text(text, encoding="utf-8")
        return doc.page_count
    finally:
        doc.close()


_SCRIPT_DIR = Path(__file__).resolve().parent
_SWIFT_SRC = _SCRIPT_DIR / "vision_ocr.swift"
_SWIFT_BIN = _SCRIPT_DIR / "vision_ocr"


def _ensure_vision_binary() -> Path:
    """Compile the Swift Vision helper on first use (or if the source is newer)."""
    if not _SWIFT_BIN.exists() or _SWIFT_SRC.stat().st_mtime > _SWIFT_BIN.stat().st_mtime:
        subprocess.run(
            ["swiftc", "-O", str(_SWIFT_SRC), "-o", str(_SWIFT_BIN)],
            check=True,
        )
    return _SWIFT_BIN


def apple_vision_ocr(png_path: str) -> str:
    """OCR a single PNG using the compiled Apple Vision helper (macOS only)."""
    binary = _ensure_vision_binary()
    result = subprocess.run(
        [str(binary), png_path],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


@click.command()
@click.option(
    "--pdf-dir",
    default="sword-and-trowel",
    help="Directory of newsletter PDFs (default: sword-and-trowel)",
)
@click.option(
    "--out-dir",
    default="data/newsletters_text",
    help="Where to write per-page text (default: data/newsletters_text)",
)
@click.option("--force", is_flag=True, help="Re-OCR pages even if cached text exists")
def main(pdf_dir: str, out_dir: str, force: bool) -> None:
    """Stage 1 (host): OCR newsletter PDFs into cached per-page text files."""
    pdf_root = Path(pdf_dir).resolve()
    out_root = Path(out_dir).resolve()
    if not pdf_root.is_dir():
        raise SystemExit(f"pdf dir not found: {pdf_root}")

    pdfs = sorted(pdf_root.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no .pdf files in {pdf_root}")

    total_pages = 0
    for pdf in pdfs:
        stem = pdf.stem
        issue_out = out_root / stem
        click.echo(f"[{stem}] processing {pdf.name} ...", err=True)
        pages = process_pdf(pdf, issue_out, ocr_fn=apple_vision_ocr, force=force)
        total_pages += pages
        click.echo(f"[{stem}] {pages} pages -> {issue_out}", err=True)

    click.echo(f"done: {len(pdfs)} issues, {total_pages} pages")


if __name__ == "__main__":
    main()

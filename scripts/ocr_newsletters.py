from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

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
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        pix.save(tmp.name)
        return ocr_fn(tmp.name).strip()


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

import fitz  # PyMuPDF

from scripts.ocr_newsletters import extract_or_ocr_page, process_pdf


def _make_pdf(path, page_texts):
    """Build a PDF where each entry in page_texts is one page's text.
    An empty string produces a blank (text-layer-free) page."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=14)
    doc.save(str(path))
    doc.close()


def test_uses_text_layer_when_present(tmp_path):
    pdf = tmp_path / "spring-2001.pdf"
    _make_pdf(pdf, ["Hello from the text layer of this newsletter page."])
    doc = fitz.open(str(pdf))
    calls = []

    def fake_ocr(png_path):
        calls.append(png_path)
        return "OCR SHOULD NOT RUN"

    text = extract_or_ocr_page(doc[0], ocr_fn=fake_ocr, min_text_chars=10)
    doc.close()
    assert "text layer" in text
    assert calls == []  # OCR not invoked when a text layer exists


def test_falls_back_to_ocr_on_blank_page(tmp_path):
    pdf = tmp_path / "winter-2013.pdf"
    _make_pdf(pdf, [""])  # blank page, no text layer
    doc = fitz.open(str(pdf))

    def fake_ocr(png_path):
        return "text recovered by ocr"

    text = extract_or_ocr_page(doc[0], ocr_fn=fake_ocr, min_text_chars=10)
    doc.close()
    assert text == "text recovered by ocr"


def test_process_pdf_writes_one_txt_per_page(tmp_path):
    pdf = tmp_path / "summer-2020.pdf"
    _make_pdf(pdf, ["Page one body text here.", "Page two body text here."])
    out_dir = tmp_path / "out"

    n = process_pdf(pdf, out_dir, ocr_fn=lambda p: "unused", min_text_chars=10)

    assert n == 2
    assert (out_dir / "page-01.txt").read_text().strip() == "Page one body text here."
    assert (out_dir / "page-02.txt").read_text().strip() == "Page two body text here."


def test_process_pdf_skips_existing_unless_force(tmp_path):
    pdf = tmp_path / "fall-2009.pdf"
    _make_pdf(pdf, ["Original page text."])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "page-01.txt").write_text("cached")

    # Without force: existing cache is kept.
    process_pdf(pdf, out_dir, ocr_fn=lambda p: "unused", min_text_chars=10)
    assert (out_dir / "page-01.txt").read_text() == "cached"

    # With force: re-extracted.
    process_pdf(pdf, out_dir, ocr_fn=lambda p: "unused", min_text_chars=10, force=True)
    assert (out_dir / "page-01.txt").read_text().strip() == "Original page text."

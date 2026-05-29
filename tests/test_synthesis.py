import src.query as q
from src.query import _map_extract, _parse_extraction, generate_answer
from src.store import SearchHit


def _hit(url, chunk_text):
    return SearchHit(url=url, title="", chunk_text=chunk_text, score=1.0)


# --- _parse_extraction: NONE/empty -> None, else stripped text ---

def test_parse_extraction_none_variants():
    assert _parse_extraction("NONE") is None
    assert _parse_extraction("  none  ") is None
    assert _parse_extraction("") is None
    assert _parse_extraction("   ") is None


def test_parse_extraction_keeps_real_text():
    assert _parse_extraction("  Founded in 1956.  ") == "Founded in 1956."


# --- _map_extract: per-chunk, filters NONE, preserves 1-based original index ---

def test_map_extract_filters_none_and_keeps_indices(monkeypatch):
    # Only the 2nd passage is relevant; map runs per-chunk and the others say NONE.
    def fake_chat(messages):
        user = messages[-1]["content"]
        if "Passage [2]" in user:
            return "Church in India: Kharagpur"
        return "NONE"

    monkeypatch.setattr(q, "_chat_once", fake_chat)
    hits = [_hit("a", "noise"), _hit("b", "kharagpur india"), _hit("c", "noise")]
    out = _map_extract("was there a church in india", hits)
    assert out == [(2, "Church in India: Kharagpur")]


# --- generate_answer: reduce only over extracted evidence; all-NONE short-circuits ---

def test_generate_answer_reduces_extracted_evidence(monkeypatch):
    calls = {"reduce": 0}

    def fake_chat(messages):
        user = messages[-1]["content"]
        if "Passage [" in user:                       # map step
            return "Kharagpur India church" if "Passage [1]" in user else "NONE"
        calls["reduce"] += 1                            # reduce step
        return "Yes, Christian Life Church Kharagpur India [1]."

    monkeypatch.setattr(q, "_chat_once", fake_chat)
    hits = [_hit("a", "kharagpur india"), _hit("b", "noise")]
    ans = generate_answer("was there a church in india", hits)
    assert ans == "Yes, Christian Life Church Kharagpur India [1]."
    assert calls["reduce"] == 1


def test_generate_answer_not_found_when_all_none(monkeypatch):
    calls = {"reduce": 0}

    def fake_chat(messages):
        user = messages[-1]["content"]
        if "Passage [" in user:
            return "NONE"
        calls["reduce"] += 1
        return "should not be called"

    monkeypatch.setattr(q, "_chat_once", fake_chat)
    hits = [_hit("a", "noise"), _hit("b", "noise")]
    ans = generate_answer("unanswerable", hits)
    assert ans == "Not found in source material."
    assert calls["reduce"] == 0                         # no reduce call when nothing extracted

import json

from src.eval import (
    GoldRecord,
    _format_comparison,
    evaluate,
    hit_at_k,
    hit_is_relevant,
    load_gold,
    mrr,
    recall_at_k,
    relevant_ranks,
)
from src.store import SearchHit


def _hit(url, chunk_text="", title="", score=1.0):
    return SearchHit(url=url, title=title, chunk_text=chunk_text, score=score)


# --- relevance keying ---

def test_hit_is_relevant_by_url():
    rec = GoldRecord(question="q", relevant_urls={"a"})
    assert hit_is_relevant(_hit("a"), rec)
    assert not hit_is_relevant(_hit("b"), rec)


def test_hit_is_relevant_by_substring():
    rec = GoldRecord(question="q", relevant_urls=set(), relevant_substrings=["1956"])
    assert hit_is_relevant(_hit("x", chunk_text="founded in 1956 by"), rec)
    assert not hit_is_relevant(_hit("x", chunk_text="no year here"), rec)


# --- relevant_ranks ---

def test_relevant_ranks_are_one_based():
    assert relevant_ranks([False, True, False, True]) == [2, 4]
    assert relevant_ranks([False, False]) == []


# --- recall@k ---

def test_recall_at_k_boundaries():
    rel = [False, True, False, True]  # relevant at ranks 2 and 4
    assert recall_at_k(rel, n_relevant=2, k=1) == 0.0
    assert recall_at_k(rel, n_relevant=2, k=2) == 0.5
    assert recall_at_k(rel, n_relevant=2, k=4) == 1.0


def test_recall_at_k_zero_relevant():
    assert recall_at_k([False, False], n_relevant=0, k=5) == 0.0


def test_recall_capped_at_n_relevant():
    # More relevant hits retrieved than distinct targets -> capped at 1.0
    assert recall_at_k([True, True, True], n_relevant=2, k=3) == 1.0


# --- hit@k ---

def test_hit_at_k():
    rel = [False, False, True]
    assert not hit_at_k(rel, 2)
    assert hit_at_k(rel, 3)


# --- mrr ---

def test_mrr_first_relevant_rank():
    assert mrr([False, True, False]) == 0.5
    assert mrr([True, False]) == 1.0


def test_mrr_none_relevant_is_zero():
    assert mrr([False, False, False]) == 0.0


# --- evaluate aggregation ---

def test_evaluate_aggregates_over_queries():
    records = [
        GoldRecord(question="q1", relevant_urls={"a"}),
        GoldRecord(question="q2", relevant_urls={"b"}),
    ]
    ranked = {
        # q1: relevant "a" at rank 1
        "q1": [_hit("a"), _hit("z")],
        # q2: relevant "b" at rank 2
        "q2": [_hit("z"), _hit("b")],
    }

    def search_fn(q):
        return ranked[q]

    out = evaluate(records, search_fn, k_values=[1, 2])
    assert out["n_queries"] == 2
    # MRR: (1/1 + 1/2) / 2 = 0.75
    assert out["aggregate"]["mrr"] == 0.75
    # Recall@1: q1 finds a (1.0), q2 finds nothing (0.0) -> 0.5
    assert out["aggregate"]["recall"][1] == 0.5
    # Recall@2: both found -> 1.0
    assert out["aggregate"]["recall"][2] == 1.0
    # Hit@1: only q1 -> 0.5 ; Hit@2: both -> 1.0
    assert out["aggregate"]["hit"][1] == 0.5
    assert out["aggregate"]["hit"][2] == 1.0


def test_evaluate_records_first_relevant_rank():
    records = [GoldRecord(question="q", relevant_urls={"b"})]

    def search_fn(q):
        return [_hit("a"), _hit("b"), _hit("c")]

    out = evaluate(records, search_fn, k_values=[3])
    assert out["per_query"][0]["first_relevant_rank"] == 2


# --- load_gold ---

def test_load_gold_parses_jsonl(tmp_path):
    p = tmp_path / "gold.jsonl"
    p.write_text(
        json.dumps({"question": "q1", "relevant_urls": ["a", "b"]}) + "\n"
        + "\n"  # blank line ignored
        + json.dumps(
            {"question": "q2", "relevant_urls": ["c"], "relevant_substrings": ["x"],
             "note": "hi"}
        ) + "\n",
        encoding="utf-8",
    )
    recs = load_gold(p)
    assert len(recs) == 2
    assert recs[0].relevant_urls == {"a", "b"}
    assert recs[1].relevant_substrings == ["x"]
    assert recs[1].note == "hi"


# --- _format_comparison ---

def _results(mrr_val, recall1, hit1, per_query):
    return {
        "aggregate": {"mrr": mrr_val, "recall": {1: recall1}, "hit": {1: hit1}},
        "per_query": per_query,
    }


def test_format_comparison_signed_deltas_and_rank_changes():
    current = _results(
        0.80, 0.50, 0.50,
        [
            {"question": "q1", "first_relevant_rank": 1},  # was 3 -> improved
            {"question": "q2", "first_relevant_rank": 2},  # was 2 -> unchanged
            {"question": "q3", "first_relevant_rank": 2},  # was None -> improved
            {"question": "q4", "first_relevant_rank": 4},  # was 1 -> regressed
        ],
    )
    baseline = _results(
        0.70, 0.25, 0.50,
        [
            {"question": "q1", "first_relevant_rank": 3},
            {"question": "q2", "first_relevant_rank": 2},
            {"question": "q3", "first_relevant_rank": None},
            {"question": "q4", "first_relevant_rank": 1},
        ],
    )
    out = _format_comparison(current, baseline, [1])
    assert "+0.100" in out          # ΔMRR
    assert "+0.250" in out          # ΔR@1
    assert "2 improved" in out
    assert "1 regressed" in out
    assert "1 unchanged" in out


def test_format_comparison_handles_json_string_keys():
    # A baseline loaded from JSON has string k-keys; current has int keys.
    current = _results(0.80, 0.50, 0.50, [])
    baseline = json.loads(json.dumps(_results(0.70, 0.25, 0.50, [])))
    out = _format_comparison(current, baseline, [1])
    assert "+0.100" in out
    assert "+0.250" in out

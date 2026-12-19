"""Low-confidence fallback and follow-up retrieval."""
import io

from app.core.config import settings
from app.services import retrieval


def _index(client, name: str, text: str) -> None:
    resp = client.post("/api/v1/ingest/upload", files={"file": (name, io.BytesIO(text.encode()), "text/plain")})
    assert resp.status_code == 200


def test_nothing_above_threshold_still_returns_flagged_candidates(client, monkeypatch):
    _index(client, "orion-charter.txt", "Project Orion is the internal codename for the new billing platform.")
    monkeypatch.setattr(settings, "similarity_threshold", 1.01)  # nothing can pass
    monkeypatch.setattr(retrieval, "RERANK_CONFIDENT_SCORE", 1.01)

    chunks, _ = retrieval.retrieve_chunks("what is this project called?")

    assert 0 < len(chunks) <= retrieval.LOW_CONFIDENCE_FALLBACK_K
    assert all(c["low_confidence"] for c in chunks)
    assert retrieval.is_low_confidence(chunks)


def test_confident_results_are_not_flagged(client):
    _index(client, "orion-rollout.txt", "Project Orion rolls out region by region using blue-green deployments.")
    chunks, _ = retrieval.retrieve_chunks("How does Project Orion roll out using blue-green deployments?")
    assert chunks and not retrieval.is_low_confidence(chunks)


def _fake_retrieval(confident_for: str):
    calls = []

    def fake(query, top_k_rerank=None):
        calls.append(query)
        confident = confident_for in query
        return [{"id": query, "text": query, "low_confidence": not confident}], {"rerank_ms": 1.0}

    return fake, calls


def test_follow_up_is_retried_with_the_previous_question(monkeypatch):
    fake, calls = _fake_retrieval(confident_for="blue-green")
    monkeypatch.setattr(retrieval, "retrieve_chunks", fake)

    chunks, timings = retrieval.retrieve_for_conversation(
        "why not other approaches?", previous_question="Why does Orion use blue-green deployments?"
    )

    assert calls == ["why not other approaches?", "Why does Orion use blue-green deployments? why not other approaches?"]
    assert not retrieval.is_low_confidence(chunks)
    assert timings["rerank_ms"] == 2.0  # both searches are accounted for


def test_confident_question_is_not_mixed_with_the_previous_one(monkeypatch):
    fake, calls = _fake_retrieval(confident_for="guardrails")
    monkeypatch.setattr(retrieval, "retrieve_chunks", fake)

    retrieval.retrieve_for_conversation("How do the guardrails work?", previous_question="What is RRF?")

    assert calls == ["How do the guardrails work?"]  # a change of topic searches cleanly


def test_follow_up_keeps_the_original_result_when_context_does_not_help(monkeypatch):
    fake, calls = _fake_retrieval(confident_for="never")
    monkeypatch.setattr(retrieval, "retrieve_chunks", fake)

    chunks, _ = retrieval.retrieve_for_conversation("hello", previous_question="What is RRF?")

    assert len(calls) == 2 and chunks[0]["id"] == "hello"


def test_previous_question_is_the_latest_user_turn():
    from app.api.v1.endpoints.chat import _previous_question

    history = [
        {"role": "user", "content": "What is RRF?"},
        {"role": "assistant", "content": "It fuses rankings [1]."},
        {"role": "user", "content": "And the reranker?"},
        {"role": "assistant", "content": "A cross-encoder [2]."},
    ]
    assert _previous_question(history) == "And the reranker?"
    assert _previous_question([]) is None


def test_previous_question_skips_follow_ups_that_found_nothing():
    from app.api.v1.endpoints.chat import _previous_question

    history = [
        {"role": "user", "content": "How does METIS combine dense and BM25 retrieval?"},
        {"role": "assistant", "content": "It fuses both rankings with RRF [1]."},
        {"role": "user", "content": "why not other approaches"},
        {"role": "assistant", "content": "Based on the available documents, I don't have sufficient information."},
    ]
    assert _previous_question(history) == "How does METIS combine dense and BM25 retrieval?"
    # With no cited answer at all, fall back to the latest question.
    assert _previous_question(history[2:]) == "why not other approaches"


def test_reranker_rescues_a_relevant_passage_below_the_similarity_threshold(client, monkeypatch):
    _index(client, "ops-notes.txt", "Ingestion runs one document at a time and removes partial chunks when indexing fails.")
    monkeypatch.setattr(settings, "similarity_threshold", 1.01)  # vector similarity alone never passes
    monkeypatch.setattr(retrieval, "RERANK_CONFIDENT_SCORE", 0.0)  # the cross-encoder vouches

    chunks, timings = retrieval.retrieve_chunks("How is ingestion made robust?")

    assert chunks and not retrieval.is_low_confidence(chunks)
    assert "rerank_ms" in timings and "bm25_ms" in timings

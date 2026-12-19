"""Provider request options, checked against a fake OpenAI-compatible client
(the suite never calls a hosted model)."""
import asyncio
from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.services import generation
from app.services.generation import (
    CitationStreamNormalizer,
    _ProviderInfo,
    _request_options,
    normalize_citations,
)

GROQ_URL = "https://api.groq.com/openai/v1"


def test_default_groq_model_is_not_the_retired_llama():
    # The code default, independent of any developer .env.
    from app.core.config import Settings

    assert Settings.model_fields["groq_model"].default == "openai/gpt-oss-120b"


def test_gpt_oss_on_groq_gets_low_reasoning_and_no_reasoning_text():
    provider = _ProviderInfo("groq", GROQ_URL, "key", "openai/gpt-oss-120b", True)
    extra = _request_options(provider)["extra_body"]
    assert extra == {"reasoning_effort": settings.groq_reasoning_effort, "include_reasoning": False}


def test_other_models_and_providers_get_no_extra_fields():
    assert _request_options(_ProviderInfo("groq", GROQ_URL, "key", "qwen/qwen3.6-27b", True)) == {}
    assert _request_options(_ProviderInfo("openai", None, "key", "gpt-4o-mini", True)) == {}
    assert _request_options(_ProviderInfo("ollama", "http://localhost:11434/v1", "ollama", "llama3.2:3b", False)) == {}


def test_stream_sends_options_and_yields_only_answer_content(monkeypatch):
    captured = {}

    def delta(content=None, reasoning=None):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, reasoning=reasoning))])

    class FakeStream:
        def __init__(self):
            self._chunks = iter([
                delta(reasoning="thinking..."),
                delta(content="Grounded "),
                delta(content="answer 【"),
                delta(content="1】."),
                SimpleNamespace(choices=[]),  # usage-only final chunk
            ])

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._chunks)
            except StopIteration:
                raise StopAsyncIteration from None

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return FakeStream()

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    provider = _ProviderInfo("groq", GROQ_URL, "key", "openai/gpt-oss-120b", True)
    monkeypatch.setattr(generation, "_select_provider", lambda model=None: provider)
    monkeypatch.setattr(generation, "_build_client", lambda p: fake_client)

    async def collect():
        chunks = [{"text": "Policy text.", "metadata": {"document_name": "policy.md", "page_number": 1}}]
        return [t async for t in generation.stream_completion("What is the policy?", chunks)]

    tokens = asyncio.run(collect())
    assert "".join(tokens) == "Grounded answer [1]."
    assert captured["model"] == "openai/gpt-oss-120b"
    assert captured["extra_body"]["reasoning_effort"] == settings.groq_reasoning_effort


# ─── Citation marker normalisation ────────────────────────────────────────────


@pytest.mark.parametrize("raw, expected", [
    ("Fusion sums reciprocal ranks【1】.", "Fusion sums reciprocal ranks[1]."),
    ("See the policy【2†L3-L5】.", "See the policy[2]."),
    ("Both sources agree【1, 3】.", "Both sources agree[1][3]."),
    ("Already plain [1] and [2].", "Already plain [1] and [2]."),
    ("A 【heading】 in brackets is left alone.", "A 【heading】 in brackets is left alone."),
])
def test_normalize_citations(raw, expected):
    assert normalize_citations(raw) == expected


def _stream(tokens):
    normalizer = CitationStreamNormalizer()
    return "".join(normalizer.feed(t) for t in tokens) + normalizer.flush()


def test_stream_normalizer_handles_markers_split_across_tokens():
    tokens = ["Scores are summed", "【", "1†L", "2-L4", "】", " and re-ranked【2】."]
    assert _stream(tokens) == "Scores are summed[1] and re-ranked[2]."


def test_stream_normalizer_never_holds_back_ordinary_text():
    normalizer = CitationStreamNormalizer()
    assert normalizer.feed("Plain text ") == "Plain text "
    assert normalizer.feed("before a marker【") == "before a marker"
    assert normalizer.feed("1】 after.") == "[1] after."


def test_stream_normalizer_releases_an_unclosed_bracket():
    long_tail = "x" * 60
    assert _stream(["Odd 【", long_tail]) == "Odd 【" + long_tail
    assert _stream(["Ends with 【3"]) == "Ends with 【3"


def test_system_prompt_asks_for_markdown_the_ui_can_render():
    from app.services.generation import SYSTEM_PROMPT

    assert "[1]" in SYSTEM_PROMPT  # the citation form the UI links
    assert "Do not use LaTeX" in SYSTEM_PROMPT  # the UI renders Markdown without a maths plugin


# ─── Rate limits and prompt size ──────────────────────────────────────────────

def _rate_limit_error():
    import httpx
    from openai import RateLimitError

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return RateLimitError("Rate limit reached for model on tokens per minute (TPM)", response=response, body=None)


def _failing_client():
    class FailingCompletions:
        async def create(self, **kwargs):
            raise _rate_limit_error()

    return SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))


_CHUNKS = [
    {"text": "Reciprocal Rank Fusion sums 1/(k + rank) across rankings.", "metadata": {"document_name": "retrieval.md", "page_number": 2}},
    {"text": "The cross-encoder logit is passed through a sigmoid.", "metadata": {"document_name": "retrieval.md", "page_number": 3}},
]


def _use_groq(monkeypatch, client):
    provider = _ProviderInfo("groq", GROQ_URL, "key", "openai/gpt-oss-120b", True)
    monkeypatch.setattr(generation, "_select_provider", lambda model=None: provider)
    monkeypatch.setattr(generation, "_build_client", lambda p: client)


def test_rate_limited_stream_shows_a_notice_and_cited_passages(monkeypatch):
    _use_groq(monkeypatch, _failing_client())

    async def collect():
        return "".join([t async for t in generation.stream_completion("How does RRF work?", _CHUNKS)])

    text = asyncio.run(collect())
    assert "usage limit is reached" in text
    assert "Error code" not in text and "429" not in text  # no raw provider error
    assert "[1]" in text and "[2]" in text and "retrieval.md" in text


def test_rate_limited_completion_returns_the_fallback_instead_of_failing(monkeypatch):
    _use_groq(monkeypatch, _failing_client())

    text, citations, meta = asyncio.run(generation.generate_completion("How does RRF work?", _CHUNKS))
    assert "usage limit is reached" in text
    assert len(citations) == 2
    assert meta["model"] == "groq:rate_limited"


def test_history_is_trimmed_to_recent_turns_and_short_answers():
    long_answer = "A detailed answer. " * 200
    history = []
    for i in range(5):
        history += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": long_answer}]

    messages = generation.build_messages("follow-up?", "[1] context", history)

    past = messages[1:-1]
    assert len(past) == generation.HISTORY_MESSAGES
    assert all(len(m["content"]) <= generation.HISTORY_ANSWER_CHARS + 2 for m in past if m["role"] == "assistant")
    assert messages[-1] == {"role": "user", "content": "follow-up?"}

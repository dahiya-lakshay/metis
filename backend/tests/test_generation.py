"""Provider request options, checked against a fake OpenAI-compatible client
(the suite never calls a hosted model)."""
import asyncio
from types import SimpleNamespace

from app.core.config import settings
from app.services import generation
from app.services.generation import _ProviderInfo, _request_options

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
            self._chunks = iter([delta(reasoning="thinking..."), delta(content="Grounded "), delta(content="answer [1].")])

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

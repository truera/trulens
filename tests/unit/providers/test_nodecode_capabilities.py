# pyright: reportMissingImports=false, reportMissingModuleSource=false
import types

import pytest


@pytest.fixture(autouse=True)
def _reset_model_capabilities_cache():
    # Ensure each test starts with a clean capability cache
    from trulens.providers.openai import (
        OpenAI,  # type: ignore[import-not-found]
    )

    OpenAI.clear_model_capabilities_cache()
    yield
    # And leave no residue for other modules
    OpenAI.clear_model_capabilities_cache()


@pytest.mark.optional
def test_defaults_to_nodecode_endpoint(monkeypatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test")
    monkeypatch.delenv("NODECODE_BASE_URL", raising=False)

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )

    provider = Nodecode()

    assert provider.model_engine == "nodecode-cyber-v1"
    assert str(provider.endpoint.client.client.base_url) == (
        "https://api.nodecode.ai/v1/"
    )
    assert provider.endpoint.client.client.api_key == "sk-nc-test"


@pytest.mark.optional
def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("NODECODE_API_KEY", raising=False)

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )

    with pytest.raises(ValueError, match="NODECODE_API_KEY"):
        Nodecode()

    with pytest.raises(ValueError, match="NODECODE_API_KEY"):
        Nodecode(api_key="")


@pytest.mark.optional
def test_respects_env_var_base_url(monkeypatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test")
    monkeypatch.setenv("NODECODE_BASE_URL", "https://my-nodecode.example/v1")

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )

    provider = Nodecode(model_engine="nodecode-cyber-v1")

    assert provider.model_engine == "nodecode-cyber-v1"
    assert str(provider.endpoint.client.client.base_url) == (
        "https://my-nodecode.example/v1/"
    )


@pytest.mark.optional
def test_explicit_base_url_and_api_key_override_env(monkeypatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-env")
    monkeypatch.setenv("NODECODE_BASE_URL", "https://env-nodecode.example/v1")

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )

    provider = Nodecode(
        base_url="https://explicit-nodecode.example/v1",
        api_key="sk-nc-explicit",
    )

    assert str(provider.endpoint.client.client.base_url) == (
        "https://explicit-nodecode.example/v1/"
    )
    assert provider.endpoint.client.client.api_key == "sk-nc-explicit"


@pytest.mark.optional
def test_reuses_openai_capability_logic(monkeypatch):
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test")

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )
    from trulens.providers.openai import (
        OpenAI,  # type: ignore[import-not-found]
    )

    provider = Nodecode(model_engine="nodecode-cyber-v1")

    # Nodecode is API-compatible with OpenAI, so capability probing is
    # inherited unchanged. Structured output support is probed at runtime and
    # cached per model id (see `_call_with_capability_fallbacks`).
    assert isinstance(provider, OpenAI)


class _DummyChatCompletions:
    def __init__(self):
        self.create_calls: list[dict] = []

    class _Choices:
        def __init__(self, content: str):
            self.message = types.SimpleNamespace(content=content)

    class _Completion:
        def __init__(self, content: str):
            self.choices = [_DummyChatCompletions._Choices(content=content)]

    def create(self, *, messages, **kwargs):  # noqa: ANN001
        self.create_calls.append(dict(kwargs))
        # Return a 3/3 rating so `relevance` normalizes to 1.0.
        return _DummyChatCompletions._Completion(
            content='{"score": 3, "reason": "matches"}'
        )


class _DummyResponsesFail:
    def parse(self, *, input, text_format, **kwargs):  # noqa: ANN001
        raise Exception("structured outputs unsupported")


class _DummyResponsesSuccess:
    def __init__(self):
        self.parse_calls: list[dict] = []

    def parse(self, *, input, text_format, **kwargs):  # noqa: ANN001
        self.parse_calls.append(dict(kwargs))
        parsed = text_format(score=3)
        return types.SimpleNamespace(output_parsed=parsed)


class _DummyChat:
    def __init__(self, completions: _DummyChatCompletions):
        self.completions = completions


class _DummyClient:
    def __init__(self, responses, completions: _DummyChatCompletions):
        self.responses = responses
        self.chat = _DummyChat(completions)


@pytest.mark.optional
def test_relevance_responses_api_smoke_test(monkeypatch):
    """End-to-end feedback evaluation through mocked Responses API."""
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test")

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )

    provider = Nodecode()
    responses = _DummyResponsesSuccess()
    completions = _DummyChatCompletions()
    provider.endpoint.client = _DummyClient(responses, completions)

    score = provider.relevance("what is a cow?", "A cow is an animal.")

    assert score == pytest.approx(1.0)
    assert responses.parse_calls
    assert responses.parse_calls[0]["model"] == "nodecode-cyber-v1"
    assert not completions.create_calls


@pytest.mark.optional
def test_relevance_chat_fallback_smoke_test(monkeypatch):
    """End-to-end feedback evaluation falling back to Chat Completions.

    Exercises `relevance` -> `generate_score` -> `_create_chat_completion`,
    confirming the default model id is sent and the score is parsed and
    normalized when Responses structured outputs are unavailable.
    """
    monkeypatch.setenv("NODECODE_API_KEY", "sk-nc-test")

    from trulens.providers.nodecode import (
        Nodecode,  # type: ignore[import-not-found]
    )

    provider = Nodecode()

    completions = _DummyChatCompletions()
    provider.endpoint.client = _DummyClient(_DummyResponsesFail(), completions)

    score = provider.relevance("what is a cow?", "A cow is an animal.")

    assert score == pytest.approx(1.0)
    # The default model id must be forwarded to the endpoint.
    assert completions.create_calls
    assert completions.create_calls[0]["model"] == "nodecode-cyber-v1"

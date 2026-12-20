# pyright: reportMissingImports=false, reportMissingModuleSource=false
from typing import Any, Callable, Dict, Optional

import pytest


@pytest.fixture(autouse=True)
def _reset_model_capabilities_cache():
    # Ensure each test starts with a clean capability cache
    try:
        from trulens.providers.langchain import (
            Langchain,  # type: ignore[import-not-found]
        )
    except Exception:
        # If langchain provider isn't available, skip the reset
        yield
        return

    Langchain.clear_model_capabilities_cache()
    yield
    # And leave no residue for other modules
    Langchain.clear_model_capabilities_cache()


def _has_langchain_core() -> bool:
    try:
        import langchain_core  # noqa: F401

        return True
    except Exception:
        return False


class _DummyChatModel:
    """A minimal BaseChatModel stub recording kwargs in _generate and
    simulating unsupported params via TypeError.
    """

    def __init__(
        self,
        *,
        fail_on_params: Optional[Dict[str, bool]] = None,
        make_error: Optional[Callable[[str], Exception]] = None,
        content: Any = "ok",
    ):
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration
        from langchain_core.outputs import ChatResult
        from pydantic import PrivateAttr

        class _Impl(BaseChatModel):  # type: ignore[misc]
            _fail_on_params: Dict[str, bool] = PrivateAttr(default_factory=dict)
            _calls: list[Dict[str, Any]] = PrivateAttr(default_factory=list)
            _make_error: Any = PrivateAttr(default=None)
            _content: Any = PrivateAttr(default="ok")

            def __init__(
                self, fail_on_params: Optional[Dict[str, bool]] = None
            ):
                super().__init__()
                self._fail_on_params = fail_on_params or {}
                self._calls = []

            @property
            def _llm_type(self) -> str:  # noqa: D401
                return "dummy"

            def _generate(
                self, messages, stop=None, run_manager=None, **kwargs
            ):  # noqa: ANN001
                # Record seen kwargs for assertions
                self._calls.append(dict(kwargs))
                for param, should_fail in self._fail_on_params.items():
                    if should_fail and param in kwargs:
                        if self._make_error is not None:
                            raise self._make_error(param)
                        raise TypeError(f"{param} is not allowed")

                gen = ChatGeneration(message=AIMessage(content=self._content))
                return ChatResult(generations=[gen])

        self.impl = _Impl(fail_on_params=fail_on_params)
        self.impl._make_error = make_error
        self.impl._content = content

    @property
    def instance(self):
        return self.impl

    @property
    def calls(self):
        return self.impl._calls


def _make_provider(
    monkeypatch,
    *,
    model_engine: str = "",
    fail_on: Optional[Dict[str, bool]] = None,
    **dummy_kwargs: Any,
):
    if not _has_langchain_core():
        pytest.skip(
            "langchain_core not installed; skipping optional LangChain provider tests."
        )

    from trulens.providers.langchain import (
        Langchain,  # type: ignore[import-not-found]
    )

    dummy_chat = _DummyChatModel(fail_on_params=fail_on or {}, **dummy_kwargs)
    provider = Langchain(chain=dummy_chat.instance, model_engine=model_engine)
    return provider, dummy_chat


@pytest.mark.optional
def test_temperature_fallback_and_cached(monkeypatch):
    provider, dummy_chat = _make_provider(
        monkeypatch, fail_on={"temperature": True}
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], temperature=0.7
    )
    # Should succeed after retry without temperature
    assert out == "ok"
    calls = dummy_chat.calls
    # Two attempts: first with temperature, second without
    assert len(calls) == 2
    assert "temperature" in calls[0]
    assert "temperature" not in calls[1]

    # Reset call log
    dummy_chat.calls.clear()

    # Call again with temperature; cache should strip it before calling
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi again"}], temperature=0.9
    )
    assert out2 == "ok"
    calls2 = dummy_chat.calls
    assert len(calls2) == 1
    assert "temperature" not in calls2[0]


class _ValidationException(Exception):
    """Stands in for botocore's ClientError, which is not a TypeError."""


@pytest.mark.optional
def test_temperature_fallback_on_bedrock_validation_error(monkeypatch):
    """ChatBedrockConverse raises a ClientError, not a TypeError, and Bedrock
    words it "doesn't support" (seen with OpenAI GPT-6 models)."""
    provider, dummy_chat = _make_provider(
        monkeypatch,
        fail_on={"temperature": True},
        make_error=lambda p: _ValidationException(
            f"This model doesn't support the {p} field. Remove {p} and try again."
        ),
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert out == "ok"
    assert "temperature" in dummy_chat.calls[0]
    assert "temperature" not in dummy_chat.calls[1]
    assert provider._get_capabilities() == {"temperature": False}


@pytest.mark.optional
def test_reasoning_block_before_text(monkeypatch):
    """Reasoning chat models can return a reasoning block before the text
    block, so `content` is a list; only the text is returned."""
    provider, _ = _make_provider(
        monkeypatch,
        content=[
            {
                "type": "reasoning_content",
                "reasoning_content": {"redacted_content": b"rsn_"},
            },
            {"type": "text", "text": "2"},
        ],
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert out == "2"


@pytest.mark.optional
def test_temperature_success_and_cached(monkeypatch):
    provider, dummy_chat = _make_provider(monkeypatch)

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], temperature=0.7
    )
    assert out == "ok"
    calls = dummy_chat.calls
    assert len(calls) == 1
    assert calls[0].get("temperature") == 0.7

    # Second call should also include temperature, using cached allows=True
    dummy_chat.calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi again"}], temperature=0.9
    )
    assert out2 == "ok"
    calls2 = dummy_chat.calls
    assert len(calls2) == 1
    assert calls2[0].get("temperature") == 0.9


@pytest.mark.optional
def test_reasoning_effort_fallback_and_cached(monkeypatch):
    # Use a reasoning model id so upstream logic keeps reasoning_effort
    provider, dummy_chat = _make_provider(
        monkeypatch, model_engine="o1-mini", fail_on={"reasoning_effort": True}
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], reasoning_effort="medium"
    )
    assert out == "ok"

    # Next call should not include reasoning_effort anymore
    dummy_chat.calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}], reasoning_effort="high"
    )
    assert out2 == "ok"
    calls = dummy_chat.calls
    assert len(calls) == 1
    assert "reasoning_effort" not in calls[0]


@pytest.mark.optional
def test_reasoning_effort_success_and_cached(monkeypatch):
    # Use a reasoning model so provider sets/keeps reasoning_effort
    provider, dummy_chat = _make_provider(monkeypatch, model_engine="o1-mini")

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], reasoning_effort="high"
    )
    assert out == "ok"
    calls = dummy_chat.calls
    assert len(calls) == 1
    assert calls[0].get("reasoning_effort") == "high"

    # Next call should also include reasoning_effort using cached supports=True
    dummy_chat.calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}], reasoning_effort="low"
    )
    assert out2 == "ok"
    calls2 = dummy_chat.calls
    assert len(calls2) == 1
    assert calls2[0].get("reasoning_effort") == "low"


@pytest.mark.optional
def test_is_reasoning_model_detection():
    if not _has_langchain_core():
        pytest.skip(
            "langchain_core not installed; skipping optional LangChain provider tests."
        )

    from trulens.providers.langchain import (
        Langchain,  # type: ignore[import-not-found]
    )

    dummy_chat = _DummyChatModel()

    # Model names indicating reasoning
    assert (
        Langchain(
            chain=dummy_chat.instance, model_engine="gpt-5-mini"
        )._is_reasoning_model()
        is True
    )
    assert (
        Langchain(
            chain=dummy_chat.instance, model_engine="o1-mini"
        )._is_reasoning_model()
        is True
    )
    assert (
        Langchain(
            chain=dummy_chat.instance, model_engine="deepseek-r1"
        )._is_reasoning_model()
        is True
    )
    assert (
        Langchain(
            chain=dummy_chat.instance, model_engine="my-reasoning-model"
        )._is_reasoning_model()
        is True
    )
    assert (
        Langchain(
            chain=dummy_chat.instance, model_engine="my-thinking-model"
        )._is_reasoning_model()
        is True
    )
    # Non-reasoning
    assert (
        Langchain(
            chain=dummy_chat.instance, model_engine="gpt-4o-mini"
        )._is_reasoning_model()
        is False
    )


@pytest.mark.optional
def test_convert_message_maps_system_role_to_system_message():
    if not _has_langchain_core():
        pytest.skip(
            "langchain_core not installed; skipping optional LangChain provider tests."
        )

    from langchain_core.messages import AIMessage
    from langchain_core.messages import HumanMessage
    from langchain_core.messages import SystemMessage
    from trulens.providers.langchain.provider import (
        _convert_message,  # type: ignore[import-not-found]
    )

    # Every feedback call is built as [{"role": "system", ...}, {"role":
    # "user", ...}] (see LLMProvider.generate_score); the judge's rubric must
    # survive as a system instruction, not be relabeled as a prior AI turn.
    system_result = _convert_message({
        "role": "system",
        "content": "You are a strict judge.",
    })
    assert isinstance(system_result, SystemMessage)
    assert system_result.content == "You are a strict judge."

    user_result = _convert_message({
        "role": "user",
        "content": "Score this.",
    })
    assert isinstance(user_result, HumanMessage)

    no_role_result = _convert_message({"content": "Score this."})
    assert isinstance(no_role_result, HumanMessage)

    assistant_result = _convert_message({
        "role": "assistant",
        "content": "8/10",
    })
    assert isinstance(assistant_result, AIMessage)


@pytest.mark.optional
def test_prompt_path_returns_text_for_chat_model(monkeypatch):
    provider, _ = _make_provider(monkeypatch)

    out = provider._create_chat_completion(prompt="hi")

    assert isinstance(out, str)
    assert out == "ok"


@pytest.mark.optional
def test_answer_agreement_is_parseable_for_chat_model(monkeypatch):
    from trulens.feedback import generated as feedback_generated

    provider, _ = _make_provider(monkeypatch, content="8")

    agreement = provider._get_answer_agreement("q", "a", "b")

    assert feedback_generated.re_0_10_rating(agreement) == 8

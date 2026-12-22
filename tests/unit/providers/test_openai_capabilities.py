# pyright: reportMissingImports=false, reportMissingModuleSource=false
import types
from typing import Any, Dict, Optional

import pydantic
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


class _ParsedModel(pydantic.BaseModel):
    value: str


class _DummyResponses:
    def __init__(self, *, should_support: bool):
        self.should_support = should_support
        self.parse_calls = 0

    def parse(self, *, input, text_format, **kwargs):  # noqa: ANN001
        self.parse_calls += 1
        if self.should_support:
            # Return object that has `output_parsed` as the pydantic model instance
            class _R:
                def __init__(self, parsed):
                    self.output_parsed = parsed

            return _R(text_format(value="ok"))
        raise Exception("response_format unsupported")


class _DummyChatCompletions:
    def __init__(self, *, fail_on_params: Optional[Dict[str, bool]] = None):
        # e.g., {"temperature": True, "reasoning_effort": True}
        self.fail_on_params = fail_on_params or {}
        self.create_calls: list[Dict[str, Any]] = []  # list of kwargs seen

    class _Choices:
        def __init__(self, content: str):
            self.message = types.SimpleNamespace(content=content)

    class _Completion:
        def __init__(self, content: str):
            self.choices = [_DummyChatCompletions._Choices(content=content)]

    def create(self, *, messages, **kwargs):  # noqa: ANN001
        # record seen kwargs for assertions
        self.create_calls.append(dict(kwargs))

        for param, should_fail in self.fail_on_params.items():
            if should_fail and param in kwargs:
                raise Exception(f"{param} is not allowed")

        return _DummyChatCompletions._Completion(content="ok")


class _DummyChat:
    def __init__(self, completions: _DummyChatCompletions):
        self.completions = completions


class _DummyClient:
    def __init__(
        self, responses: _DummyResponses, completions: _DummyChatCompletions
    ):
        self.responses = responses
        self.chat = _DummyChat(completions)


def _make_provider(monkeypatch, model_engine: str = "gpt-4o-mini"):
    # Import here to avoid heavy imports at module import time
    from trulens.providers.openai import (
        OpenAI,  # type: ignore[import-not-found]
    )

    provider = OpenAI(model_engine=model_engine)

    # Replace endpoint.client with our dummy client
    dummy_responses = _DummyResponses(should_support=True)
    dummy_completions = _DummyChatCompletions()
    provider.endpoint.client = _DummyClient(dummy_responses, dummy_completions)
    return provider


@pytest.mark.optional
def test_structured_outputs_success_then_cached(monkeypatch):
    provider = _make_provider(monkeypatch)

    # Ensure responses.parse succeeds
    provider.endpoint.client.responses.should_support = True

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        response_format=_ParsedModel,
    )
    assert isinstance(out, _ParsedModel)
    assert out.value == "ok"
    # parse called once
    assert provider.endpoint.client.responses.parse_calls == 1

    # Call again; should short-circuit to responses path again
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi again"}],
        response_format=_ParsedModel,
    )
    assert isinstance(out2, _ParsedModel)
    assert provider.endpoint.client.responses.parse_calls == 2


class _RefusingResponses:
    """`responses.parse` result for a structured-output refusal: a message
    whose content is a `refusal` part, so `output_parsed` is None."""

    def parse(self, *, input, text_format, **kwargs):  # noqa: ANN001
        refusal = types.SimpleNamespace(
            type="refusal", refusal="I can't help with that."
        )
        message = types.SimpleNamespace(type="message", content=[refusal])
        return types.SimpleNamespace(output=[message], output_parsed=None)


@pytest.mark.optional
def test_structured_outputs_refusal_is_logged(monkeypatch, caplog):
    provider = _make_provider(monkeypatch)
    provider.endpoint.client.responses = _RefusingResponses()

    with caplog.at_level("WARNING"):
        out = provider._create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            response_format=_ParsedModel,
        )

    assert out is None
    assert "I can't help with that." in caplog.text


@pytest.mark.optional
def test_structured_outputs_fallback_and_cached(monkeypatch):
    provider = _make_provider(monkeypatch)

    # First, make structured outputs unsupported
    provider.endpoint.client.responses.should_support = False

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        response_format=_ParsedModel,
    )
    assert out == "ok"  # fell back to chat.completions
    # parse called once, then fallback used chat.create
    assert provider.endpoint.client.responses.parse_calls == 1
    assert len(provider.endpoint.client.chat.completions.create_calls) == 1

    # Reset counters, call again; cache should skip responses.parse
    provider.endpoint.client.responses.parse_calls = 0
    provider.endpoint.client.chat.completions.create_calls.clear()

    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}],
        response_format=_ParsedModel,
    )
    assert out2 == "ok"
    assert provider.endpoint.client.responses.parse_calls == 0  # cached skip
    assert len(provider.endpoint.client.chat.completions.create_calls) == 1


@pytest.mark.optional
def test_temperature_fallback_and_cached(monkeypatch):
    provider = _make_provider(monkeypatch)

    # Configure chat.create to fail when temperature is present
    provider.endpoint.client.chat.completions.fail_on_params = {
        "temperature": True
    }

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.7,
    )
    # Should succeed after retry without temperature
    assert out == "ok"
    calls = provider.endpoint.client.chat.completions.create_calls
    assert len(calls) >= 1
    # First attempt had temperature
    assert any("temperature" in call for call in calls)

    # Reset call log
    provider.endpoint.client.chat.completions.create_calls.clear()

    # Call again with temperature; cache should strip it before calling
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi again"}],
        temperature=0.9,
    )
    assert out2 == "ok"
    calls2 = provider.endpoint.client.chat.completions.create_calls
    assert len(calls2) == 1
    assert "temperature" not in calls2[0]


@pytest.mark.optional
def test_temperature_success_and_cached(monkeypatch):
    provider = _make_provider(monkeypatch)

    # Ensure temperature is allowed (default)
    provider.endpoint.client.chat.completions.fail_on_params = {}

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.7,
    )
    assert out == "ok"
    calls = provider.endpoint.client.chat.completions.create_calls
    assert len(calls) == 1
    assert "temperature" in calls[0]
    assert calls[0]["temperature"] == 0.7

    # Second call should also include temperature, using cached allows=True
    provider.endpoint.client.chat.completions.create_calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi again"}],
        temperature=0.9,
    )
    assert out2 == "ok"
    calls2 = provider.endpoint.client.chat.completions.create_calls
    assert len(calls2) == 1
    assert calls2[0]["temperature"] == 0.9


@pytest.mark.optional
def test_reasoning_effort_fallback_and_cached(monkeypatch):
    # Use a reasoning model id so upstream logic keeps reasoning_effort
    provider = _make_provider(monkeypatch, model_engine="o1-mini")

    provider.endpoint.client.chat.completions.fail_on_params = {
        "reasoning_effort": True
    }

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="medium",
    )
    assert out == "ok"

    # Next call should not include reasoning_effort anymore
    provider.endpoint.client.chat.completions.create_calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}],
        reasoning_effort="high",
    )
    assert out2 == "ok"
    calls = provider.endpoint.client.chat.completions.create_calls
    assert len(calls) == 1
    assert "reasoning_effort" not in calls[0]


@pytest.mark.optional
def test_reasoning_effort_success_and_cached(monkeypatch):
    # Use a reasoning model so provider sets/keeps reasoning_effort
    provider = _make_provider(monkeypatch, model_engine="o1-mini")

    # Ensure reasoning_effort is allowed
    provider.endpoint.client.chat.completions.fail_on_params = {}

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="high",
    )
    assert out == "ok"
    calls = provider.endpoint.client.chat.completions.create_calls
    assert len(calls) == 1
    assert calls[0].get("reasoning_effort") == "high"

    # Next call should also include reasoning_effort using cached supports=True
    provider.endpoint.client.chat.completions.create_calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}],
        reasoning_effort="low",
    )
    assert out2 == "ok"
    calls2 = provider.endpoint.client.chat.completions.create_calls
    assert len(calls2) == 1
    assert calls2[0].get("reasoning_effort") == "low"


@pytest.mark.optional
def test_is_reasoning_model_gpt5():
    from trulens.providers.openai import OpenAI

    assert OpenAI(model_engine="gpt-5-mini")._is_reasoning_model() is True
    assert OpenAI(model_engine="gpt-5")._is_reasoning_model() is True
    assert OpenAI(model_engine="gpt-4o-mini")._is_reasoning_model() is False


@pytest.mark.optional
def test_is_reasoning_model_bedrock_openai_ids():
    """Bedrock's OpenAI-compatible endpoints take namespaced ids: bare on
    bedrock-mantle, profile ids on bedrock-runtime."""
    from trulens.providers.openai import OpenAI

    assert OpenAI(model_engine="openai.gpt-6-sol")._is_reasoning_model()
    assert OpenAI(model_engine="us.openai.gpt-6-luna")._is_reasoning_model()
    assert OpenAI(model_engine="openai.gpt-5.6-sol")._is_reasoning_model()
    assert not OpenAI(model_engine="openai.gpt-oss-120b")._is_reasoning_model()


@pytest.mark.optional
def test_response_api_backward_compatibility():
    from trulens.providers.openai.endpoint import OpenAIEndpoint

    endpoint = OpenAIEndpoint()
    assert endpoint is not None


@pytest.mark.optional
def test_response_api_usage_field_mapping():
    from trulens.providers.openai.endpoint import OpenAICallback
    from trulens.providers.openai.endpoint import OpenAIEndpoint

    class MockResponseAPIResponse:
        def __init__(self):
            self.model = "gpt-5-mini"
            self.usage = MockUsage()

        def __getitem__(self, key):
            if key == "results":
                raise KeyError("results")
            return getattr(self, key, {})

        def __contains__(self, key):
            return hasattr(self, key)

    class MockUsage:
        def __init__(self):
            self.input_tokens = 15
            self.output_tokens = 25
            self.total_tokens = 40
            self.output_tokens_details = {"reasoning_tokens": 8}

        def model_dump(self):
            return {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "output_tokens_details": self.output_tokens_details,
            }

    endpoint = OpenAIEndpoint()
    callback = OpenAICallback(endpoint=endpoint)
    response = MockResponseAPIResponse()

    result = OpenAIEndpoint._handle_response(
        model_name="gpt-5-mini", response=response, callbacks=[callback]
    )

    assert result == response


class _DummyResponsesWithCreate:
    def __init__(
        self,
        *,
        should_succeed: bool,
        tool_input: str = "ok_cfg",
        item_type: str = "custom_tool_call",
    ):
        self.should_succeed = should_succeed
        self.tool_input = tool_input
        # The real Responses API emits custom tool calls with type
        # "custom_tool_call" (openai.types.responses.ResponseCustomToolCall).
        self.item_type = item_type
        self.create_calls = 0
        self.parse_calls = 0

    # Structured outputs path should be bypassed or set unsupported
    def parse(self, *args, **kwargs):  # noqa: ANN001
        self.parse_calls += 1
        raise Exception("structured outputs unsupported")

    def create(self, *args, **kwargs):  # noqa: ANN001
        self.create_calls += 1
        if not self.should_succeed:
            raise Exception("cfg unsupported")

        class _ReasoningItem:
            # Real gpt-5 responses put a reasoning item (no `input`/text
            # content) before the tool call item.
            def __init__(self):
                self.type = "reasoning"
                self.content = []

        class _DecoyItem:
            # A non-tool item that happens to have an `input` attribute;
            # extraction must select items by type, not by attribute.
            def __init__(self):
                self.type = "message"
                self.input = "DECOY-MUST-NOT-BE-RETURNED"
                self.content = []

        class _Item:
            def __init__(self, text: str, item_type: str):
                self.type = item_type
                self.input = text

        class _Response:
            def __init__(self, items):
                self.output = items

        return _Response([
            _ReasoningItem(),
            _DecoyItem(),
            _Item(self.tool_input, self.item_type),
        ])


@pytest.mark.optional
def test_cfg_success_then_cached(monkeypatch):
    # Use a gpt-5 model so CFG auto-enable is considered
    provider = _make_provider(monkeypatch, model_engine="gpt-5-mini")

    # Swap in a responses client that supports create() with grammar tool
    provider.endpoint.client.responses = _DummyResponsesWithCreate(
        should_succeed=True, tool_input="ok_cfg"
    )

    from trulens.feedback import (
        output_schemas as feedback_output_schemas,  # type: ignore[import-not-found]
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        response_format=feedback_output_schemas.BaseFeedbackResponse,
    )
    assert out == "ok_cfg"
    assert provider.endpoint.client.responses.create_calls == 1

    # Second call should use cached cfg=True and attempt create again
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}],
        response_format=feedback_output_schemas.BaseFeedbackResponse,
    )
    assert out2 == "ok_cfg"
    assert provider.endpoint.client.responses.create_calls == 2


@pytest.mark.optional
def test_cfg_failure_then_cached_skip(monkeypatch):
    # Use a gpt-5 model so CFG auto-enable is considered
    provider = _make_provider(monkeypatch, model_engine="gpt-5-mini")

    # responses.create will fail; responses.parse also fails -> fallback to chat.completions
    provider.endpoint.client.responses = _DummyResponsesWithCreate(
        should_succeed=False
    )

    from trulens.feedback import (
        output_schemas as feedback_output_schemas,  # type: ignore[import-not-found]
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        response_format=feedback_output_schemas.BaseFeedbackResponse,
    )
    # Should have fallen back to chat completions' "ok"
    assert out == "ok"
    assert provider.endpoint.client.responses.create_calls == 1
    # Structured outputs was attempted and failed once, then chat was used
    assert len(provider.endpoint.client.chat.completions.create_calls) >= 1

    # Clear chat call log and call again; cfg should be cached False and skip create
    provider.endpoint.client.chat.completions.create_calls.clear()
    out2 = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi2"}],
        response_format=feedback_output_schemas.BaseFeedbackResponse,
    )
    assert out2 == "ok"
    # Still only 1 attempt to create (from first call)
    assert provider.endpoint.client.responses.create_calls == 1
    # And chat.completions used again
    assert len(provider.endpoint.client.chat.completions.create_calls) == 1


@pytest.mark.optional
@pytest.mark.parametrize("item_type", ["custom_tool_call", "tool"])
def test_cfg_extracts_tool_call_item_types(monkeypatch, item_type):
    """Regression test for https://github.com/truera/trulens/issues/2631.

    The Responses API emits custom tool calls with type "custom_tool_call";
    previously only "tool" was matched, so the score fell through to a dump
    of the entire response object and was regex-parsed from raw JSON.
    """
    provider = _make_provider(monkeypatch, model_engine="gpt-5-mini")

    provider.endpoint.client.responses = _DummyResponsesWithCreate(
        should_succeed=True, tool_input='{"score": 3}', item_type=item_type
    )

    from trulens.feedback import (
        output_schemas as feedback_output_schemas,  # type: ignore[import-not-found]
    )

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        response_format=feedback_output_schemas.BaseFeedbackResponse,
    )
    # The tool call payload must be returned verbatim, not a dump of the
    # whole response object.
    assert out == '{"score": 3}'
    # Pin the route: the CFG create path produced the value, not a fallback.
    assert provider.endpoint.client.responses.create_calls == 1
    assert provider.endpoint.client.responses.parse_calls == 0


@pytest.mark.optional
def test_generate_score_end_to_end_via_cfg_tool_call(monkeypatch):
    """End-to-end regression for https://github.com/truera/trulens/issues/2631.

    The observable symptom was a wrong feedback score: the model answered
    {"score": 3} but the score was regex-parsed out of the raw response
    JSON. Assert generate_score returns the correctly normalized value.
    """
    provider = _make_provider(monkeypatch, model_engine="gpt-5-mini")

    provider.endpoint.client.responses = _DummyResponsesWithCreate(
        should_succeed=True, tool_input='{"score": 2}'
    )

    result = provider.generate_score(
        system_prompt="Rate relevance 0-3.",
        user_prompt="q/ctx",
        min_score_val=0,
        max_score_val=3,
    )
    # generate_score returns a bare float; the payload {"score": 2} on a
    # 0-3 scale normalizes to 2/3. A mid-scale value is used so the
    # assertion cannot pass by coinciding with a scale endpoint.
    assert result == pytest.approx(2 / 3)
    # Pin the route: the CFG create path produced the value.
    assert provider.endpoint.client.responses.create_calls == 1

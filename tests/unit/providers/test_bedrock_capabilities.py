# pyright: reportMissingImports=false, reportMissingModuleSource=false
import json
from typing import Any, Dict, List

import pydantic
import pytest


class _DummyBody:
    """Mimics botocore's StreamingBody: a single ``.read()`` of JSON bytes."""

    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class _DummyBedrockClient:
    """Stands in for the boto3 ``bedrock-runtime`` client.

    Records each ``invoke_model`` call and returns a canned, model-family-shaped
    response body, so no AWS call or credentials are needed.
    """

    def __init__(self, response_payload: Dict[str, Any]):
        self._payload = json.dumps(response_payload).encode()
        self.calls: List[Dict[str, Any]] = []

    def invoke_model(self, *, body, modelId, accept, contentType):  # noqa: N803
        self.calls.append({
            "body": body,
            "modelId": modelId,
            "accept": accept,
            "contentType": contentType,
        })
        return {"body": _DummyBody(self._payload)}


def _make_provider(model_id: str, response_payload: Dict[str, Any]):
    # Import here to avoid a heavy import at collection time.
    from trulens.providers.bedrock import (
        Bedrock,  # type: ignore[import-not-found]
    )

    provider = Bedrock(model_id=model_id)
    # Replace the boto3-backed client with our dummy (no AWS, no credentials).
    provider.endpoint.client = _DummyBedrockClient(response_payload)
    return provider


# (model_id, response_payload, expected_text, request_body_key)
_FAMILY_CASES = [
    (
        "amazon.nova-lite-v1:0",
        {"output": {"message": {"content": [{"text": "nova-ok"}]}}},
        "nova-ok",
        "messages",
    ),
    (
        "amazon.titan-text-express-v1",
        {"results": [{"outputText": "amazon-ok"}]},
        "amazon-ok",
        "inputText",
    ),
    (
        "cohere.command-text-v14",
        {"generations": [{"text": "cohere-ok"}]},
        "cohere-ok",
        "prompt",
    ),
    (
        "ai21.j2-ultra-v1",
        {"completions": [{"data": {"text": "ai21-ok"}}]},
        "ai21-ok",
        "prompt",
    ),
    (
        # Bedrock Mistral returns the plural "outputs" key, matching the AWS
        # invoke_model schema (and how litellm and langchain parse it).
        "mistral.mistral-7b-instruct-v0:2",
        {"outputs": [{"text": "mistral-ok", "stop_reason": "stop"}]},
        "mistral-ok",
        "prompt",
    ),
    (
        "meta.llama3-8b-instruct-v1:0",
        {"generation": "meta-ok"},
        "meta-ok",
        "prompt",
    ),
    (
        "us.openai.gpt-6-sol",
        {"choices": [{"message": {"content": "openai-ok"}}]},
        "openai-ok",
        "messages",
    ),
]


@pytest.mark.optional
@pytest.mark.parametrize("model_id,payload,expected,body_key", _FAMILY_CASES)
def test_model_family_request_and_response(
    model_id, payload, expected, body_key
):
    """Each model family routes to a family-specific request body and parses
    its own response shape back to the generated text."""
    provider = _make_provider(model_id, payload)

    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}]
    )

    assert out == expected

    calls = provider.endpoint.client.calls
    assert len(calls) == 1
    assert calls[0]["modelId"] == model_id
    assert calls[0]["accept"] == "application/json"
    assert calls[0]["contentType"] == "application/json"
    body = json.loads(calls[0]["body"])
    assert body_key in body


@pytest.mark.optional
def test_response_format_is_disclosed_not_silently_dropped(caplog):
    """response_format can't be honored by the hand-rolled per-family
    InvokeModel bodies here (no JSON-schema mechanism wired up for any of
    them), so it must be disclosed the same way the LangChain provider
    discloses the same "unsupported" situation, not silently ignored."""
    import logging

    class _Schema(pydantic.BaseModel):
        score: float

    provider = _make_provider(
        "amazon.nova-lite-v1:0",
        {"output": {"message": {"content": [{"text": "nova-ok"}]}}},
    )

    with caplog.at_level(logging.DEBUG):
        out = provider._create_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
            response_format=_Schema,
        )

    assert out == "nova-ok"
    assert any(
        "response_format" in record.getMessage() for record in caplog.records
    )


@pytest.mark.optional
@pytest.mark.parametrize(
    "model_id",
    [
        "us.meta.llama4-maverick-17b-instruct-v1:0",
        "meta.llama4-scout-17b-instruct-v1:0",
        "meta.llama3-8b-instruct-v1:0",
        "us.meta.llama3-2-3b-instruct-v1:0",
    ],
)
def test_llama_instruct_chat_prompt(model_id):
    """Keep each chat turn and open the assistant turn for generation."""
    provider = _make_provider(model_id, {"generation": "1"})
    provider._create_chat_completion(
        messages=[
            {"role": "system", "content": "Give a score."},
            {"role": "user", "content": "Paris?"},
            {"role": "assistant", "content": "1"},
            {"role": "user", "content": "London?"},
        ]
    )
    call = provider.endpoint.client.calls[0]
    assert call["modelId"] == model_id
    assert json.loads(call["body"])["prompt"] == (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Give a score.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "Paris?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        "1<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "London?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


@pytest.mark.optional
@pytest.mark.parametrize(
    "prompt,expected",
    [
        (
            "Score this.",
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            "Score this.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        ),
        (
            "<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>\n\n",
            "<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>\n\n",
        ),
        (
            "\n<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nHi\n",
            "\n<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nHi\n",
        ),
    ],
)
def test_llama_instruct_string_prompt(prompt, expected):
    """Wrap a plain prompt once and preserve an already formatted prompt."""
    provider = _make_provider(
        "us.meta.llama4-maverick-17b-instruct-v1:0", {"generation": "1"}
    )
    provider._create_chat_completion(prompt=prompt)
    assert (
        json.loads(provider.endpoint.client.calls[0]["body"])["prompt"]
        == expected
    )


@pytest.mark.optional
def test_llama2_keeps_legacy_chat_prompt():
    """Llama 2 does not use the Llama 3 header template."""
    provider = _make_provider("meta.llama2-13b-chat-v1", {"generation": "1"})
    provider._create_chat_completion(
        messages=[{"role": "user", "content": "Hi"}]
    )
    assert json.loads(provider.endpoint.client.calls[0]["body"])["prompt"] == (
        "user: Hi"
    )


@pytest.mark.optional
def test_amazon_text_generation_config():
    """The amazon family nests generation params under textGenerationConfig."""
    provider = _make_provider(
        "amazon.titan-text-express-v1", {"results": [{"outputText": "ok"}]}
    )
    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert out == "ok"
    body = json.loads(provider.endpoint.client.calls[0]["body"])
    assert "textGenerationConfig" in body
    assert body["textGenerationConfig"]["maxTokenCount"] == 4095


@pytest.mark.optional
def test_anthropic_request_shape():
    """Anthropic-on-Bedrock stamps the bedrock anthropic_version and splits the
    system message from the remaining messages."""
    provider = _make_provider(
        "anthropic.claude-3-sonnet-20240229-v1:0",
        {"content": [{"text": "claude-ok"}]},
    )
    out = provider._create_chat_completion(
        messages=[
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert out == "claude-ok"
    body = json.loads(provider.endpoint.client.calls[0]["body"])
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert body["system"] == "be terse"
    assert body["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.optional
def test_anthropic_request_without_system_message():
    """Without a leading system message there is no `system` field, and the
    first message is kept."""
    provider = _make_provider(
        "anthropic.claude-3-sonnet-20240229-v1:0",
        {"content": [{"text": "claude-ok"}]},
    )
    out = provider._create_chat_completion(
        messages=[{"role": "user", "content": "hi"}]
    )
    assert out == "claude-ok"
    body = json.loads(provider.endpoint.client.calls[0]["body"])
    assert "system" not in body
    assert body["messages"] == [{"role": "user", "content": "hi"}]


_CLAUDE_MESSAGES = [
    {"role": "system", "content": "be terse"},
    {"role": "user", "content": "hi"},
]


@pytest.mark.optional
@pytest.mark.parametrize(
    "model_id,sends_temperature",
    [
        ("anthropic.claude-3-haiku-20240307-v1:0", True),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", True),
        ("us.anthropic.claude-sonnet-5", False),
        ("us.anthropic.claude-haiku-5-5", False),
        ("global.anthropic.claude-haiku-5-5", False),
        ("anthropic.claude-haiku-5-5", False),
        ("us.anthropic.claude-opus-4-8", False),
        ("us.anthropic.claude-opus-5", False),
        ("us.anthropic.claude-opus-5-5", False),
        ("global.anthropic.claude-opus-5-5", False),
        ("jp.anthropic.claude-opus-5-5", False),
        ("au.anthropic.claude-opus-5-5", False),
    ],
)
def test_anthropic_sampling_params(model_id, sends_temperature):
    """Claude 4.5+ rejects `temperature` together with `top_p`, and Opus 4.7+,
    Sonnet 5 and Haiku 5.5 reject `temperature` on its own, so `top_p` is never
    sent and `temperature` only to the models that accept it."""
    provider = _make_provider(
        model_id, {"content": [{"type": "text", "text": "claude-ok"}]}
    )
    out = provider._create_chat_completion(messages=_CLAUDE_MESSAGES)
    assert out == "claude-ok"
    body = json.loads(provider.endpoint.client.calls[0]["body"])
    assert "top_p" not in body
    assert ("temperature" in body) is sends_temperature
    if sends_temperature:
        assert body["temperature"] == 0


@pytest.mark.optional
def test_anthropic_skips_thinking_block():
    """Opus 5 and 5.5 can return a `thinking` block before the `text` block."""
    provider = _make_provider(
        "us.anthropic.claude-opus-5-5",
        {
            "content": [
                {"type": "thinking", "thinking": "...", "signature": "sig"},
                {"type": "text", "text": "claude-ok"},
            ]
        },
    )
    out = provider._create_chat_completion(messages=_CLAUDE_MESSAGES)
    assert out == "claude-ok"


@pytest.mark.optional
def test_anthropic_requires_messages():
    """The anthropic path is messages-only; a bare prompt is rejected."""
    provider = _make_provider(
        "anthropic.claude-3-haiku-20240307-v1:0", {"content": [{"text": "ok"}]}
    )
    with pytest.raises(ValueError):
        provider._create_chat_completion(prompt="hi")


@pytest.mark.optional
def test_unsupported_model_family_raises():
    """An unrecognized model family is an explicit NotImplementedError."""
    provider = _make_provider(
        "unknown.model-v1", {"results": [{"outputText": "ok"}]}
    )
    with pytest.raises(NotImplementedError):
        provider._create_chat_completion(
            messages=[{"role": "user", "content": "hi"}]
        )


@pytest.mark.optional
def test_requires_messages_or_prompt():
    """Neither messages nor prompt supplied is a ValueError."""
    provider = _make_provider(
        "amazon.nova-lite-v1:0", {"results": [{"outputText": "ok"}]}
    )
    with pytest.raises(ValueError):
        provider._create_chat_completion()


@pytest.mark.optional
def test_messages_are_concatenated_into_input_text():
    """Multiple messages are flattened to a single 'role: content' string."""
    provider = _make_provider(
        "amazon.titan-text-express-v1", {"results": [{"outputText": "ok"}]}
    )
    provider._create_chat_completion(
        messages=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
        ]
    )
    body = json.loads(provider.endpoint.client.calls[0]["body"])
    assert body["inputText"] == "user: first assistant: second"


@pytest.mark.optional
def test_default_model_id_is_amazon_nova():
    """Constructed with no model_id, the provider defaults to amazon nova."""
    from trulens.providers.bedrock import (
        Bedrock,  # type: ignore[import-not-found]
    )

    provider = Bedrock()
    assert (
        provider.model_id == Bedrock.DEFAULT_MODEL_ID == "amazon.nova-lite-v1:0"
    )


@pytest.mark.optional
@pytest.mark.parametrize(
    "model_id",
    [
        "us.openai.gpt-6-sol",
        "us.openai.gpt-6-luna",
        "us.openai.gpt-6-astra",
        "global.openai.gpt-6-astra",
        "us.openai.gpt-5.6-sol",
        "openai.gpt-oss-120b-1:0",
        "deepseek.v3.2",
        "deepseek.v3-v1:0",
        "qwen.qwen3-coder-next",
    ],
)
def test_openai_request_shape(model_id):
    """OpenAI, DeepSeek V3 and Qwen models get a Chat Completions body with
    `max_completion_tokens` and no sampling params: GPT-5.6 and GPT-6 reject
    `max_tokens` and any `temperature` other than the default."""
    messages = [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
    ]
    provider = _make_provider(
        model_id, {"choices": [{"message": {"content": "openai-ok"}}]}
    )
    assert provider._create_chat_completion(messages=messages) == "openai-ok"
    body = json.loads(provider.endpoint.client.calls[0]["body"])
    assert body == {"messages": messages, "max_completion_tokens": 4095}

    provider._create_chat_completion(prompt="hi")
    body = json.loads(provider.endpoint.client.calls[1]["body"])
    assert body["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.optional
def test_openai_drops_inline_reasoning():
    """gpt-oss returns its reasoning inline before the answer; numbers in it
    must not reach the score parser."""
    provider = _make_provider(
        "openai.gpt-oss-120b-1:0",
        {
            "choices": [
                {"message": {"content": "<reasoning>0 or 3? 3.</reasoning>2"}}
            ]
        },
    )
    assert provider._create_chat_completion(prompt="hi") == "2"

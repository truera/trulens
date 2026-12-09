# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""Unit tests for Bedrock streaming cost tracking and Nova token usage."""

import json
from typing import Any, Dict, Iterator, List, Optional

import pytest
from trulens.core.feedback.endpoint import Endpoint


class _DummyEventStream:
    """Single-use iterable mimicking botocore.eventstream.EventStream."""

    def __init__(self, events: List[Dict[str, Any]]) -> None:
        self._iter: Iterator[Dict[str, Any]] = iter(events)
        self.closed = False

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self._iter

    def close(self) -> None:
        self.closed = True


class _DummyStreamingBedrockClient:
    """Offline stand-in for boto3 bedrock-runtime streaming client."""

    def __init__(self, events: List[Dict[str, Any]]) -> None:
        self._events = events
        self.last_stream: Optional[_DummyEventStream] = None

    def invoke_model(self, **kwargs: Any) -> Dict[str, Any]:
        return {"ResponseMetadata": {"HTTPStatusCode": 200, "HTTPHeaders": {}}}

    def invoke_model_with_response_stream(
        self, **kwargs: Any
    ) -> Dict[str, Any]:
        self.last_stream = _DummyEventStream(self._events)
        return {
            "ResponseMetadata": {"HTTPStatusCode": 200, "HTTPHeaders": {}},
            "body": self.last_stream,
            "contentType": "application/vnd.amazon.eventstream",
        }


def _chunk(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"chunk": {"bytes": json.dumps(payload).encode("utf-8")}}


def _others_off() -> Dict[str, bool]:
    return {
        f"with_{name}": False
        for name in (
            "openai",
            "hugs",
            "litellm",
            "cortex",
            "anthropic",
            "google",
            "dummy",
        )
    }


@pytest.mark.optional
def test_claude_stream_yields_all_chunks_and_tracks_tokens() -> None:
    from trulens.providers.bedrock.endpoint import BedrockEndpoint

    events = [
        _chunk({"type": "content_block_delta", "delta": {"text": "O"}}),
        _chunk({"type": "content_block_delta", "delta": {"text": "K."}}),
        _chunk({
            "type": "message_stop",
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 11,
                "outputTokenCount": 5,
                "invocationLatency": 564,
                "firstByteLatency": 562,
            },
        }),
    ]
    client = _DummyStreamingBedrockClient(events)
    BedrockEndpoint(region_name="us-east-1", client=client)

    def _run() -> List[Dict[str, Any]]:
        resp = client.invoke_model_with_response_stream(
            modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            body="{}",
        )
        received = [json.loads(e["chunk"]["bytes"]) for e in resp["body"]]
        resp["body"].close()
        return received

    received, tally = Endpoint.track_all_costs_tally(_run, **_others_off())
    cost = tally()

    assert len(received) == 3
    assert received[0]["delta"]["text"] == "O"
    assert received[1]["delta"]["text"] == "K."
    assert client.last_stream is not None and client.last_stream.closed
    assert cost.n_prompt_tokens == 11
    assert cost.n_completion_tokens == 5
    assert cost.n_tokens == 16


@pytest.mark.optional
def test_nova_stream_yields_all_chunks_and_tracks_metadata_usage() -> None:
    from trulens.providers.bedrock.endpoint import BedrockEndpoint

    events = [
        _chunk({"contentBlockDelta": {"delta": {"text": "OK"}}}),
        _chunk({
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 0,
                "outputTokenCount": 0,
                "invocationLatency": 693,
                "firstByteLatency": 512,
            },
            "metadata": {
                "usage": {
                    "inputTokens": 4,
                    "outputTokens": 8,
                    "cacheReadInputTokenCount": 0,
                    "cacheWriteInputTokenCount": 0,
                },
                "metrics": {},
                "trace": {},
            },
        }),
    ]
    client = _DummyStreamingBedrockClient(events)
    BedrockEndpoint(region_name="us-east-1", client=client)

    def _run() -> List[Dict[str, Any]]:
        resp = client.invoke_model_with_response_stream(
            modelId="us.amazon.nova-lite-v1:0",
            body="{}",
        )
        return [json.loads(e["chunk"]["bytes"]) for e in resp["body"]]

    received, tally = Endpoint.track_all_costs_tally(_run, **_others_off())
    cost = tally()

    assert len(received) == 2
    assert cost.n_prompt_tokens == 4
    assert cost.n_completion_tokens == 8
    assert cost.n_tokens == 12


@pytest.mark.optional
def test_metadata_usage_only_without_invocation_metrics() -> None:
    from trulens.providers.bedrock.endpoint import BedrockCallback
    from trulens.providers.bedrock.endpoint import BedrockEndpoint

    ep = BedrockEndpoint(
        region_name="us-east-1", client=_DummyStreamingBedrockClient([])
    )
    cb = BedrockCallback(endpoint=ep)
    cb.handle_generation_chunk(
        _chunk({"metadata": {"usage": {"inputTokens": 7, "outputTokens": 13}}})
    )
    assert cb.cost.n_prompt_tokens == 7
    assert cb.cost.n_completion_tokens == 13
    assert cb.cost.n_tokens == 20


@pytest.mark.optional
def test_nested_track_all_costs_tally_does_not_double_count() -> None:
    from trulens.providers.bedrock.endpoint import BedrockEndpoint

    events = [
        _chunk({
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 10,
                "outputTokenCount": 6,
            }
        })
    ]
    client = _DummyStreamingBedrockClient(events)
    BedrockEndpoint(region_name="us-east-1", client=client)

    def _inner() -> List[Dict[str, Any]]:
        resp = client.invoke_model_with_response_stream(
            modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            body="{}",
        )
        return list(resp["body"])

    def _outer():
        return Endpoint.track_all_costs_tally(_inner, **_others_off())

    (received, inner_tally), outer_tally = Endpoint.track_all_costs_tally(
        _outer, **_others_off()
    )
    inner_cost = inner_tally()
    outer_cost = outer_tally()

    assert len(received) == 1
    assert inner_cost.n_prompt_tokens == 10
    assert inner_cost.n_completion_tokens == 6
    assert outer_cost.n_prompt_tokens == 10
    assert outer_cost.n_completion_tokens == 6

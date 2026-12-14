"""Regression test: OpenAICallback must report per-call, not cumulative, cost.

OpenAICallback.handle_generation reads its `langchain_handler`'s counters
after calling `on_llm_end` and adds them wholesale to `self.cost`. That
handler accumulates every field (`total_tokens`, `successful_requests`, …)
over its whole lifetime rather than resetting per call, so call *k* re-adds
the running total instead of that call's own usage: a cost scope that makes
N calls ends up reporting N(N+1)/2 times a single call's tokens/cost instead
of N times. See https://github.com/truera/trulens/issues/2839.
"""

from __future__ import annotations

import json
import unittest

try:
    import httpx
    from langchain_core.outputs import Generation
    from langchain_core.outputs import LLMResult
    import openai
    from trulens.core.feedback import endpoint as core_endpoint
    from trulens.providers.openai import endpoint as openai_endpoint
    from trulens.providers.openai.endpoint import OpenAICallback
except Exception:  # pragma: no cover
    OpenAICallback = None


def _llm_result(
    model: str, prompt_tokens: int, completion_tokens: int
) -> LLMResult:
    return LLMResult(
        generations=[[Generation(text="hi")]],
        llm_output={
            "token_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "model_name": model,
        },
    )


class TestOpenAICallbackCostAccumulation(unittest.TestCase):
    def setUp(self):
        if OpenAICallback is None:
            self.skipTest("trulens-providers-openai not available.")

    def test_handle_generation_adds_per_call_delta_not_running_total(self):
        callback = OpenAICallback(
            endpoint=core_endpoint.Endpoint(name="test-endpoint")
        )

        # Three identical calls, each worth 100 prompt + 20 completion
        # tokens, matching what a single call by itself would report.
        calls = [
            _llm_result("gpt-3.5-turbo", 100, 20),
            _llm_result("gpt-3.5-turbo", 100, 20),
            _llm_result("gpt-3.5-turbo", 100, 20),
        ]

        single_callback = OpenAICallback(
            endpoint=core_endpoint.Endpoint(name="test-endpoint")
        )
        single_callback.handle_generation(_llm_result("gpt-3.5-turbo", 100, 20))
        per_call_tokens = single_callback.cost.n_tokens
        per_call_prompt_tokens = single_callback.cost.n_prompt_tokens
        per_call_completion_tokens = single_callback.cost.n_completion_tokens
        per_call_cost = single_callback.cost.cost

        for llm_result in calls:
            callback.handle_generation(llm_result)

        n = len(calls)
        self.assertEqual(callback.cost.n_tokens, n * per_call_tokens)
        self.assertEqual(
            callback.cost.n_prompt_tokens, n * per_call_prompt_tokens
        )
        self.assertEqual(
            callback.cost.n_completion_tokens,
            n * per_call_completion_tokens,
        )
        self.assertEqual(callback.cost.n_successful_requests, n)
        self.assertAlmostEqual(callback.cost.cost, n * per_call_cost)

    def test_track_cost_accumulates_streamed_usage(self):
        """Stream usage adds to earlier calls in the public cost scope."""
        model = "o3-mini"
        for first_streamed in (True, False):
            with self.subTest(first_streamed=first_streamed):
                usages = iter([(100, 20, 5), (50, 10, 3)])

                def respond(request: httpx.Request) -> httpx.Response:
                    prompt, completion, reasoning = next(usages)
                    usage = {
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "total_tokens": prompt + completion,
                        "completion_tokens_details": {
                            "reasoning_tokens": reasoning
                        },
                    }
                    common = {
                        "id": f"chatcmpl-{prompt}",
                        "created": 0,
                        "model": model,
                    }
                    if not json.loads(request.content).get("stream"):
                        return httpx.Response(
                            200,
                            json={
                                **common,
                                "object": "chat.completion",
                                "choices": [
                                    {
                                        "index": 0,
                                        "finish_reason": "stop",
                                        "message": {
                                            "role": "assistant",
                                            "content": "hi",
                                        },
                                    }
                                ],
                                "usage": usage,
                            },
                        )
                    chunks = [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": "hi"},
                                    "finish_reason": None,
                                }
                            ]
                        },
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                        {"choices": [], "usage": usage},
                    ]
                    data = "".join(
                        "data: "
                        + json.dumps({
                            **common,
                            "object": "chat.completion.chunk",
                            **chunk,
                        })
                        + "\n\n"
                        for chunk in chunks
                    )
                    return httpx.Response(
                        200,
                        content=data + "data: [DONE]\n\n",
                        headers={"Content-Type": "text/event-stream"},
                    )

                with openai.OpenAI(
                    api_key="sk-test",
                    base_url="https://example.invalid/v1",
                    http_client=httpx.Client(
                        transport=httpx.MockTransport(respond)
                    ),
                ) as client:
                    endpoint = openai_endpoint.OpenAIEndpoint(client=client)

                    def generate(streamed):
                        kwargs = (
                            {"stream_options": {"include_usage": True}}
                            if streamed
                            else {}
                        )
                        response = client.chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": "hi"}],
                            stream=streamed,
                            **kwargs,
                        )
                        if streamed:
                            return "".join(
                                chunk.choices[0].delta.content or ""
                                for chunk in response
                                if chunk.choices
                            )
                        return response.choices[0].message.content

                    outputs, callback = endpoint.track_cost(
                        lambda: [generate(first_streamed), generate(True)]
                    )

                self.assertEqual(outputs, ["hi", "hi"])
                self.assertEqual(callback.cost.n_tokens, 180)
                self.assertEqual(callback.cost.n_prompt_tokens, 150)
                self.assertEqual(callback.cost.n_completion_tokens, 30)
                self.assertEqual(callback.cost.n_reasoning_tokens, 8)
                self.assertAlmostEqual(
                    callback.cost.cost,
                    openai_endpoint.token_cost_for_model(model, 150, 30),
                )

    def test_stream_closes_generation_on_any_finish_reason(self):
        """A stream that stops for a reason other than "stop" still counts.

        Non-stop finish reasons (length, tool_calls, content_filter) previously
        left the generation open, leaking chunks into the next generation and
        undercounting requests.
        """
        from openai.types.chat import ChatCompletionChunk

        for finish_reason in ("stop", "length", "tool_calls", "content_filter"):
            with self.subTest(finish_reason=finish_reason):
                callback = OpenAICallback(
                    endpoint=core_endpoint.Endpoint(name="test-endpoint")
                )
                for delta, reason in (
                    ({"content": "hi"}, None),
                    ({}, finish_reason),
                ):
                    callback.handle_generation_chunk(
                        ChatCompletionChunk.model_validate({
                            "id": "chatcmpl-1",
                            "created": 0,
                            "model": "gpt-4o-mini",
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": reason,
                                }
                            ],
                        })
                    )

                self.assertEqual(callback.cost.n_successful_requests, 1)
                self.assertEqual(callback.chunks, [])


class TestOpenAICacheReadTokens(unittest.TestCase):
    def setUp(self):
        if OpenAICallback is None:
            self.skipTest("trulens-providers-openai not available.")

    def test_cached_tokens_helper(self):
        from trulens.providers.openai.endpoint import _cached_tokens

        usage = {"prompt_tokens_details": {"cached_tokens": 128}}
        self.assertEqual(_cached_tokens(usage, "prompt_tokens_details"), 128)
        self.assertEqual(_cached_tokens(usage, "input_tokens_details"), 0)
        self.assertEqual(_cached_tokens({}, "prompt_tokens_details"), 0)
        self.assertEqual(_cached_tokens(None, "prompt_tokens_details"), 0)
        self.assertEqual(
            _cached_tokens(
                {"prompt_tokens_details": {"cached_tokens": None}},
                "prompt_tokens_details",
            ),
            0,
        )

    def test_streamed_usage_records_cached_tokens(self):
        from trulens.otel.semconv.trace import SpanAttributes
        from trulens.providers.openai.endpoint import cost_attributes

        callback = OpenAICallback(
            endpoint=core_endpoint.Endpoint(name="test-endpoint")
        )
        callback.handle_generation_usage(
            "gpt-4o",
            {
                "prompt_tokens": 200,
                "completion_tokens": 10,
                "total_tokens": 210,
                "prompt_tokens_details": {"cached_tokens": 150},
            },
        )

        self.assertEqual(callback.cost.n_cache_read_tokens, 150)
        attrs = cost_attributes(callback, "gpt-4o")
        self.assertEqual(attrs[SpanAttributes.COST.NUM_CACHE_READ_TOKENS], 150)

    def test_cost_attributes_omit_cache_read_when_zero(self):
        from trulens.otel.semconv.trace import SpanAttributes
        from trulens.providers.openai.endpoint import cost_attributes

        callback = OpenAICallback(
            endpoint=core_endpoint.Endpoint(name="test-endpoint")
        )
        callback.handle_generation_usage(
            "gpt-4o",
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

        attrs = cost_attributes(callback, "gpt-4o")
        self.assertNotIn(SpanAttributes.COST.NUM_CACHE_READ_TOKENS, attrs)

    def _handle(self, response, model):
        from trulens.providers.openai.endpoint import OpenAIEndpoint

        callback = OpenAICallback(
            endpoint=core_endpoint.Endpoint(name="test-endpoint")
        )
        OpenAIEndpoint._handle_response(model, response, [callback])
        return callback

    def test_chat_completion_non_streaming_records_cache_read(self):
        from openai.types.chat import ChatCompletion

        response = ChatCompletion.model_validate({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 10,
                "total_tokens": 210,
                "prompt_tokens_details": {"cached_tokens": 150},
            },
        })

        callback = self._handle(response, "gpt-4o")

        self.assertEqual(callback.cost.n_cache_read_tokens, 150)
        self.assertEqual(callback.cost.n_prompt_tokens, 200)

    def test_responses_api_non_streaming_records_cache_read(self):
        from openai.types.responses.response import Response

        response = Response.model_validate({
            "id": "resp-1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-5",
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 200,
                "output_tokens": 10,
                "total_tokens": 210,
                "input_tokens_details": {
                    "cached_tokens": 150,
                    "cache_write_tokens": 0,
                },
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        })

        callback = self._handle(response, "gpt-5")

        self.assertEqual(callback.cost.n_cache_read_tokens, 150)
        self.assertEqual(callback.cost.n_prompt_tokens, 200)

    def test_repeated_non_streaming_calls_accumulate_cache_read(self):
        from openai.types.chat import ChatCompletion
        from trulens.providers.openai.endpoint import OpenAIEndpoint

        def completion(cached):
            return ChatCompletion.model_validate({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "hi"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            })

        callback = OpenAICallback(
            endpoint=core_endpoint.Endpoint(name="test-endpoint")
        )
        for cached in (40, 60):
            OpenAIEndpoint._handle_response(
                "gpt-4o", completion(cached), [callback]
            )

        self.assertEqual(callback.cost.n_cache_read_tokens, 100)


if __name__ == "__main__":
    unittest.main()

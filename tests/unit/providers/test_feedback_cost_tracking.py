"""Regression tests: feedback calls on Anthropic, Google and LangChain record
their cost.

Feedback evaluation tallies cost with `Endpoint.track_all_costs_tally`. That
only creates callbacks for the endpoints listed in `Endpoint.ENDPOINT_SETUPS`,
and a provider's `handle_wrapped_call` is only reached through the wrapper its
endpoint installs on the SDK method. `AnthropicEndpoint` and `GoogleEndpoint`
had neither, so an evaluation backed by either reported zero tokens and zero
cost (#2870). `LangchainEndpoint` had neither as well, and its
`handle_wrapped_call` was a stub (#2945).

Each test builds the real endpoint around a real SDK client and runs the SDK
method the provider calls; only the outgoing request is replaced.
"""

from __future__ import annotations

import inspect
import os
import unittest
from unittest import mock

from trulens.core.feedback import endpoint as core_endpoint

try:
    import anthropic
    from trulens.providers.anthropic import endpoint as anthropic_endpoint
except Exception:  # pragma: no cover
    anthropic_endpoint = None

try:
    from google import genai
    from google.genai import types as genai_types
    from trulens.providers.google import endpoint as google_endpoint
except Exception:  # pragma: no cover
    google_endpoint = None

try:
    from langchain_core import messages as lc_messages
    from langchain_core.language_models import chat_models
    from langchain_core.language_models import fake_chat_models
    import litellm
    from trulens.providers.langchain import provider as langchain_provider
except Exception:  # pragma: no cover
    langchain_provider = None

try:
    import httpx
    import langchain_openai
    from trulens.providers.openai import endpoint as openai_endpoint
except Exception:  # pragma: no cover
    langchain_openai = None


def _expected_cost(price: dict, prompt: int, completion: int) -> float:
    return (
        prompt * price["input_cost_per_token"]
        + completion * price["output_cost_per_token"]
    )


class TestAnthropicFeedbackCost(unittest.TestCase):
    _MODEL = "claude-sonnet-4-5"

    def setUp(self):
        if anthropic_endpoint is None:
            self.skipTest("trulens-providers-anthropic not available.")

    def test_feedback_call_records_tokens_and_cost(self):
        client = anthropic.Anthropic(api_key="test-key")
        endpoint = anthropic_endpoint.AnthropicEndpoint(client=client)
        message = anthropic.types.Message.model_construct(
            id="msg_1",
            type="message",
            role="assistant",
            model=self._MODEL,
            content=[],
            stop_reason="end_turn",
            usage=anthropic.types.Usage.model_construct(
                input_tokens=1200, output_tokens=300
            ),
        )

        # The same call `Anthropic._create_chat_completion` makes.
        with mock.patch.object(client.messages, "_post", return_value=message):
            _, tally = core_endpoint.Endpoint.track_all_costs_tally(
                endpoint.run_in_pace,
                func=endpoint.client.client.messages.create,
                model=self._MODEL,
                max_tokens=16,
                messages=[{"role": "user", "content": "hi"}],
            )

        cost = tally()
        self.assertEqual(cost.n_tokens, 1500)
        self.assertEqual(cost.n_prompt_tokens, 1200)
        self.assertEqual(cost.n_completion_tokens, 300)
        self.assertAlmostEqual(
            cost.cost,
            _expected_cost(
                anthropic_endpoint.LITELLM_MODEL_COSTS_TABLE[self._MODEL],
                prompt=1200,
                completion=300,
            ),
        )


class TestGoogleFeedbackCost(unittest.TestCase):
    _MODEL = "gemini-2.5-flash"

    def setUp(self):
        if google_endpoint is None:
            self.skipTest("trulens-providers-google not available.")

    def test_feedback_call_records_tokens_and_cost(self):
        endpoint = google_endpoint.GoogleEndpoint(
            client=genai.Client(api_key="test-key")
        )
        response = genai_types.GenerateContentResponse(
            candidates=[
                genai_types.Candidate(
                    content=genai_types.Content(
                        role="model", parts=[genai_types.Part(text="3")]
                    ),
                    finish_reason=genai_types.FinishReason.STOP,
                )
            ],
            usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1200,
                candidates_token_count=300,
                total_token_count=1500,
            ),
            model_version=self._MODEL,
        )

        # The same call `Google._create_chat_completion` makes.
        with mock.patch.object(
            genai.models.Models, "_generate_content", return_value=response
        ):
            _, tally = core_endpoint.Endpoint.track_all_costs_tally(
                endpoint.client.models.generate_content,
                model=self._MODEL,
                contents="hi",
            )

        cost = tally()
        self.assertEqual(cost.n_tokens, 1500)
        self.assertEqual(cost.n_prompt_tokens, 1200)
        self.assertEqual(cost.n_completion_tokens, 300)
        self.assertAlmostEqual(
            cost.cost,
            _expected_cost(
                google_endpoint.LITELLM_MODEL_COSTS_TABLE[self._MODEL],
                prompt=1200,
                completion=300,
            ),
        )


class TestLangchainFeedbackCost(unittest.TestCase):
    _MODEL = "gpt-4o-mini"
    _USAGE = {"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500}

    def setUp(self):
        if langchain_provider is None:
            self.skipTest("trulens-providers-langchain not available.")

    def _relevance_cost(self, chain):
        """Tally of one feedback call, as the evaluation tallies it."""

        provider = langchain_provider.Langchain(chain=chain)
        _, tally = core_endpoint.Endpoint.track_all_costs_tally(
            provider.relevance, prompt="What is 2+2?", response="4"
        )
        return tally()

    def _reply_with_usage(self):
        return lc_messages.AIMessage(
            content="3",
            usage_metadata=self._USAGE,
            response_metadata={"model_name": self._MODEL},
        )

    def test_feedback_call_records_tokens_and_cost(self):
        chain = fake_chat_models.GenericFakeChatModel(
            messages=iter([self._reply_with_usage()])
        )

        cost = self._relevance_cost(chain)

        self.assertEqual(cost.n_requests, 1)
        self.assertEqual(cost.n_tokens, 1500)
        self.assertEqual(cost.n_prompt_tokens, 1200)
        self.assertEqual(cost.n_completion_tokens, 300)
        self.assertAlmostEqual(
            cost.cost,
            _expected_cost(
                litellm.model_cost[self._MODEL], prompt=1200, completion=300
            ),
        )

    def test_usage_in_response_metadata_is_recorded(self):
        # Older integrations report OpenAI-style counts in `response_metadata`.
        reply = lc_messages.AIMessage(
            content="3",
            response_metadata={
                "model_name": self._MODEL,
                "token_usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 300,
                    "total_tokens": 1500,
                },
            },
        )

        cost = self._relevance_cost(
            fake_chat_models.GenericFakeChatModel(messages=iter([reply]))
        )

        self.assertEqual(cost.n_tokens, 1500)
        self.assertEqual(cost.n_prompt_tokens, 1200)
        self.assertEqual(cost.n_completion_tokens, 300)

    def test_invoke_defined_on_model_class_is_tracked(self):
        # TruChain sets its own `invoke`, wrapping the original method, on the
        # classes of an app's models. A model of such a class never reaches
        # `BaseChatModel.invoke`.
        class _Model(fake_chat_models.GenericFakeChatModel):
            invoke = inspect.unwrap(chat_models.BaseChatModel.invoke)

        cost = self._relevance_cost(
            _Model(messages=iter([self._reply_with_usage()]))
        )

        self.assertEqual(cost.n_requests, 1)
        self.assertEqual(cost.n_tokens, 1500)

    def test_call_without_usage_is_not_recorded(self):
        # Recording a request with zero tokens would make it look free.
        chain = fake_chat_models.GenericFakeChatModel(
            messages=iter([lc_messages.AIMessage(content="3")])
        )

        cost = self._relevance_cost(chain)

        self.assertEqual(cost.n_requests, 0)
        self.assertEqual(cost.cost, 0.0)

    def test_call_recorded_by_openai_endpoint_is_not_counted_again(self):
        if langchain_openai is None:
            self.skipTest("langchain-openai not available.")

        completion = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": self._MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "3"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 300,
                "total_tokens": 1500,
            },
        }
        chain = langchain_openai.ChatOpenAI(
            model=self._MODEL,
            api_key="test-key",
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=completion)
                )
            ),
        )
        provider = langchain_provider.Langchain(chain=chain)

        # `track_all_costs` creates its OpenAI endpoint from the environment
        # key, and that endpoint records the SDK request `ChatOpenAI` makes.
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            _, callbacks = core_endpoint.Endpoint.track_all_costs(
                provider.relevance, prompt="What is 2+2?", response="4"
            )

        recorded = {
            type(callback): callback.cost.n_tokens
            for callback in callbacks
            if callback.cost.n_tokens
        }
        self.assertEqual(recorded, {openai_endpoint.OpenAICallback: 1500})


if __name__ == "__main__":
    unittest.main()

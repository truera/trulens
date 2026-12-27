"""
Tests for OTEL instrument decorator.
"""

import os
from unittest import TestCase
from unittest.mock import Mock
from unittest.mock import patch

from trulens.core.otel.instrument import _resolve_attributes
from trulens.experimental.otel_tracing.core.span import (
    _convert_to_valid_span_attribute_type,
)
from trulens.experimental.otel_tracing.core.span import (
    set_genai_generation_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_genai_retrieval_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_genai_tool_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_user_defined_attributes,
)
from trulens.experimental.otel_tracing.core.span import validate_attributes
from trulens.otel.semconv.trace import GenAIAttributes
from trulens.otel.semconv.trace import SpanAttributes


class TestOtelSpan(TestCase):
    def test__resolve_attributes(self) -> None:
        with self.subTest("None attributes"):
            self.assertEqual(
                {},
                _resolve_attributes(
                    None,
                    ret=None,
                    exception=None,
                    args=(),
                    all_kwargs={},
                ),
            )
        with self.subTest("Callable attributes"):
            attributes_callable = Mock(return_value={"key1": "value1"})
            self.assertEqual(
                {"key1": "value1"},
                _resolve_attributes(
                    attributes_callable,
                    ret=None,
                    exception=None,
                    args=(),
                    all_kwargs={},
                ),
            )
        with self.subTest("Dictionary attributes"):
            attributes_dict = {"key2": "value2", "key3": "return"}
            self.assertEqual(
                {"key2": "Kojikun", "key3": "Nolan"},
                _resolve_attributes(
                    attributes_dict,
                    ret="Nolan",
                    exception=None,
                    args=(),
                    all_kwargs={"value2": "Kojikun"},
                ),
            )

    def test_validate_attributes(self) -> None:
        with self.subTest("Empty attributes"):
            self.assertEqual(
                validate_attributes({}),
                {},
            )

        with self.subTest("Valid attributes"):
            self.assertEqual(
                validate_attributes({
                    "key1": "value1",
                    "key2": 123,
                    "key3": True,
                }),
                {
                    "key1": "value1",
                    "key2": 123,
                    "key3": True,
                },
            )

        with self.subTest("Invalid key type"):
            self.assertRaises(
                ValueError,
                validate_attributes,
                {
                    123: "value",
                },
            )

        with self.subTest("Span type should not be set in attributes"):
            self.assertRaises(
                ValueError,
                validate_attributes,
                {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.UNKNOWN,
                },
            )

    def test_set_user_defined_attributes(self) -> None:
        span = Mock()
        with self.subTest("Dictionary attributes"):
            attributes_dict = {"key2": "value2"}
            set_user_defined_attributes(
                span,
                attributes=attributes_dict,
            )
        with self.subTest("Invalid attributes"):
            attributes_invalid = {123: "value"}
            with self.assertRaises(ValueError):
                set_user_defined_attributes(
                    span,
                    attributes=attributes_invalid,  # type: ignore
                )

    def test_set_user_defined_cost_attributes(self) -> None:
        class RecordingSpan:
            def __init__(self, attributes=None):
                self.attributes = dict(attributes or {})

            def set_attribute(self, key, value):
                self.attributes[key] = value

        cost = SpanAttributes.COST

        with self.subTest("Cost is written to a span with no attributes"):
            span = RecordingSpan()
            set_user_defined_attributes(
                span,
                attributes={
                    cost.COST: 1.5,
                    cost.NUM_TOKENS: 10,
                    cost.CURRENCY: "USD",
                    cost.MODEL: "model-a",
                },
            )
            self.assertEqual(span.attributes[cost.COST], 1.5)
            self.assertEqual(span.attributes[cost.NUM_TOKENS], 10)
            self.assertEqual(span.attributes[cost.CURRENCY], "USD")
            self.assertEqual(span.attributes[cost.MODEL], "model-a")
            # Fields nobody reported are not invented as zero.
            self.assertNotIn(cost.NUM_PROMPT_TOKENS, span.attributes)
            self.assertNotIn(cost.NUM_COMPLETION_TOKENS, span.attributes)

        with self.subTest("Repeated calls add up, reasoning tokens too"):
            span = RecordingSpan({SpanAttributes.SPAN_TYPE: "generation"})
            for cost_value, reasoning_tokens in [(1.0, 5), (2.0, 7)]:
                set_user_defined_attributes(
                    span,
                    attributes={
                        cost.COST: cost_value,
                        cost.NUM_TOKENS: 10,
                        cost.NUM_REASONING_TOKENS: reasoning_tokens,
                        cost.CURRENCY: "USD",
                        cost.MODEL: "model-a",
                    },
                )
            self.assertEqual(span.attributes[cost.COST], 3.0)
            self.assertEqual(span.attributes[cost.NUM_TOKENS], 20)
            self.assertEqual(span.attributes[cost.NUM_REASONING_TOKENS], 12)

            with self.subTest("Omitting currency and model keeps them"):
                set_user_defined_attributes(span, attributes={cost.COST: 0.5})
                self.assertEqual(span.attributes[cost.COST], 3.5)
                self.assertEqual(span.attributes[cost.CURRENCY], "USD")
                self.assertEqual(span.attributes[cost.MODEL], "model-a")

            with self.subTest("A different currency and model is mixed"):
                set_user_defined_attributes(
                    span,
                    attributes={
                        cost.CURRENCY: "EUR",
                        cost.MODEL: "model-b",
                    },
                )
                self.assertEqual(span.attributes[cost.CURRENCY], "mixed")
                self.assertEqual(span.attributes[cost.MODEL], "mixed")

        with self.subTest("Model alone does not invent a zero cost"):
            span = RecordingSpan({SpanAttributes.SPAN_TYPE: "generation"})
            set_user_defined_attributes(
                span, attributes={cost.MODEL: "model-a"}
            )
            self.assertEqual(span.attributes[cost.MODEL], "model-a")
            self.assertNotIn(cost.COST, span.attributes)
            self.assertNotIn(cost.NUM_TOKENS, span.attributes)

        with self.subTest("None values neither raise nor overwrite"):
            span = RecordingSpan({
                SpanAttributes.SPAN_TYPE: "generation",
                cost.COST: 1.5,
                cost.MODEL: "model-a",
            })
            set_user_defined_attributes(
                span,
                attributes={cost.COST: None, cost.MODEL: None},
            )
            self.assertEqual(span.attributes[cost.COST], 1.5)
            self.assertEqual(span.attributes[cost.MODEL], "model-a")

    def test__convert_to_valid_span_attribute_type(self) -> None:
        class NonJsonifiable:
            def __str__(self):
                return "non-jsonifiable"

        with self.subTest("Boolean input returns original"):
            self.assertEqual(_convert_to_valid_span_attribute_type(True), True)
        with self.subTest("List of floats returns original"):
            float_list = [1.0, 2.0, 3.0]
            self.assertEqual(
                _convert_to_valid_span_attribute_type(float_list), float_list
            )
        with self.subTest("List of dicts returns jsonified version"):
            dict_list = [{"a": 1}, {"b": 2}]
            expected = '[{"a": 1}, {"b": 2}]'
            self.assertEqual(
                _convert_to_valid_span_attribute_type(dict_list), expected
            )
        with self.subTest(
            "List with non-jsonifiable object returns stringified list"
        ):
            obj = NonJsonifiable()
            self.assertEqual(
                _convert_to_valid_span_attribute_type([obj]),
                ["non-jsonifiable"],
            )
        with self.subTest("Non-jsonifiable object returns stringified object"):
            obj = NonJsonifiable()
            self.assertEqual(
                _convert_to_valid_span_attribute_type(obj), "non-jsonifiable"
            )


class TestGenAIHelpers(TestCase):
    """Unit tests for GenAI semantic convention dual-emit helpers."""

    def setUp(self) -> None:
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )

        set_content_capture(None)

    def tearDown(self) -> None:
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )

        set_content_capture(None)

    def _make_span(self) -> Mock:
        span = Mock()
        span.set_attribute = Mock()
        return span

    # ------------------------------------------------------------------ #
    # set_genai_generation_attributes                                      #
    # ------------------------------------------------------------------ #

    def test_set_genai_generation_attributes_sets_expected_attributes(
        self,
    ) -> None:
        span = self._make_span()
        set_genai_generation_attributes(
            span,
            model="gpt-4o",
            input_tokens=10,
            output_tokens=20,
            temperature=0.7,
            provider_name="openai",
            operation_name="chat",
        )
        set_attribute_calls = {
            c.args[0]: c.args[1] for c in span.set_attribute.call_args_list
        }
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.REQUEST.MODEL], "gpt-4o"
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.USAGE.INPUT_TOKENS], 10
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.USAGE.OUTPUT_TOKENS], 20
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.REQUEST.TEMPERATURE], 0.7
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.SYSTEM.NAME], "openai"
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.OPERATION.NAME], "chat"
        )

    def test_set_genai_generation_attributes_skips_none_values(self) -> None:
        span = self._make_span()
        set_genai_generation_attributes(span)
        # Nothing should be set when all params are None.
        span.set_attribute.assert_not_called()

    def test_set_genai_generation_attributes_operation_name_none_not_emitted(
        self,
    ) -> None:
        span = self._make_span()
        set_genai_generation_attributes(
            span, model="claude-3", operation_name=None
        )
        set_attribute_calls = {
            c.args[0] for c in span.set_attribute.call_args_list
        }
        self.assertNotIn(GenAIAttributes.OPERATION.NAME, set_attribute_calls)
        self.assertIn(GenAIAttributes.REQUEST.MODEL, set_attribute_calls)

    # ------------------------------------------------------------------ #
    # set_genai_retrieval_attributes                                       #
    # ------------------------------------------------------------------ #

    def test_set_genai_retrieval_attributes_sets_expected_attributes(
        self,
    ) -> None:
        span = self._make_span()
        set_genai_retrieval_attributes(
            span,
            query_text="what is RAG?",
            documents=["doc1", "doc2"],
        )
        set_attribute_calls = {
            c.args[0]: c.args[1] for c in span.set_attribute.call_args_list
        }
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.RETRIEVAL.QUERY_TEXT],
            "what is RAG?",
        )
        self.assertIn(GenAIAttributes.RETRIEVAL.DOCUMENTS, set_attribute_calls)

    def test_set_genai_retrieval_attributes_skips_none_values(self) -> None:
        span = self._make_span()
        set_genai_retrieval_attributes(span)
        span.set_attribute.assert_not_called()

    def test_genai_retrieval_query_text_attribute_key(self) -> None:
        """Verify the attribute key matches the OTEL GenAI spec v1.36.0."""
        self.assertEqual(
            GenAIAttributes.RETRIEVAL.QUERY_TEXT, "gen_ai.retrieval.query.text"
        )

    # ------------------------------------------------------------------ #
    # set_genai_tool_attributes                                            #
    # ------------------------------------------------------------------ #

    def test_set_genai_tool_attributes_sets_expected_attributes(
        self,
    ) -> None:
        span = self._make_span()
        set_genai_tool_attributes(
            span,
            tool_name="search",
            call_arguments='{"query": "hello"}',
            call_result="result text",
        )
        set_attribute_calls = {
            c.args[0]: c.args[1] for c in span.set_attribute.call_args_list
        }
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.TOOL.NAME], "search"
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.TOOL.CALL_ARGUMENTS],
            '{"query": "hello"}',
        )
        self.assertEqual(
            set_attribute_calls[GenAIAttributes.TOOL.CALL_RESULT], "result text"
        )

    def test_set_genai_tool_attributes_skips_none_values(self) -> None:
        span = self._make_span()
        set_genai_tool_attributes(span)
        span.set_attribute.assert_not_called()

    # ------------------------------------------------------------------ #
    # Content Capture Policy & Span Events                                #
    # ------------------------------------------------------------------ #

    def test_content_capture_policy_default_disabled(self) -> None:
        """Content capture defaults to False for PII safety."""
        from trulens.experimental.otel_tracing.core.span import (
            is_content_capture_enabled,
        )
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )

        set_content_capture(None)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(is_content_capture_enabled())

    def test_content_capture_policy_env_vars(self) -> None:
        """Environment variables enable content capture."""
        from trulens.experimental.otel_tracing.core.span import (
            is_content_capture_enabled,
        )
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )

        set_content_capture(None)
        with patch.dict(os.environ, {"TRULENS_OTEL_CAPTURE_CONTENT": "true"}):
            self.assertTrue(is_content_capture_enabled())

        set_content_capture(None)
        with patch.dict(
            os.environ,
            {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "1"},
        ):
            self.assertTrue(is_content_capture_enabled())

    def test_genai_inference_event_single_event_model(self) -> None:
        """Verify single event gen_ai.client.inference.operation.details is emitted when opted in."""
        from trulens.experimental.otel_tracing.core.span import (
            add_genai_inference_event,
        )
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )
        from trulens.otel.semconv.trace import GenAIEvents

        span = Mock()
        span.add_event = Mock()

        # When opted out (default): no events emitted
        set_content_capture(False)
        add_genai_inference_event(
            span,
            input_messages="What is TruLens?",
            output_messages="TruLens is LLM observability.",
        )
        span.add_event.assert_not_called()

        # When opted in: single spec-compliant event emitted
        set_content_capture(True)
        add_genai_inference_event(
            span,
            input_messages="What is TruLens?",
            output_messages="TruLens is LLM observability.",
            role="user",
            finish_reason="stop",
        )

        span.add_event.assert_called_once()
        event_name = span.add_event.call_args.args[0]
        event_attrs = span.add_event.call_args.kwargs.get("attributes", {})

        self.assertEqual(
            event_name, GenAIEvents.CLIENT_INFERENCE_OPERATION_DETAILS
        )
        self.assertEqual(
            event_name, "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(
            event_attrs[GenAIEvents.EventAttributes.INPUT_MESSAGES],
            "What is TruLens?",
        )
        self.assertEqual(
            event_attrs[GenAIEvents.EventAttributes.OUTPUT_MESSAGES],
            "TruLens is LLM observability.",
        )

    def test_genai_prompt_and_completion_convenience_wrappers(self) -> None:
        """Verify convenience wrappers emit gen_ai.client.inference.operation.details."""
        from trulens.experimental.otel_tracing.core.span import (
            add_genai_completion_event,
        )
        from trulens.experimental.otel_tracing.core.span import (
            add_genai_prompt_event,
        )
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )
        from trulens.otel.semconv.trace import GenAIEvents

        span = Mock()
        span.add_event = Mock()

        set_content_capture(True)
        add_genai_prompt_event(span, prompt="What is TruLens?", role="user")
        add_genai_completion_event(
            span,
            completion="TruLens is LLM observability.",
            finish_reason="stop",
        )

        self.assertEqual(span.add_event.call_count, 2)
        for call in span.add_event.call_args_list:
            self.assertEqual(
                call.args[0], GenAIEvents.CLIENT_INFERENCE_OPERATION_DETAILS
            )

    def test_genai_retrieval_events(self) -> None:
        """Verify retrieval events are emitted when opted in."""
        from trulens.experimental.otel_tracing.core.span import (
            add_genai_retrieval_events,
        )
        from trulens.experimental.otel_tracing.core.span import (
            set_content_capture,
        )
        from trulens.otel.semconv.trace import GenAIEvents

        span = Mock()
        span.add_event = Mock()

        set_content_capture(False)
        add_genai_retrieval_events(span, query_text="query", documents=["doc1"])
        span.add_event.assert_not_called()

        set_content_capture(True)
        add_genai_retrieval_events(span, query_text="query", documents=["doc1"])
        self.assertEqual(span.add_event.call_count, 2)
        event_names = [c.args[0] for c in span.add_event.call_args_list]
        self.assertIn(GenAIEvents.RETRIEVAL_QUERY, event_names)
        self.assertIn(GenAIEvents.RETRIEVAL_DOCUMENTS, event_names)

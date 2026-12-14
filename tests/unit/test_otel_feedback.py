"""
Tests for OTEL Feedback methods.
"""

import os
from unittest import mock

from trulens.core.feedback import Feedback
from trulens.core.feedback.selector import Selector
from trulens.feedback import llm_provider
from trulens.feedback.groundtruth import GroundTruthAgreement
from trulens.otel.semconv.trace import SpanAttributes

from tests.util.otel_test_case import OtelTestCase


class _SignatureOnlyProvider(llm_provider.LLMProvider):
    """Never calls a model. The tests only read the metric signatures."""

    def __init__(self):
        super().__init__(endpoint=None, model_engine="mock-model")

    def _create_chat_completion(self, prompt=None, messages=None, **kwargs):
        raise NotImplementedError


class TestOtelFeedback(OtelTestCase):
    def _mock_feedback_function_1(self, x: str) -> float:
        return 0.1

    def _mock_feedback_function_2(self, x: str, y: str) -> float:
        return 0.2

    def _mock_feedback_function_3(self, x: str, y: str, z: str) -> float:
        return 0.3

    def _mock_conversation_feedback(
        self, records: list, reference_topics: list
    ) -> float:
        return float(bool(records and reference_topics))

    def test_on_conversation_with_arguments(self) -> None:
        feedback = (
            Feedback(self._mock_conversation_feedback)
            .on_conversation()
            .with_arguments(reference_topics=["billing"])
        )
        self.assertEqual(
            feedback.selectors,
            {"records": Selector.select_conversation()},
        )
        self.assertEqual(
            feedback.implementation_kwargs,
            {"reference_topics": ["billing"]},
        )
        self.assertTrue(feedback.is_conversation_level)
        feedback.check_otel_selectors()
        self.assertEqual(feedback(records=[{"input": "hello"}]), 1.0)

    def test_conversation_selector_scope_validation(self) -> None:
        feedback = Feedback(
            self._mock_feedback_function_2,
            selectors={
                "x": Selector.select_conversation_input(),
                "y": Selector.select_record_output(),
            },
        )
        with self.assertRaisesRegex(ValueError, "cannot be mixed"):
            feedback.check_otel_selectors()

    def test_record_selector_is_not_conversation_level(self) -> None:
        feedback = Feedback(self._mock_feedback_function_1).on_input()
        self.assertFalse(feedback.is_conversation_level)

    def test_on_input(self) -> None:
        feedback = Feedback(self._mock_feedback_function_1).on_input()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_input()}
        )
        feedback = Feedback(self._mock_feedback_function_2).on_input()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_input()}
        )
        feedback = Feedback(self._mock_feedback_function_3).on_input()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_input()}
        )

    def test_on_output(self) -> None:
        feedback = Feedback(self._mock_feedback_function_1).on_output()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_output()}
        )
        feedback = Feedback(self._mock_feedback_function_2).on_output()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_output()}
        )
        feedback = Feedback(self._mock_feedback_function_3).on_output()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_output()}
        )

    def test_on_input_output(self) -> None:
        with self.assertRaises(TypeError):
            Feedback(self._mock_feedback_function_1).on_input_output()
        feedback = Feedback(self._mock_feedback_function_2).on_input_output()
        self.assertEqual(
            feedback.selectors,
            {
                "x": Selector.select_record_input(),
                "y": Selector.select_record_output(),
            },
        )
        feedback = Feedback(self._mock_feedback_function_3).on_input_output()
        self.assertEqual(
            feedback.selectors,
            {
                "x": Selector.select_record_input(),
                "y": Selector.select_record_output(),
            },
        )

    def test_on_default(self) -> None:
        feedback = Feedback(self._mock_feedback_function_1).on_default()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_output()}
        )
        feedback = Feedback(self._mock_feedback_function_2).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "x": Selector.select_record_input(),
                "y": Selector.select_record_output(),
            },
        )
        with self.assertRaises(RuntimeError):
            Feedback(self._mock_feedback_function_3).on_default()

    def _mock_feedback_function_kwargs_1(self, x: str, **kwargs) -> float:
        return 0.1

    def _mock_feedback_function_kwargs_2(
        self, x: str, y: str, **kwargs
    ) -> float:
        return 0.2

    def _mock_feedback_function_args_first(self, *args, x: str) -> float:
        return 0.1

    def _mock_feedback_function_args_first_2(
        self, *args, x: str, y: str
    ) -> float:
        return 0.2

    def test_on_default_skips_var_keyword_parameters(self) -> None:
        feedback = Feedback(self._mock_feedback_function_kwargs_1).on_default()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_output()}
        )
        feedback = Feedback(self._mock_feedback_function_kwargs_2).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "x": Selector.select_record_input(),
                "y": Selector.select_record_output(),
            },
        )

    def test_on_default_skips_var_positional_parameters(self) -> None:
        feedback = Feedback(
            self._mock_feedback_function_args_first
        ).on_default()
        self.assertEqual(
            feedback.selectors, {"x": Selector.select_record_output()}
        )
        feedback = Feedback(
            self._mock_feedback_function_args_first_2
        ).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "x": Selector.select_record_input(),
                "y": Selector.select_record_output(),
            },
        )

    # Shaped like the LLM provider metrics: required inputs, then optional
    # settings such as criteria and temperature.
    def _mock_feedback_function_optional_1(
        self,
        text: str,
        criteria: str = None,
        temperature: float = 0.0,
        **kwargs,
    ) -> float:
        return 0.1

    def _mock_feedback_function_optional_2(
        self,
        prompt: str,
        response: str,
        criteria: str = None,
        temperature: float = 0.0,
        **kwargs,
    ) -> float:
        return 0.2

    def test_on_default_uses_required_parameters_when_more_than_two(
        self,
    ) -> None:
        feedback = Feedback(
            self._mock_feedback_function_optional_1
        ).on_default()
        self.assertEqual(
            feedback.selectors, {"text": Selector.select_record_output()}
        )
        feedback = Feedback(
            self._mock_feedback_function_optional_2
        ).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "prompt": Selector.select_record_input(),
                "response": Selector.select_record_output(),
            },
        )

    def _mock_feedback_function_default_2(
        self, prompt: str, response: str = None
    ) -> float:
        return 0.2

    def _mock_feedback_function_required_3(
        self, x: str, y: str, z: str, threshold: float = 1.0
    ) -> float:
        return 0.3

    def test_on_default_keeps_mapping_for_two_parameters(self) -> None:
        feedback = Feedback(self._mock_feedback_function_default_2).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "prompt": Selector.select_record_input(),
                "response": Selector.select_record_output(),
            },
        )

    def test_on_default_raises_for_three_required_parameters(self) -> None:
        with self.assertRaises(RuntimeError):
            Feedback(self._mock_feedback_function_required_3).on_default()

    def _mock_feedback_function_threshold_1(
        self, text: str, threshold: float = 1.0
    ) -> float:
        return len(text) * threshold

    def test_on_default_skips_arguments_bound_by_with_arguments(self) -> None:
        feedback = (
            Feedback(self._mock_feedback_function_threshold_1)
            .with_arguments(threshold=0.125)
            .on_default()
        )
        self.assertEqual(
            feedback.selectors, {"text": Selector.select_record_output()}
        )
        self.assertEqual(feedback(text="test"), 0.5)
        feedback = (
            Feedback(self._mock_feedback_function_3)
            .with_arguments(z="bound")
            .on_default()
        )
        self.assertEqual(
            feedback.selectors,
            {
                "x": Selector.select_record_input(),
                "y": Selector.select_record_output(),
            },
        )

    class _UninitializedProvider:
        def method(self, text: str) -> float:
            return 0.1

    def test_on_default_warns_about_self_argument(self) -> None:
        with self.assertLogs(
            "trulens.core.metric.metric", level="WARNING"
        ) as logs:
            Feedback(self._UninitializedProvider.method).on_default()
        self.assertIn("has `self` as argument", "\n".join(logs.output))

    def _assert_selects_retrieved_contexts(
        self, selector: Selector, collect_list: bool
    ) -> None:
        self.assertEqual(selector.span_type, SpanAttributes.SpanType.RETRIEVAL)
        self.assertEqual(selector.collect_list, collect_list)
        self.assertEqual(
            selector.span_attributes_processor({
                SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: ["a", "b"]
            }),
            ["a", "b"],
        )

    def test_on_default_gives_context_relevance_each_retrieved_context(
        self,
    ) -> None:
        provider = _SignatureOnlyProvider()
        for imp in [
            provider.context_relevance,
            provider.context_relevance_with_cot_reasons,
        ]:
            with self.subTest(imp=imp.__name__):
                feedback = Feedback(imp).on_default()
                self.assertEqual(
                    set(feedback.selectors), {"question", "context"}
                )
                self.assertEqual(
                    feedback.selectors["question"],
                    Selector.select_record_input(),
                )
                self._assert_selects_retrieved_contexts(
                    feedback.selectors["context"], collect_list=False
                )
                feedback.check_otel_selectors()

    def test_on_default_gives_groundedness_all_retrieved_contexts(self) -> None:
        provider = _SignatureOnlyProvider()
        feedback = Feedback(
            provider.groundedness_measure_with_cot_reasons
        ).on_default()
        self.assertEqual(set(feedback.selectors), {"source", "statement"})
        self._assert_selects_retrieved_contexts(
            feedback.selectors["source"], collect_list=True
        )
        self.assertEqual(
            feedback.selectors["statement"], Selector.select_record_output()
        )
        feedback.check_otel_selectors()

    def _mock_groundedness_with_setting(
        self, source: str, statement: str, threshold: float = 0.5
    ) -> float:
        return 0.3

    def _mock_context_relevance_with_kwargs(
        self, question: str, context: str, **kwargs
    ) -> float:
        return 0.2

    def test_on_default_reads_contexts_when_settings_are_bound_or_kwargs(
        self,
    ) -> None:
        feedback = (
            Feedback(self._mock_groundedness_with_setting)
            .with_arguments(threshold=0.7)
            .on_default()
        )
        self._assert_selects_retrieved_contexts(
            feedback.selectors["source"], collect_list=True
        )
        self.assertEqual(
            feedback.selectors["statement"], Selector.select_record_output()
        )
        feedback = Feedback(
            self._mock_context_relevance_with_kwargs
        ).on_default()
        self.assertEqual(
            feedback.selectors["question"], Selector.select_record_input()
        )
        self._assert_selects_retrieved_contexts(
            feedback.selectors["context"], collect_list=False
        )

    def test_on_default_keeps_input_output_for_other_provider_metrics(
        self,
    ) -> None:
        provider = _SignatureOnlyProvider()
        feedback = Feedback(provider.relevance_with_cot_reasons).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "prompt": Selector.select_record_input(),
                "response": Selector.select_record_output(),
            },
        )
        # Here `source` is the text that was summarized, so it is the app
        # input and not the retrieved contexts.
        feedback = Feedback(
            provider.comprehensiveness_with_cot_reasons
        ).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "source": Selector.select_record_input(),
                "summary": Selector.select_record_output(),
            },
        )

    def test_on_default_does_not_guess_inputs_from_elsewhere(self) -> None:
        provider = _SignatureOnlyProvider()
        ground_truth = GroundTruthAgreement(
            [{"query": "q", "expected_response": "r"}], provider=provider
        )
        for imp in [
            provider.citation_accuracy,
            provider.coherence_across_turns,
            provider.topic_adherence,
            provider.tool_selection_with_cot_reasons,
            ground_truth.ndcg_at_k,
        ]:
            with self.subTest(imp=imp.__name__):
                with self.assertRaises(RuntimeError):
                    Feedback(imp).on_default()

    def test_on_default_raises_for_rag_metrics_outside_otel_mode(self) -> None:
        provider = _SignatureOnlyProvider()
        with mock.patch.dict(os.environ, {"TRULENS_OTEL_TRACING": "0"}):
            for imp in [
                provider.context_relevance_with_cot_reasons,
                provider.groundedness_measure_with_cot_reasons,
            ]:
                with self.subTest(imp=imp.__name__):
                    with self.assertRaises(RuntimeError):
                        Feedback(imp).on_default()

    def _mock_feedback_function_question_context(
        self, question: str, context: str
    ) -> float:
        return 0.2

    def test_on_default_keeps_mapping_for_two_parameter_rag_names(self) -> None:
        feedback = Feedback(
            self._mock_feedback_function_question_context
        ).on_default()
        self.assertEqual(
            feedback.selectors,
            {
                "question": Selector.select_record_input(),
                "context": Selector.select_record_output(),
            },
        )

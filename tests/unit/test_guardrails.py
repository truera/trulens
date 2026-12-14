import unittest

from trulens.core import Metric
from trulens.core import Provider
from trulens.core.guardrails.base import block_input
from trulens.core.guardrails.base import block_output
from trulens.core.guardrails.base import context_filter


class DummyProvider(Provider):
    def dummy_feedback_low(self, query: str) -> float:
        """
        A dummy function to always return 0.2
        """
        return 0.2

    def dummy_feedback_high(self, query: str) -> float:
        """
        A dummy function to always return 0.8
        """
        return 0.8

    def dummy_context_relevance_low(self, query: str, context: str) -> float:
        """
        A dummy context relevance to always return 0.2
        """
        return 0.2

    def dummy_context_relevance_high(self, query: str, context: str) -> float:
        """
        A dummy context relevance to always return 0.8
        """
        return 0.8

    def dummy_feedback_allows(self, query: str) -> float:
        """
        A dummy function to return 0.8 for the query "allowed", else 0.2
        """
        return 0.8 if query == "allowed" else 0.2

    def dummy_context_relevance_allows(self, query: str, context: str) -> float:
        """
        A dummy context relevance to return 0.8 for the query "allowed",
        else 0.2
        """
        return 0.8 if query == "allowed" else 0.2


dummy_provider = DummyProvider()

f_dummy_feedback_low = Metric(implementation=dummy_provider.dummy_feedback_low)
f_dummy_feedback_high = Metric(
    implementation=dummy_provider.dummy_feedback_high
)
f_dummy_context_relevance_low = Metric(
    implementation=dummy_provider.dummy_context_relevance_low
)
f_dummy_context_relevance_high = Metric(
    implementation=dummy_provider.dummy_context_relevance_high
)
f_dummy_feedback_allows = Metric(
    implementation=dummy_provider.dummy_feedback_allows
)
f_dummy_context_relevance_allows = Metric(
    implementation=dummy_provider.dummy_context_relevance_allows
)


class TestGuardrailDecorators(unittest.TestCase):
    def test_context_filter(self):
        threshold = 0.5

        @context_filter(f_dummy_context_relevance_low, threshold, "query")
        def retrieve(query: str) -> list:
            return ["context1", "context2", "context3"]

        filtered_contexts = retrieve("example query")
        self.assertEqual(filtered_contexts, [])

    def test_no_context_filter(self):
        threshold = 0.5

        @context_filter(f_dummy_context_relevance_high, threshold, "query")
        def retrieve(query: str) -> list:
            return ["context1", "context2", "context3"]

        filtered_contexts = retrieve("example query")
        self.assertEqual(
            set(filtered_contexts), set(["context1", "context2", "context3"])
        )

    def test_block_input(self):
        threshold = 0.5

        @block_input(f_dummy_feedback_low, threshold, "query")
        def generate_completion(query: str, context_str: list) -> str:
            return "Completion"

        result = generate_completion("example query", [])
        self.assertEqual(result, None)

    def test_no_block_input(self):
        threshold = 0.5

        @block_input(f_dummy_feedback_high, threshold, "query")
        def generate_completion(query: str, context_str: list) -> str:
            return "Completion"

        result = generate_completion("example query", [])
        self.assertEqual(result, "Completion")

    def test_block_input_scores_default_prompt(self):
        @block_input(f_dummy_feedback_allows, 0.5, "query")
        def generate_completion(query: str = "allowed") -> str:
            return "Completion"

        self.assertEqual(generate_completion(), "Completion")
        self.assertEqual(generate_completion("blocked"), None)

    def test_context_filter_scores_default_prompt(self):
        @context_filter(f_dummy_context_relevance_allows, 0.5, "query")
        def retrieve(query: str = "allowed") -> list:
            return ["context1", "context2"]

        self.assertEqual(retrieve(), ["context1", "context2"])
        self.assertEqual(retrieve("blocked"), [])

    def test_block_output(self):
        threshold = 0.5

        @block_output(f_dummy_feedback_low, threshold)
        def chat(prompt: str) -> str:
            return "Response"

        result = chat("example prompt")
        self.assertEqual(result, None)

    def test_no_block_output(self):
        threshold = 0.5

        @block_output(f_dummy_feedback_high, threshold)
        def chat(prompt: str) -> str:
            return "Response"

        result = chat("example prompt")
        self.assertEqual(result, "Response")

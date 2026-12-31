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


class TestAsyncGuardrailDecorators(unittest.IsolatedAsyncioTestCase):
    """Regression tests for #3230: async-decorated functions must be awaited.

    Before the fix the decorators called ``func(...)`` synchronously, so an
    ``async def`` produced an un-awaited coroutine: ``block_output`` scored the
    coroutine object (letting unsafe answers through) and ``block_input`` /
    ``context_filter`` raised ``TypeError``.
    """

    async def test_block_output_async_scores_the_answer_not_the_coroutine(self):
        # Scores the literal text: "unsafe" -> 0.0, anything else -> 1.0. If the
        # decorator scored the coroutine (the #3230 bug) instead of the awaited
        # answer, str(coroutine) contains no "unsafe" and would wrongly score
        # 1.0 and let the unsafe answer through.
        def judge(text) -> float:
            return 0.0 if "unsafe" in str(text) else 1.0

        @block_output(
            Metric(implementation=judge), threshold=0.5, return_value="blocked"
        )
        async def chat(prompt: str) -> str:
            return "unsafe answer"

        result = await chat("hi")
        self.assertEqual(result, "blocked")

    async def test_block_output_async_passes_safe_answer(self):
        def judge(text) -> float:
            return 0.0 if "unsafe" in str(text) else 1.0

        @block_output(
            Metric(implementation=judge), threshold=0.5, return_value="blocked"
        )
        async def chat(prompt: str) -> str:
            return "safe answer"

        result = await chat("hi")
        self.assertEqual(result, "safe answer")

    async def test_block_input_async_blocked_returns_value(self):
        threshold = 0.5

        @block_input(
            f_dummy_feedback_low, threshold, "query", return_value="blocked"
        )
        async def generate_completion(query: str) -> str:
            return "Completion"

        result = await generate_completion("example query")
        self.assertEqual(result, "blocked")

    async def test_block_input_async_passes(self):
        threshold = 0.5

        @block_input(
            f_dummy_feedback_high, threshold, "query", return_value="blocked"
        )
        async def generate_completion(query: str) -> str:
            return "Completion"

        result = await generate_completion("example query")
        self.assertEqual(result, "Completion")

    async def test_context_filter_async_excludes_low_relevance(self):
        threshold = 0.5

        @context_filter(f_dummy_context_relevance_low, threshold, "query")
        async def retrieve(query: str) -> list:
            return ["context1", "context2"]

        filtered = await retrieve("example query")
        self.assertEqual(filtered, [])

    async def test_context_filter_async_keeps_high_relevance(self):
        threshold = 0.5

        @context_filter(f_dummy_context_relevance_high, threshold, "query")
        async def retrieve(query: str) -> list:
            return ["context1", "context2"]

        filtered = await retrieve("example query")
        self.assertEqual(set(filtered), {"context1", "context2"})

    async def test_context_filter_async_generator_return(self):
        # Regression for @greglum's edge case on #3245: when the async function
        # returns a one-shot iterator (generator or map), materializing contexts
        # before scoring prevents silent data loss from double consumption.
        threshold = 0.5

        @context_filter(f_dummy_context_relevance_high, threshold, "query")
        async def retrieve(query: str):
            return (c for c in ["context1", "context2"])

        filtered = await retrieve("example query")
        self.assertEqual(set(filtered), {"context1", "context2"})

    async def test_context_filter_async_map_return(self):
        # Same edge case with a map object (also one-shot).
        threshold = 0.5

        @context_filter(f_dummy_context_relevance_high, threshold, "query")
        async def retrieve(query: str):
            return map(lambda c: c, ["context1", "context2"])

        filtered = await retrieve("example query")
        self.assertEqual(set(filtered), {"context1", "context2"})

import pandas as pd
import pytest
from trulens.apps.app import TruApp
from trulens.core import Metric
from trulens.core.feedback.selector import Selector
from trulens.core.otel.instrument import instrument
from trulens.core.session import TruSession
from trulens.otel.semconv.trace import SpanAttributes

from tests.util.otel_test_case import OtelTestCase

try:
    # Initialize langchain globals for langchain 1.x compatibility
    try:
        from langchain_core import globals as langchain_globals

        langchain_globals.set_debug(False)
        langchain_globals.set_verbose(False)
    except (ImportError, AttributeError):
        pass

    from langchain_core.messages import AIMessage
    from langgraph.graph import END
    from langgraph.graph import START
    from langgraph.graph import MessagesState
    from langgraph.graph import StateGraph
    from trulens.apps.langgraph.inline_evaluations import inline_evaluation
except Exception:
    pass


@pytest.mark.optional
class TestOtelInlineEvaluations(OtelTestCase):
    def _create_and_invoke_simple_app(self, emit_spans: bool) -> pd.DataFrame:
        # Create feedback function (higher is better by default).
        def simple_feedback(text: str) -> float:
            if text == "Kojikun":
                return 0.42
            return 0.0

        feedback_func = Metric(
            implementation=simple_feedback,
            selectors={"text": Selector(span_attribute="test_output")},
        )

        # Create a simple langgraph app.
        @inline_evaluation(feedback_func, emit_spans=emit_spans)
        @instrument(
            attributes=lambda ret, exception, *args, **kwargs: {
                "test_output": "Kojikun"
            }
        )
        def simple_node(state: MessagesState) -> MessagesState:
            state["messages"].append(AIMessage("Sachiboy"))
            return state

        workflow = StateGraph(MessagesState)
        workflow.add_node("simple_node", simple_node)
        workflow.add_edge(START, "simple_node")
        workflow.add_edge("simple_node", END)
        graph = workflow.compile()

        # Inline evaluations run synchronously without a background evaluator.
        tru_app = TruApp(
            graph,
            app_name="test_app",
            app_version="v1",
            start_evaluator=False,
        )

        # Call the app.
        initial_state = MessagesState(messages=["Nolan"])
        with tru_app:
            result = graph.invoke(initial_state)
        TruSession().force_flush()

        # Validate messages contain original content, guidance, and labeled result.
        def content_of(msg):
            return msg if isinstance(msg, str) else getattr(msg, "content", msg)

        assert content_of(result["messages"][0]) == "Nolan"
        assert content_of(result["messages"][1]) == "Sachiboy"

        guidance_msgs = [
            m
            for m in result["messages"]
            if isinstance(getattr(m, "content", None), str)
            and m.content.startswith("[Inline Evaluation Guidance]")
        ]
        assert len(guidance_msgs) == 1
        g = guidance_msgs[0].content
        assert "Heads-up: an inline evaluation" in g
        assert "Feedback: simple_feedback" in g
        assert "(higher is better)" in g
        assert "[Inline Evaluation Result]" in g
        assert "0.42" in g

        return self._get_events()

    def test_unemitted_spans(self) -> None:
        events = self._create_and_invoke_simple_app(emit_spans=False)
        span_types = [
            curr[SpanAttributes.SPAN_TYPE]
            for curr in events["record_attributes"]
        ]

        # When emit_spans=False, we should NOT see EVAL_ROOT or EVAL spans
        # But we DO see RECORD_ROOT, UNKNOWN (graph workflow), and GRAPH_NODE spans
        self.assertIn(SpanAttributes.SpanType.RECORD_ROOT, span_types)
        self.assertNotIn(SpanAttributes.SpanType.EVAL_ROOT, span_types)
        self.assertNotIn(SpanAttributes.SpanType.EVAL, span_types)

        # Verify the record root is the first span
        self.assertEqual(
            SpanAttributes.SpanType.RECORD_ROOT,
            span_types[0],
            "First span should be RECORD_ROOT",
        )

    def test_emitted_spans(self) -> None:
        events = self._create_and_invoke_simple_app(emit_spans=True)
        span_types = [
            curr[SpanAttributes.SPAN_TYPE]
            for curr in events["record_attributes"]
        ]

        # When emit_spans=True, we SHOULD see EVAL_ROOT and EVAL spans
        # along with RECORD_ROOT and graph infrastructure spans
        self.assertIn(SpanAttributes.SpanType.RECORD_ROOT, span_types)
        self.assertIn(SpanAttributes.SpanType.EVAL_ROOT, span_types)
        self.assertIn(SpanAttributes.SpanType.EVAL, span_types)

        # Find the EVAL_ROOT span and verify it has the score
        eval_root_idx = span_types.index(SpanAttributes.SpanType.EVAL_ROOT)
        self.assertEqual(
            0.42,
            events.iloc[eval_root_idx]["record_attributes"][
                SpanAttributes.EVAL_ROOT.SCORE
            ],
        )

    def test_guidance_direction_respects_higher_is_better_flag(self) -> None:
        # lower-is-better feedback
        def simple_feedback(text: str) -> float:
            return 0.25

        feedback_func = Metric(
            implementation=simple_feedback,
            higher_is_better=False,
            selectors={"text": Selector(span_attribute="test_output")},
        )

        @inline_evaluation(feedback_func, emit_spans=False)
        @instrument(
            attributes=lambda ret, exception, *args, **kwargs: {
                "test_output": "anything"
            }
        )
        def simple_node(state: MessagesState) -> MessagesState:
            state["messages"].append(AIMessage("msg"))
            return state

        workflow = StateGraph(MessagesState)
        workflow.add_node("simple_node", simple_node)
        workflow.add_edge(START, "simple_node")
        workflow.add_edge("simple_node", END)
        graph = workflow.compile()

        tru_app = TruApp(
            graph,
            app_name="test_app",
            app_version="v1",
            start_evaluator=False,
        )
        initial_state = MessagesState(messages=["start"])
        with tru_app:
            result = graph.invoke(initial_state)

        guidance_msgs = [
            m
            for m in result["messages"]
            if isinstance(getattr(m, "content", None), str)
            and m.content.startswith("[Inline Evaluation Guidance]")
        ]
        assert len(guidance_msgs) == 1
        g = guidance_msgs[0].content
        assert "(lower is better)" in g
        assert "[Inline Evaluation Result]" in g

    def test_guidance_added_per_inline_eval_across_multiple_nodes(self) -> None:
        # Feedback function
        def simple_feedback(text: str) -> float:
            return 0.5

        feedback_func = Metric(
            implementation=simple_feedback,
            selectors={"text": Selector(span_attribute="test_output")},
        )

        @inline_evaluation(feedback_func, emit_spans=False)
        @instrument(
            attributes=lambda ret, exception, *args, **kwargs: {
                "test_output": "a"
            }
        )
        def node_a(state: MessagesState) -> MessagesState:
            state["messages"].append(AIMessage("A"))
            return state

        @inline_evaluation(feedback_func, emit_spans=False)
        @instrument(
            attributes=lambda ret, exception, *args, **kwargs: {
                "test_output": "b"
            }
        )
        def node_b(state: MessagesState) -> MessagesState:
            state["messages"].append(AIMessage("B"))
            return state

        workflow = StateGraph(MessagesState)
        workflow.add_node("node_a", node_a)
        workflow.add_node("node_b", node_b)
        workflow.add_edge(START, "node_a")
        workflow.add_edge("node_a", "node_b")
        workflow.add_edge("node_b", END)
        graph = workflow.compile()

        tru_app = TruApp(
            graph,
            app_name="test_app",
            app_version="v1",
            start_evaluator=False,
        )
        initial_state = MessagesState(messages=["start"])
        with tru_app:
            result = graph.invoke(initial_state)

        guidance_msgs = [
            m
            for m in result["messages"]
            if isinstance(getattr(m, "content", None), str)
            and m.content.startswith("[Inline Evaluation Guidance]")
        ]
        assert len(guidance_msgs) == 2
        for m in guidance_msgs:
            assert "[Inline Evaluation Result]" in m.content

    def test_emitted_spans_zip_pairs_list_arguments(self) -> None:
        # With combinations=ZIP the list items are paired by position, so the
        # judge runs on 2 pairs, not on all 4 question/answer pairs.
        from trulens.core.schema import feedback as feedback_schema

        calls = []

        def pair_ok(question: str, answer: str) -> float:
            calls.append((question, answer))
            return 1.0 if answer.startswith(question) else 0.0

        # Span attributes come back as tuples, so read them as lists.
        feedback_func = Metric(
            implementation=pair_ok,
            selectors={
                "question": Selector(
                    span_attributes_processor=lambda attributes: list(
                        attributes["questions"]
                    ),
                    collect_list=False,
                ),
                "answer": Selector(
                    span_attributes_processor=lambda attributes: list(
                        attributes["answers"]
                    ),
                    collect_list=False,
                ),
            },
        ).aggregate(combinations=feedback_schema.FeedbackCombinations.ZIP)

        @inline_evaluation(feedback_func, emit_spans=True)
        @instrument(
            attributes=lambda ret, exception, *args, **kwargs: {
                "questions": ["q1", "q2"],
                "answers": ["q1-a", "q2-a"],
            }
        )
        def pair_node(state: MessagesState) -> MessagesState:
            state["messages"].append(AIMessage("paired"))
            return state

        workflow = StateGraph(MessagesState)
        workflow.add_node("pair_node", pair_node)
        workflow.add_edge(START, "pair_node")
        workflow.add_edge("pair_node", END)
        graph = workflow.compile()

        tru_app = TruApp(
            graph,
            app_name="test_app",
            app_version="v1",
            start_evaluator=False,
        )
        with tru_app:
            graph.invoke(MessagesState(messages=["start"]))
        TruSession().force_flush()

        self.assertListEqual([("q1", "q1-a"), ("q2", "q2-a")], calls)
        events = self._get_events()
        eval_root_scores = [
            curr[SpanAttributes.EVAL_ROOT.SCORE]
            for curr in events["record_attributes"]
            if curr[SpanAttributes.SPAN_TYPE]
            == SpanAttributes.SpanType.EVAL_ROOT
        ]
        self.assertListEqual([1.0], eval_root_scores)

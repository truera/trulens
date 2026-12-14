"""Tests for FeedbackCombinations handling in OTEL feedback computation."""

import contextlib
from unittest import mock
from unittest.mock import patch

import pandas as pd
from trulens.core import Metric
from trulens.core.feedback.feedback_function_input import FeedbackFunctionInput
from trulens.core.feedback.selector import Selector
from trulens.core.schema import feedback as feedback_schema
from trulens.feedback import computer
from trulens.otel.semconv.trace import SpanAttributes

RECORD_ID = "record1"


def _implementation(a, b):
    return 1.0


def _make_metric(combinations: feedback_schema.FeedbackCombinations) -> Metric:
    return Metric(
        implementation=_implementation,
        name="combination_metric",
        selectors={
            "a": Selector(
                span_type=SpanAttributes.SpanType.RETRIEVAL,
                span_attribute=SpanAttributes.RETRIEVAL.QUERY_TEXT,
            ),
            "b": Selector(
                span_type=SpanAttributes.SpanType.RECORD_ROOT,
                span_attribute=SpanAttributes.RECORD_ROOT.INPUT,
            ),
        },
    ).aggregate(combinations=combinations)


def _unflattened_inputs(*, a_values: int, b_values: int) -> dict:
    return {
        (RECORD_ID, None): {
            ("a",): [
                {"a": FeedbackFunctionInput(value=index)}
                for index in range(a_values)
            ],
            ("b",): [
                {"b": FeedbackFunctionInput(value=index)}
                for index in range(b_values)
            ],
        }
    }


def _run_feedback_computation(
    combinations: feedback_schema.FeedbackCombinations,
    *,
    a_values: int = 2,
    b_values: int = 2,
) -> list[dict]:
    """Run compute_feedback_by_span_group with mocked input collection."""
    captured = []

    def fake_run(flattened_inputs, *args, **kwargs):
        captured.extend(flattened_inputs)
        return len(flattened_inputs)

    unflattened_inputs = _unflattened_inputs(
        a_values=a_values, b_values=b_values
    )
    with (
        patch.object(
            computer,
            "_collect_inputs_from_events",
            side_effect=lambda *args, **kwargs: unflattened_inputs,
        ),
        patch.object(
            computer,
            "_map_record_id_to_record_roots",
            return_value={
                RECORD_ID: pd.Series({"record_attributes": {}}),
            },
        ),
        patch.object(computer, "_run_feedback_on_inputs", side_effect=fake_run),
    ):
        computer.compute_feedback_by_span_group(
            pd.DataFrame(),
            _make_metric(combinations),
            raise_error_on_no_feedbacks_computed=False,
        )
    return [
        {name: value.value for name, value in inputs.items()}
        for _, _, inputs in captured
    ]


def test_zip_combinations_pair_values_by_position() -> None:
    calls = _run_feedback_computation(feedback_schema.FeedbackCombinations.ZIP)
    assert calls == [{"a": 0, "b": 0}, {"a": 1, "b": 1}]


def test_zip_combinations_truncate_to_the_shortest_group() -> None:
    calls = _run_feedback_computation(
        feedback_schema.FeedbackCombinations.ZIP, b_values=3
    )
    assert calls == [{"a": 0, "b": 0}, {"a": 1, "b": 1}]


def test_product_still_drops_ambiguous_multi_value_inputs() -> None:
    # PRODUCT mode cannot pair two multi-value kwarg groups, so the existing
    # behavior of dropping those ambiguous inputs is unchanged.
    calls = _run_feedback_computation(
        feedback_schema.FeedbackCombinations.PRODUCT
    )
    assert calls == []


def test_flatten_inputs_zip_pairs_by_position() -> None:
    unflattened_inputs = _unflattened_inputs(a_values=2, b_values=2)
    flattened = computer._flatten_inputs(
        unflattened_inputs,
        combinations=feedback_schema.FeedbackCombinations.ZIP,
    )
    assert [
        {name: value.value for name, value in inputs.items()}
        for _, _, inputs in flattened
    ] == [{"a": 0, "b": 0}, {"a": 1, "b": 1}]


def test_validate_unflattened_inputs_zip_keeps_paired_inputs() -> None:
    unflattened_inputs = _unflattened_inputs(a_values=2, b_values=2)
    validated = computer._validate_unflattened_inputs(
        unflattened_inputs,
        [("a",), ("b",)],
        [RECORD_ID],
        "combination_metric",
        combinations=feedback_schema.FeedbackCombinations.ZIP,
    )
    assert list(validated) == [(RECORD_ID, None)]


def _pair_ok(question, answer):
    # 1.0 only when the answer belongs to its question.
    return 1.0 if answer.startswith(question) else 0.0


def _call_with_list_inputs(
    inputs: dict,
    combinations: feedback_schema.FeedbackCombinations,
) -> tuple[list[dict], float]:
    """Run _call_feedback_function with span recording stubbed out.

    Returns the kwargs of every judge call and the aggregated score.
    """
    calls = []

    def judge(question, answer):
        calls.append({"question": question, "answer": answer})
        return _pair_ok(question, answer)

    metric = Metric(implementation=judge, name="pair_ok")

    @contextlib.contextmanager
    def fake_recording_context(*args, **kwargs):
        yield mock.MagicMock()

    with (
        patch.object(
            computer,
            "OtelFeedbackComputationRecordingContext",
            fake_recording_context,
        ),
        patch.object(
            computer,
            "_call_feedback_function_under_eval_span",
            side_effect=lambda f, kwargs, *args, **kw: float(f(**kwargs)),
        ),
    ):
        score = computer._call_feedback_function(
            "pair_ok",
            metric,
            True,
            None,
            inputs,
            "app",
            "v1",
            "app_id",
            "run",
            "input_id",
            RECORD_ID,
            combinations=combinations,
        )
    return calls, score


def _list_input(values: list) -> FeedbackFunctionInput:
    return FeedbackFunctionInput(value=values, collect_list=False)


def test_zip_pairs_list_values_within_one_call() -> None:
    calls, score = _call_with_list_inputs(
        {
            "question": _list_input(["q1", "q2", "q3"]),
            "answer": _list_input(["q1-a", "q2-a", "q3-a"]),
        },
        feedback_schema.FeedbackCombinations.ZIP,
    )
    assert calls == [
        {"question": "q1", "answer": "q1-a"},
        {"question": "q2", "answer": "q2-a"},
        {"question": "q3", "answer": "q3-a"},
    ]
    assert score == 1.0


def test_zip_list_values_truncate_to_the_shortest_list() -> None:
    calls, score = _call_with_list_inputs(
        {
            "question": _list_input(["q1", "q2", "q3"]),
            "answer": _list_input(["q1-a", "q2-a"]),
        },
        feedback_schema.FeedbackCombinations.ZIP,
    )
    assert calls == [
        {"question": "q1", "answer": "q1-a"},
        {"question": "q2", "answer": "q2-a"},
    ]
    assert score == 1.0


def test_zip_passes_single_values_to_every_call() -> None:
    calls, score = _call_with_list_inputs(
        {
            "question": FeedbackFunctionInput(value="q1"),
            "answer": _list_input(["q1-a", "q2-a", "q1-b"]),
        },
        feedback_schema.FeedbackCombinations.ZIP,
    )
    assert calls == [
        {"question": "q1", "answer": "q1-a"},
        {"question": "q1", "answer": "q2-a"},
        {"question": "q1", "answer": "q1-b"},
    ]
    assert score == 2 / 3


def test_zip_with_a_single_value_is_not_aggregated() -> None:
    calls, score = _call_with_list_inputs(
        {
            "question": FeedbackFunctionInput(value="q1"),
            "answer": FeedbackFunctionInput(value="q1-a"),
        },
        feedback_schema.FeedbackCombinations.ZIP,
    )
    assert calls == [{"question": "q1", "answer": "q1-a"}]
    assert score == 1.0


def test_product_still_crosses_list_values_within_one_call() -> None:
    calls, score = _call_with_list_inputs(
        {
            "question": _list_input(["q1", "q2", "q3"]),
            "answer": _list_input(["q1-a", "q2-a", "q3-a"]),
        },
        feedback_schema.FeedbackCombinations.PRODUCT,
    )
    assert len(calls) == 9
    assert score == 1 / 3


def test_span_group_computation_passes_zip_to_each_call() -> None:
    function_name = "my_app.generate_pairs"
    metric = Metric(
        implementation=_pair_ok,
        name="pair_ok",
        selectors={
            "question": Selector(
                function_name=function_name,
                span_attribute="custom.questions",
                collect_list=False,
            ),
            "answer": Selector(
                function_name=function_name,
                span_attribute="custom.answers",
                collect_list=False,
            ),
        },
    ).aggregate(combinations=feedback_schema.FeedbackCombinations.ZIP)

    def event(span_id, parent_id, name, attributes):
        return {
            "record_attributes": {
                SpanAttributes.RECORD_ID: RECORD_ID,
                **attributes,
            },
            "resource_attributes": {},
            "trace": {"span_id": span_id, "parent_id": parent_id},
            "record": {"name": name, "events": []},
        }

    events = pd.DataFrame([
        event(
            "root",
            "",
            "root",
            {
                SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RECORD_ROOT,
                SpanAttributes.INPUT_ID: "input1",
            },
        ),
        event(
            "span1",
            "root",
            function_name,
            {
                SpanAttributes.CALL.FUNCTION: function_name,
                "custom.questions": ["q1", "q2", "q3"],
                "custom.answers": ["q1-a", "q2-a", "q3-a"],
            },
        ),
    ])
    received = []

    def fake_call(*args, **kwargs):
        received.append(kwargs.get("combinations"))

    with patch.object(
        computer, "_call_feedback_function", side_effect=fake_call
    ):
        computer.compute_feedback_by_span_group(events, metric)
    assert received == [feedback_schema.FeedbackCombinations.ZIP]

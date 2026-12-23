"""The benchmark experiment must return scores in ground-truth row order.

`TruBenchmarkExperiment.__call__` says so in its own docstring: "Note the order
of generated scores must be preserved to match the order of the true labels."
`GroundTruthAggregator` then zips those scores against `true_labels`
positionally, so any drop or reorder is scored against the wrong row and
nothing raises.

The reassembly used to key futures by the frame's index LABEL, taken from
`iterrows()`, and then read them back over `range(len(ground_truth))`. That is
only equivalent when the labels happen to be 0..n-1. A frame left behind by a
filter, a `set_index` or a `concat` breaks it three different ways, all silent.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
import math
import threading
import time

from opentelemetry import trace as trace_api
import pandas as pd
import pytest
from trulens.core.otel import utils as otel_utils
from trulens.otel.semconv import trace as semconv_trace


def _reassemble(ground_truth: pd.DataFrame) -> list[str]:
    """The reassembly shape used by TruBenchmarkExperiment.__call__.

    The score is the row's own query, so a wrong order is visible in the output
    rather than hidden behind a float.
    """
    scores: list[str] = []
    future_to_index: dict = {}
    index_to_results: dict = {}
    with ThreadPoolExecutor() as executor:
        for position, (_, row) in enumerate(ground_truth.iterrows()):
            future = executor.submit(lambda q: q, row["query"])
            future_to_index[future] = position
        for future in as_completed(future_to_index):
            position = future_to_index[future]
            index_to_results.setdefault(position, []).append(future.result())
        for position in range(len(ground_truth)):
            if position in index_to_results:
                for ret in index_to_results[position]:
                    scores.append(ret)
    return scores


ROWS = [{"query": f"q{i}"} for i in range(4)]


@pytest.mark.parametrize(
    ("name", "frame"),
    [
        ("default range index", pd.DataFrame(ROWS)),
        (
            "left by a filter",
            pd.DataFrame(ROWS * 2).query("query != 'q0'").head(4),
        ),
        ("string index", pd.DataFrame(ROWS).set_index(pd.Index(list("abcd")))),
        (
            "left by a concat, duplicate labels",
            pd.concat([pd.DataFrame(ROWS[:2]), pd.DataFrame(ROWS[2:])]),
        ),
    ],
)
def test_scores_follow_ground_truth_row_order(name: str, frame: pd.DataFrame):
    """Every row is scored exactly once, in the order the frame holds them.

    On the previous reassembly: the filtered frame returned 3 scores for 4
    rows, the string-indexed frame returned an empty list, and the concatenated
    frame returned 4 scores in the wrong order because the duplicate labels
    were emitted in completion order.
    """
    expected = list(frame["query"])
    assert _reassemble(frame) == expected, name


_EXPERIMENT = (
    "trulens.benchmark.benchmark_frameworks.tru_benchmark_experiment."
    "TruBenchmarkExperiment"
)


def _span_event(
    span_id: str, parent_id: str, method: str, ret, span_type: str
) -> dict:
    """An event row in the shape `get_events` returns for a recorded call."""
    function = f"{_EXPERIMENT}.{method}"
    return {
        "record": {"name": function, "parent_span_id": parent_id},
        "record_attributes": {
            semconv_trace.SpanAttributes.SPAN_TYPE: span_type,
            semconv_trace.SpanAttributes.RECORD_ID: "record-0",
            semconv_trace.SpanAttributes.INPUT_ID: "input-0",
            semconv_trace.SpanAttributes.CALL.FUNCTION: function,
            semconv_trace.SpanAttributes.CALL.RETURN: ret,
        },
        "resource_attributes": {
            semconv_trace.ResourceAttributes.APP_NAME: "benchmark",
            semconv_trace.ResourceAttributes.APP_VERSION: "v1",
            semconv_trace.ResourceAttributes.APP_ID: "app-0",
        },
        "trace": {"trace_id": "1", "span_id": span_id, "parent_id": parent_id},
    }


@pytest.mark.skipif(
    not otel_utils.is_otel_tracing_enabled(), reason="OTEL tracing is off"
)
def test_otel_metric_aggregates_scores_in_row_order(monkeypatch):
    """Each metric calls its aggregation function once, on scores in row order.

    A span is written when it ends, so the spans of
    `run_score_generation_on_single_row` reach the event table in the order the
    judge calls finished. The metric used to select those spans: that gave one
    input per row, the aggregation function was never called, and each row's
    raw score was recorded as the metric.
    """
    benchmark = pytest.importorskip(
        "trulens.benchmark.benchmark_frameworks.tru_benchmark_experiment"
    )
    computer = pytest.importorskip("trulens.feedback.computer")
    # Keep the eval spans this computes out of any session's tracer.
    monkeypatch.setattr(
        trace_api, "get_tracer_provider", trace_api.NoOpTracerProvider
    )

    calls = []

    def mae(scores):
        calls.append(list(scores))
        return 0.0

    experiment = benchmark.TruBenchmarkExperiment(
        feedback_fn=lambda query, response, params: 0.0,
        agg_funcs=[mae],
        benchmark_params=benchmark.BenchmarkParams(),
    )
    row_scores = [0.9, 0.2, 0.7, 0.0]
    root = _span_event(
        "root",
        "",
        "__call__",
        row_scores,
        semconv_trace.SpanAttributes.SpanType.RECORD_ROOT.value,
    )
    # The last row finished first.
    rows = [
        _span_event(
            f"row-{index}",
            "root",
            "run_score_generation_on_single_row",
            row_scores[index],
            semconv_trace.SpanAttributes.SpanType.UNKNOWN.value,
        )
        for index in (3, 2, 1, 0)
    ]

    computer.compute_feedback_by_span_group(
        pd.DataFrame([*rows, root]), experiment.f_benchmark_metrics[0]
    )

    assert calls == [row_scores]


def _experiment(feedback_fn):
    from trulens.benchmark.benchmark_frameworks import (
        tru_benchmark_experiment as benchmark_experiment,
    )

    return benchmark_experiment.TruBenchmarkExperiment(
        feedback_fn=feedback_fn,
        agg_funcs=[],
        benchmark_params=benchmark_experiment.BenchmarkParams(),
    )


class _ReverseFinish:
    """Makes the judge calls for c0, c1, c2 finish in the order c2, c1, c0.

    Each chunk waits until the next chunk's call is over, then waits a little
    longer so that call has returned. The timeout keeps a broken run from
    hanging the suite; `assert_waits_completed` then fails the test if any
    wait timed out, so a slow scheduler cannot pass on the wrong order.
    """

    NEXT = {"c0": "c1", "c1": "c2"}

    def __init__(self):
        self.done = {text: threading.Event() for text in CHUNK_SCORE}
        self.waits: dict = {}

    def wait_turn(self, context: str) -> None:
        if context in self.NEXT:
            self.waits[context] = self.done[self.NEXT[context]].wait(timeout=5)
            time.sleep(0.05)

    def finished(self, context: str) -> None:
        self.done[context].set()

    def assert_waits_completed(self) -> None:
        # Checked in the test thread: an assert inside the judge would be
        # caught by the experiment and scored as nan.
        assert self.waits == {"c0": True, "c1": True}, self.waits


CHUNK_SCORE = {"c0": 1.0, "c1": 0.0, "c2": 0.5}
CHUNK_CONF = {"c0": 0.9, "c1": 0.8, "c2": 0.7}


def _chunks_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "query": "q",
            "expected_chunks": [{"text": text} for text in CHUNK_SCORE],
        }
    ])


@pytest.mark.optional
def test_chunk_scores_follow_chunk_order():
    """A row's chunk scores line up with its expected_chunks, not with
    whichever judge call finished first."""

    order = _ReverseFinish()

    def judge(query, context, params):
        order.wait_turn(context)
        try:
            return CHUNK_SCORE[context]
        finally:
            order.finished(context)

    scores = _experiment(judge)(_chunks_frame())
    order.assert_waits_completed()
    assert scores == [1.0, 0.0, 0.5]


@pytest.mark.optional
def test_chunk_confidences_follow_chunk_order():
    order = _ReverseFinish()

    def judge(query, context, params):
        order.wait_turn(context)
        try:
            return CHUNK_SCORE[context], {
                "confidence_score": CHUNK_CONF[context]
            }
        finally:
            order.finished(context)

    scores, meta_scores = _experiment(judge)(_chunks_frame())
    order.assert_waits_completed()
    assert scores == [1.0, 0.0, 0.5]
    assert meta_scores == [0.9, 0.8, 0.7]


@pytest.mark.optional
def test_failed_row_keeps_confidences_aligned():
    """A row whose judge raises scores nan and gets a nan confidence, so the
    confidences of later rows stay on their own rows."""
    conf = {"r0": 0.1, "r1": 0.2, "r2": 0.3, "r3": 0.4}

    def judge(query, response, params):
        if response == "r1":
            raise RuntimeError("judge reply could not be parsed")
        return 1.0, {"confidence_score": conf[response]}

    frame = pd.DataFrame([
        {"query": f"q{i}", "expected_response": f"r{i}"} for i in range(4)
    ])
    scores, meta_scores = _experiment(judge)(frame)

    assert len(scores) == len(meta_scores) == 4
    assert math.isnan(scores[1]) and math.isnan(meta_scores[1])
    assert [meta_scores[i] for i in (0, 2, 3)] == [0.1, 0.3, 0.4]


@pytest.mark.optional
def test_failed_chunk_keeps_confidences_aligned():
    order = _ReverseFinish()

    def judge(query, context, params):
        order.wait_turn(context)
        try:
            if context == "c1":
                raise RuntimeError("judge reply could not be parsed")
            return CHUNK_SCORE[context], {
                "confidence_score": CHUNK_CONF[context]
            }
        finally:
            order.finished(context)

    scores, meta_scores = _experiment(judge)(_chunks_frame())
    order.assert_waits_completed()

    assert len(scores) == len(meta_scores) == 3
    assert [scores[0], scores[2]] == [1.0, 0.5]
    assert [meta_scores[0], meta_scores[2]] == [0.9, 0.7]
    assert math.isnan(scores[1]) and math.isnan(meta_scores[1])


@pytest.mark.optional
def test_scores_without_confidence_are_returned_alone():
    """Without any confidence the result is still a plain list of scores."""

    def judge(query, response, params):
        if response == "r1":
            raise RuntimeError("judge reply could not be parsed")
        return 0.5

    frame = pd.DataFrame([
        {"query": f"q{i}", "expected_response": f"r{i}"} for i in range(3)
    ])
    scores = _experiment(judge)(frame)

    assert isinstance(scores, list) and len(scores) == 3
    assert scores[0] == scores[2] == 0.5 and math.isnan(scores[1])


class _AttributeSpan:
    """Keeps what `set_span_attribute_safely` writes, the way a span would."""

    def __init__(self):
        self.attributes: dict = {}

    def set_attribute(self, key, value) -> None:
        self.attributes[key] = value


@pytest.mark.optional
@pytest.mark.skipif(
    not otel_utils.is_otel_tracing_enabled(), reason="OTEL tracing is off"
)
def test_otel_confidence_metric_fails_loudly(monkeypatch, caplog):
    """With confidences, `__call__` returns `(scores, meta_scores)`.

    A span cannot hold that pair as is, so the return is stored as a JSON
    string, and the metric gets that string rather than the pairs ECE expects.
    Until ECE is supported under OTEL, this must fail rather than record a
    number, and the aggregation function must never run.
    """
    from trulens.benchmark.benchmark_frameworks import (
        tru_benchmark_experiment as benchmark_experiment,
    )
    from trulens.experimental.otel_tracing.core import span as otel_span
    from trulens.feedback import computer

    monkeypatch.setattr(
        trace_api, "get_tracer_provider", trace_api.NoOpTracerProvider
    )

    calls = []

    def ece(score_confidence_pairs):
        calls.append(score_confidence_pairs)
        return 0.0

    conf = {"r0": 0.9, "r1": 0.8, "r2": 0.7, "r3": 0.6}

    def judge(query, response, params):
        return 1.0, {"confidence_score": conf[response]}

    experiment = benchmark_experiment.TruBenchmarkExperiment(
        feedback_fn=judge,
        agg_funcs=[ece],
        benchmark_params=benchmark_experiment.BenchmarkParams(),
    )
    frame = pd.DataFrame([
        {"query": f"q{i}", "expected_response": f"r{i}"} for i in range(4)
    ])
    ret = experiment(frame)
    assert ret == ([1.0] * 4, [0.9, 0.8, 0.7, 0.6])

    span = _AttributeSpan()
    otel_span.set_span_attribute_safely(
        span, semconv_trace.SpanAttributes.CALL.RETURN, ret
    )
    stored = span.attributes[semconv_trace.SpanAttributes.CALL.RETURN]
    assert isinstance(stored, str)

    root = _span_event(
        "root",
        "",
        "__call__",
        stored,
        semconv_trace.SpanAttributes.SpanType.RECORD_ROOT.value,
    )

    with pytest.raises(ValueError, match="No feedbacks were computed"):
        computer.compute_feedback_by_span_group(
            pd.DataFrame([root]), experiment.f_benchmark_metrics[0]
        )

    assert calls == []
    assert "could not convert string to float" in caplog.text

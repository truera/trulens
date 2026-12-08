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

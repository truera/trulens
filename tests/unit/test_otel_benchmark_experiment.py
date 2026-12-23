"""Test benchmark metrics in the isolated OTEL suite.

Legacy tests disable tracing during collection. The benchmark chooses its
selector when the experiment is created, after collection has finished.
"""

from __future__ import annotations

from opentelemetry import trace as trace_api
import pandas as pd
import pytest
from trulens.core.otel import utils as otel_utils
from trulens.otel.semconv import trace as semconv_trace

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

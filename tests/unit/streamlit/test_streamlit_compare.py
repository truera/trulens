"""Tests for the shared-records stats on the dashboard Compare page."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from trulens.dashboard.constants import COMPARE_PAGE_NAME
from trulens.dashboard.tabs import Compare as compare_tab


def _col_data(metrics, scores_by_version):
    """Build the Compare page `col_data` for one or more shared inputs.

    Args:
        metrics: Metric (feedback column) names.
        scores_by_version: Maps an app version to its scores, one list per
            metric in the same order as `metrics`, or one score per metric
            for a single input "q1".
    """
    col_data = {}
    for i, (version, scores) in enumerate(scores_by_version.items()):
        scores = [s if isinstance(s, list) else [s] for s in scores]
        inputs = [f"q{j + 1}" for j in range(len(scores[0]))]
        records = pd.DataFrame({
            "input": inputs,
            "record_id": [f"r{i}_{j}" for j in range(len(inputs))],
            **dict(zip(metrics, scores)),
        })
        col_data[f"app_{i}"] = {
            "records": records,
            "version": version,
            "feedback_cols": metrics,
        }
    return col_data


def _shared_records_stats(monkeypatch, metrics, scores_by_version):
    """Run `_render_shared_records` and return the row sent to the grid.

    Args:
        monkeypatch: Pytest fixture used to skip the Streamlit widgets.
        metrics: Metric (feedback column) names.
        scores_by_version: Maps an app version to its scores for one shared
            input, in the same order as `metrics`.
    """
    col_data = _col_data(metrics, scores_by_version)
    captured = {}

    def fake_grid(df, *args, **kwargs):
        captured["df"] = df

    monkeypatch.setattr(
        compare_tab, "_render_advanced_filters", lambda *a, **k: None
    )
    monkeypatch.setattr(compare_tab, "_render_grid", fake_grid)
    compare_tab._render_shared_records(col_data, metrics)

    return captured["df"].iloc[0]


def test_diff_ignores_metric_sharing_name_prefix(monkeypatch):
    metrics = [
        "groundedness_measure_with_cot_reasons",
        "groundedness_measure_with_cot_reasons_consider_answerability",
    ]
    row = _shared_records_stats(
        monkeypatch, metrics, {"v1": [0.2, 0.9], "v2": [0.8, 0.9]}
    )

    assert row[f"{metrics[0]} Diff"] == pytest.approx(0.6)
    assert row[f"{metrics[1]} Diff"] == pytest.approx(0.0)
    assert row["Mean Diff"] == pytest.approx(0.3)


def test_diff_with_underscore_version_names(monkeypatch):
    metrics = ["relevance", "relevance_with_cot_reasons"]
    row = _shared_records_stats(
        monkeypatch,
        metrics,
        {"z_v1": [1.0, 0.0], "z_v2": [0.25, 0.0]},
    )

    assert row["relevance Diff"] == pytest.approx(0.75)
    assert row["relevance_with_cot_reasons Diff"] == pytest.approx(0.0)


def test_std_dev_ignores_metric_sharing_name_prefix(monkeypatch):
    metrics = ["context_relevance", "context_relevance_with_cot_reasons"]
    row = _shared_records_stats(
        monkeypatch,
        metrics,
        {"v0": [0.5, 0.0], "v1": [0.5, 1.0], "v2": [0.5, 0.0]},
    )

    assert row["context_relevance Std Dev"] == pytest.approx(0.0)
    assert row["context_relevance_with_cot_reasons Std Dev"] == pytest.approx(
        pd.Series([0.0, 1.0, 0.0]).std()
    )


def test_unrelated_metric_names_unchanged(monkeypatch):
    metrics = ["answer_relevance", "groundedness"]
    row = _shared_records_stats(
        monkeypatch,
        metrics,
        {"v0": [0.1, 0.4], "v1": [0.3, 0.4], "v2": [0.5, 0.4]},
    )

    assert row["answer_relevance Std Dev"] == pytest.approx(0.2)
    assert row["groundedness Std Dev"] == pytest.approx(0.0)
    assert row["Mean Std Dev"] == pytest.approx(0.1)


def _shared_records_script(col_data, metrics):
    from trulens.dashboard.tabs import Compare as compare_tab

    compare_tab._render_shared_records(col_data, metrics)


def _clause_key(field):
    return f"{COMPARE_PAGE_NAME}.record_filter.clause_0.{field}"


def _run_with_one_filter_clause(col_data, metrics):
    app = AppTest.from_function(
        _shared_records_script, args=(col_data, metrics)
    )
    app.session_state[f"{COMPARE_PAGE_NAME}.record_filter.n_clauses"] = 1
    app.run()
    assert not app.exception
    return app


def test_filter_versions_exclude_metric_sharing_name_prefix():
    metrics = ["relevance", "relevance_with_cot_reasons"]
    app = _run_with_one_filter_clause(
        _col_data(
            metrics,
            {"v0": [0.1, 0.5], "v1": [0.2, 0.5], "v2": [0.3, 0.5]},
        ),
        metrics,
    )

    assert app.selectbox(key=_clause_key("sort_by")).value == "relevance"
    assert app.selectbox(key=_clause_key("app1")).options == [
        "v0",
        "v1",
        "v2",
    ]
    assert app.selectbox(key=_clause_key("app2")).options == [
        "v0",
        "v1",
        "v2",
    ]


def test_filter_with_two_versions_compares_own_metric():
    metrics = ["relevance", "relevance_with_cot_reasons"]
    app = _run_with_one_filter_clause(
        _col_data(
            metrics,
            {
                "v1": [[0.9, 0.1], [0.0, 0.0]],
                "v2": [[0.2, 0.8], [1.0, 1.0]],
            },
        ),
        metrics,
    )

    # Two versions: no version pickers, the pair is fixed.
    assert not [box for box in app.selectbox if box.key == _clause_key("app1")]
    app.selectbox(key=_clause_key("operator")).set_value(">")
    apply = [b for b in app.button if b.label == "Apply Filter"]
    apply[0].click().run()
    assert not app.exception

    result = app.session_state[f"{COMPARE_PAGE_NAME}.record_filter.result"]
    # relevance_v1 > relevance_v2 holds only for q1.
    assert list(result.index) == ["q1"]


def test_filter_keeps_sorted_version_order():
    metrics = ["answer_relevance"]
    # Versions selected as v2, v1; the filter still reads v1 then v2.
    app = _run_with_one_filter_clause(
        _col_data(metrics, {"v2": [[0.2, 0.8]], "v1": [[0.9, 0.1]]}),
        metrics,
    )

    app.selectbox(key=_clause_key("operator")).set_value(">")
    apply = [b for b in app.button if b.label == "Apply Filter"]
    apply[0].click().run()
    assert not app.exception

    result = app.session_state[f"{COMPARE_PAGE_NAME}.record_filter.result"]
    # answer_relevance_v1 > answer_relevance_v2 holds only for q1.
    assert list(result.index) == ["q1"]


@pytest.mark.parametrize(
    "v1, v2",
    [
        ("v1's build", "v2"),
        ("v1", "v2's build"),
        ("v1]", "v[2"),
        ("v 1", "v 2"),
    ],
)
def test_filter_works_with_quotes_and_brackets_in_version_names(v1, v2):
    metrics = ["relevance"]
    app = _run_with_one_filter_clause(
        _col_data(metrics, {v1: [[0.9, 0.1]], v2: [[0.2, 0.8]]}),
        metrics,
    )

    app.selectbox(key=_clause_key("operator")).set_value(">")
    apply = [b for b in app.button if b.label == "Apply Filter"]
    apply[0].click().run()
    assert not app.exception

    result = app.session_state[f"{COMPARE_PAGE_NAME}.record_filter.result"]
    # The first version beats the second only for q1.
    assert list(result.index) == ["q1"]


@pytest.mark.parametrize(
    "op, expected",
    [
        (">", ["q2"]),
        ("<", ["q1"]),
        ("==", ["q3"]),
        ("!=", ["q1", "q2"]),
        (">=", ["q2", "q3"]),
        ("<=", ["q1", "q3"]),
    ],
)
def test_filter_mask_compares_against_value_and_version(op, expected):
    df = pd.DataFrame(
        {
            "relevance_v1's": [0.1, 0.9, 0.5],
            "relevance_v2": [0.5, 0.5, 0.5],
        },
        index=["q1", "q2", "q3"],
    )

    by_value = compare_tab._filter_mask(df, "relevance", op, "v1's", value=0.5)
    by_version = compare_tab._filter_mask(
        df, "relevance", op, "v1's", app2="v2"
    )

    assert list(df[by_value].index) == expected
    assert list(df[by_version].index) == expected

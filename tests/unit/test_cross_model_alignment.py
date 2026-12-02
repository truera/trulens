"""Unit tests for cross-model alignment. No model or API key needed."""

import pytest

cross_model_alignment = pytest.importorskip(
    "trulens.benchmark.cross_model_alignment"
)
CrossModelAlignment = cross_model_alignment.CrossModelAlignment
CrossModelAlignmentReport = cross_model_alignment.CrossModelAlignmentReport


def test_identical_judges_are_interchangeable():
    scores = [0.1, 0.4, 0.6, 0.9, 0.3]
    report = CrossModelAlignmentReport(["a", "b"], [scores, scores])
    assert report.spearman[0, 1] == pytest.approx(1.0)
    assert any("interchangeable" in r for r in report.recommendations())


def test_diagonal_spearman_is_one():
    report = CrossModelAlignmentReport(
        ["a", "b"], [[0.1, 0.5, 0.9], [0.2, 0.4, 0.8]]
    )
    assert report.spearman[0, 0] == pytest.approx(1.0)
    assert report.spearman[1, 1] == pytest.approx(1.0)


def test_bias_detects_consistent_offset():
    high = [0.3, 0.5, 0.7]
    low = [0.1, 0.3, 0.5]
    report = CrossModelAlignmentReport(["high", "low"], [high, low])
    assert report.bias[0, 1] == pytest.approx(0.2, abs=1e-6)


def test_mean_abs_diff():
    report = CrossModelAlignmentReport(["a", "b"], [[0.0, 1.0], [1.0, 0.0]])
    assert report.mean_abs_diff[0, 1] == pytest.approx(1.0)


def test_outlier_detected():
    a = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    b = [0.12, 0.22, 0.32, 0.42, 0.52, 0.62]
    c = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
    d = [0.50, 0.10, 0.60, 0.20, 0.40, 0.30]  # uncorrelated with a/b/c
    report = CrossModelAlignmentReport(["a", "b", "c", "d"], [a, b, c, d])
    recs = report.recommendations()
    assert any("d is an outlier" in r for r in recs)
    assert not any("a is an outlier" in r for r in recs)


def test_ground_truth_metrics():
    perfect = [0.2, 0.5, 0.8]
    flat = [0.5, 0.5, 0.5]
    report = CrossModelAlignmentReport(
        ["perfect", "flat"], [perfect, flat], expected=[0.2, 0.5, 0.8]
    )
    gt = report.ground_truth_metrics()
    assert gt["perfect"]["mae"] == pytest.approx(0.0)
    assert gt["perfect"]["spearman"] == pytest.approx(1.0)
    assert gt["flat"]["mae"] > 0.0


# --- unparsable judge replies ----------------------------------------------

UNPARSABLE = -1.0


def test_unparsable_replies_are_counted_per_judge():
    report = CrossModelAlignmentReport(
        ["a", "b"],
        [[0.2, UNPARSABLE, 0.8, 0.5], [0.2, 0.9, 0.8, 0.5]],
        expected=[0.0, 1.0, 1.0, 0.5],
    )

    assert report.unparsable == {"a": 1, "b": 0}
    assert report.rows_dropped == 1
    gt = report.ground_truth_metrics()
    assert gt["a"]["unparsable"] == 1
    assert gt["b"]["unparsable"] == 0


def test_a_clean_judge_is_told_apart_from_one_that_dropped_rows():
    clean = [0.2, 0.9, 0.8, 0.5]
    with_failure = [0.2, UNPARSABLE, 0.8, 0.5]
    report = CrossModelAlignmentReport(
        ["clean", "flaky"], [clean, with_failure], expected=[0.2, 0.9, 0.8, 0.5]
    )

    gt = report.ground_truth_metrics()

    # Both are graded on the three rows they both answered, and the count is
    # what shows that the flaky judge skipped one.
    assert gt["flaky"]["mae"] == pytest.approx(0.0)
    assert gt["clean"]["unparsable"] == 0
    assert gt["flaky"]["unparsable"] == 1


def test_every_number_uses_the_same_rows():
    # The sentinel used to count as a real score in Spearman and Kendall while
    # mae left the row out, so one report mixed two sets of rows.
    a = [0.1, UNPARSABLE, 0.5, 0.9]
    b = [0.2, 0.3, 0.6, 0.8]
    report = CrossModelAlignmentReport(
        ["a", "b"], [a, b], expected=[0.1, 0.4, 0.5, 0.9]
    )

    gt = report.ground_truth_metrics()["a"]

    assert gt["spearman"] == pytest.approx(1.0)
    assert gt["kendall"] == pytest.approx(1.0)
    assert report.spearman[0, 1] == pytest.approx(1.0)
    assert report.mean_abs_diff[0, 1] == pytest.approx(0.1)


def test_the_report_says_when_rows_were_left_out():
    report = CrossModelAlignmentReport(
        ["a", "b"], [[0.2, UNPARSABLE, 0.8], [0.2, 0.9, UNPARSABLE]]
    )

    first = report.recommendations()[0]

    assert "2 row(s) were left out" in first
    assert "a: 1" in first and "b: 1" in first


def test_nothing_is_said_when_no_reply_failed():
    report = CrossModelAlignmentReport(["a", "b"], [[0.1, 0.5], [0.2, 0.6]])

    assert report.unparsable == {"a": 0, "b": 0}
    assert report.rows_dropped == 0
    assert not any("left out" in r for r in report.recommendations())


def test_when_every_row_is_dropped_the_numbers_are_nan_and_the_counts_remain():
    report = CrossModelAlignmentReport(
        ["a", "b"],
        [[UNPARSABLE, UNPARSABLE], [0.5, UNPARSABLE]],
        expected=[0.2, 0.8],
    )

    gt = report.ground_truth_metrics()

    assert report.rows_dropped == 2
    assert gt["a"]["unparsable"] == 2
    assert gt["b"]["unparsable"] == 1
    assert gt["a"]["mae"] != gt["a"]["mae"]  # NaN


def test_print_matrix_shows_the_unparsable_column(capsys):
    report = CrossModelAlignmentReport(
        ["a", "b"],
        [[0.2, UNPARSABLE, 0.8], [0.2, 0.9, 0.8]],
        expected=[0.0, 1.0, 1.0],
    )

    report.print_matrix()

    out = capsys.readouterr().out
    assert "unparsable" in out
    assert "left out" in out


class _FakeProvider:
    def __init__(self, scores):
        self._scores = iter(scores)

    def relevance(self, query, response):
        return next(self._scores)


def test_run_with_fake_providers():
    golden = [
        {"query": "q1", "expected_response": "r1", "expected_score": 0.2},
        {"query": "q2", "expected_response": "r2", "expected_score": 0.8},
    ]
    judges = [
        {"provider": _FakeProvider([0.25, 0.75]), "name": "a"},
        {"provider": _FakeProvider([0.3, 0.7]), "name": "b"},
    ]
    report = CrossModelAlignment(judges, "relevance", golden).run()
    assert report.n == 2
    assert report.scores[0].tolist() == [0.25, 0.75]
    assert report.expected is not None


def test_requires_at_least_two_judges():
    with pytest.raises(ValueError):
        CrossModelAlignment(
            [{"provider": object(), "name": "a"}], "relevance", []
        )


def test_run_raises_when_all_rows_fail():
    class _Boom:
        def relevance(self, query, response):
            raise RuntimeError("judge down")

    golden = [{"query": "q", "expected_response": "r"}]
    judges = [
        {"provider": _Boom(), "name": "a"},
        {"provider": _Boom(), "name": "b"},
    ]
    with pytest.raises(ValueError):
        CrossModelAlignment(judges, "relevance", golden).run()

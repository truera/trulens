"""Unit tests for trulens.feedback.jury.Jury."""

from __future__ import annotations

import inspect
import itertools
import math
import statistics
import threading
from typing import ClassVar
import unittest
from unittest.mock import MagicMock

from trulens.feedback import llm_provider
from trulens.feedback.generated import ParseError
from trulens.feedback.jury import Jury
from trulens.feedback.llm_provider import UNPARSABLE_SCORE

# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


def _make_provider(model_engine: str, score: float):
    """Create a mock provider whose relevance() returns *score*."""
    provider = MagicMock()
    provider.model_engine = model_engine
    provider.relevance.side_effect = lambda prompt, response, **kw: score
    return provider


def _make_failing_provider(model_engine: str):
    """Create a mock provider whose relevance() always raises."""
    provider = MagicMock()
    provider.model_engine = model_engine
    provider.relevance.side_effect = RuntimeError("LLM unavailable")
    return provider


def _make_unparsable_provider(model_engine: str):
    """Mock provider whose judge reply carried no parseable score.

    A judge that answers without a score does not raise:
    ``llm_provider.generate_score_and_reasons`` reports the failure with the
    ``UNPARSABLE_SCORE`` sentinel, so the juror returns a value like any
    working one.
    """
    return _make_provider(model_engine, UNPARSABLE_SCORE)


def _make_cot_provider(model_engine: str, score: float, reason: str):
    """Create a mock provider whose relevance() returns (score, {"reason": reason})."""
    provider = MagicMock()
    provider.model_engine = model_engine
    provider.relevance.side_effect = lambda prompt, response, **kw: (
        score,
        {"reason": reason},
    )
    return provider


# ---------------------------------------------------------------------------
# Real-provider shim — the sentinel is a state the providers themselves
# produce, so these tests reach it through an actual judge reply instead of a
# hand-written return value. Same transport-boundary mock as
# tests/unit/test_score_range_validation.py and
# tests/unit/test_groundedness_score_aggregation.py.
# ---------------------------------------------------------------------------

# Parsed by the real text parser into the top of the 0-10 scale.
_TOP_OF_SCALE_REPLY = (
    "Criteria: relevant\nSupporting Evidence: answers it\nScore: 10"
)

# States evidence but never a score, so generate_score_and_reasons raises
# ParseError instead of inventing a rating.
_UNPARSABLE_REPLY = (
    "Criteria: relevant\nSupporting Evidence: cut off before the score"
)


class _MockEndpoint:
    def run_in_pace(self, func, *args, **kwargs):
        return func(*args, **kwargs)


class _CannedReplyProvider(llm_provider.LLMProvider):
    """A real judge with a fixed reply, run through the real parsers."""

    model_config: ClassVar[dict[str, str]] = {"extra": "allow"}

    def __init__(self, reply: str, model_engine: str = "mock-model"):
        super().__init__(endpoint=None, model_engine=model_engine)
        object.__setattr__(self, "endpoint", _MockEndpoint())
        object.__setattr__(self, "_reply", reply)

    def _is_reasoning_model(self) -> bool:
        return False

    def _create_chat_completion(
        self,
        prompt: str | None = None,
        messages: list | None = None,
        response_format=None,
        **kwargs,
    ):
        return self._reply


# ---------------------------------------------------------------------------
# Signature shim — gives mock providers a realistic relevance signature so
# inspect.signature works the same as on a real LLMProvider.
# ---------------------------------------------------------------------------


def _mock_relevance(prompt: str, response: str) -> float: ...


def _mock_relevance_with_kwargs(
    prompt: str, response: str, **kwargs
) -> float: ...


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestJuryAggregation(unittest.TestCase):
    def _jury(self, scores, aggregation="mean", **kw):
        providers = [_make_provider(f"m{i}", s) for i, s in enumerate(scores)]
        for p in providers:
            p.relevance.__func__ = _mock_relevance
            p.relevance.__self__ = p
        j = Jury(providers, method="relevance", aggregation=aggregation, **kw)
        j.__signature__ = inspect.signature(_mock_relevance)
        return j

    def _call(self, jury) -> float:
        score, _ = jury(prompt="What is TruLens?", response="An eval library.")
        return score

    def test_mean(self):
        j = self._jury([0.6, 0.8, 1.0], "mean")
        self.assertAlmostEqual(self._call(j), statistics.mean([0.6, 0.8, 1.0]))

    def test_median(self):
        j = self._jury([0.2, 0.9, 0.5], "median")
        self.assertAlmostEqual(
            self._call(j), statistics.median([0.2, 0.9, 0.5])
        )

    def test_trimmed_mean(self):
        j = self._jury([0.1, 0.5, 0.9], "trimmed_mean")
        self.assertAlmostEqual(self._call(j), 0.5)

    def test_trimmed_mean_fewer_than_three_falls_back_to_mean(self):
        j = self._jury([0.4, 0.8], "trimmed_mean")
        self.assertAlmostEqual(self._call(j), statistics.mean([0.4, 0.8]))

    def test_majority_vote_positive(self):
        # 3 above threshold, 1 below → majority positive → 1.0
        j = self._jury([0.6, 0.7, 0.8, 0.3], "majority_vote", threshold=0.5)
        self.assertAlmostEqual(self._call(j), 1.0)

    def test_majority_vote_negative(self):
        # 1 above threshold, 2 below → not majority → 0.0
        j = self._jury([0.8, 0.2, 0.3], "majority_vote", threshold=0.5)
        self.assertAlmostEqual(self._call(j), 0.0)

    def test_majority_vote_tie_falls_back_to_median(self):
        # Exact tie: 1 above, 1 below → falls back to median
        j = self._jury([0.8, 0.2], "majority_vote", threshold=0.5)
        self.assertAlmostEqual(self._call(j), statistics.median([0.8, 0.2]))

    def test_weighted_mean(self):
        j = self._jury(
            [1.0, 0.0, 0.5],
            "weighted_mean",
            weights=[0.5, 0.3, 0.2],
        )
        expected = 1.0 * 0.5 + 0.0 * 0.3 + 0.5 * 0.2
        self.assertAlmostEqual(self._call(j), expected)

    def test_custom_aggregation_callable(self):
        j = self._jury([0.3, 0.7], aggregation=lambda scores: max(scores))
        self.assertAlmostEqual(self._call(j), 0.7)


class TestJuryConstruction(unittest.TestCase):
    def _provider(self, name="gpt-4o", score=0.5):
        p = _make_provider(name, score)
        p.relevance.__signature__ = inspect.signature(_mock_relevance)
        return p

    def test_empty_jurors_raises(self):
        with self.assertRaises(ValueError):
            Jury([], method="relevance")

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            Jury([self._provider()], method="relevance", aggregation="harmonic")

    def test_weighted_mean_without_weights_raises(self):
        with self.assertRaises(ValueError):
            Jury(
                [self._provider()],
                method="relevance",
                aggregation="weighted_mean",
            )

    def test_weighted_mean_wrong_length_raises(self):
        with self.assertRaises(ValueError):
            Jury(
                [self._provider(), self._provider()],
                method="relevance",
                aggregation="weighted_mean",
                weights=[0.5],
            )

    def test_missing_method_on_first_juror_raises(self):
        p = MagicMock(spec=[])  # no attributes
        with self.assertRaises(AttributeError):
            Jury([p], method="relevance")

    def test_missing_method_on_later_juror_raises(self):
        good = self._provider()
        bad = MagicMock(spec=[])  # no attributes
        with self.assertRaises(AttributeError):
            Jury([good, bad], method="relevance")

    def test_signature_matches_underlying_method(self):
        p = self._provider()
        p.relevance.__signature__ = inspect.signature(_mock_relevance)
        j = Jury([p], method="relevance")
        sig = inspect.signature(j)
        self.assertIn("prompt", sig.parameters)
        self.assertIn("response", sig.parameters)

    def test_dunder_name_set(self):
        p = self._provider()
        j = Jury([p], method="relevance")
        self.assertEqual(j.__name__, "jury_relevance")


class TestJuryErrorHandling(unittest.TestCase):
    def _sig(self, provider):
        provider.relevance.__signature__ = inspect.signature(_mock_relevance)
        return provider

    def test_one_juror_fails_aggregates_rest(self):
        good = self._sig(_make_provider("good", 0.8))
        bad = self._sig(_make_failing_provider("bad"))
        j = Jury([good, bad], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        score, _ = j(prompt="x", response="y")
        self.assertAlmostEqual(score, 0.8)

    def test_all_jurors_fail_raises(self):
        p1 = self._sig(_make_failing_provider("a"))
        p2 = self._sig(_make_failing_provider("b"))
        j = Jury([p1, p2], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        with self.assertRaises(RuntimeError):
            j(prompt="x", response="y")

    def test_weighted_mean_partial_failure_redistributes_weight(self):
        # juror[0]=1.0 weight=0.3, juror[1] fails weight=0.7
        # surviving total=0.3, result = 1.0 * 0.3 / 0.3 = 1.0
        good = self._sig(_make_provider("good", 1.0))
        bad = self._sig(_make_failing_provider("bad"))
        j = Jury(
            [good, bad],
            method="relevance",
            aggregation="weighted_mean",
            weights=[0.3, 0.7],
        )
        j.__signature__ = inspect.signature(_mock_relevance)
        score, _ = j(prompt="x", response="y")
        self.assertAlmostEqual(score, 1.0)

    def test_zero_total_weight_after_failures_raises(self):
        good = self._sig(_make_provider("good", 0.8))
        j = Jury(
            [good],
            method="relevance",
            aggregation="weighted_mean",
            weights=[0.0],
        )
        j.__signature__ = inspect.signature(_mock_relevance)
        with self.assertRaises(ValueError):
            j(prompt="x", response="y")


class TestJuryUnparsableScoreSentinel(unittest.TestCase):
    """A juror whose judge reply parsed to nothing did not produce a score.

    A custom juror may report that with the ``UNPARSABLE_SCORE`` sentinel
    (-1.0) instead of raising (the built-in providers raise ``ParseError``),
    so the jury has to discard it the same way it discards a juror that
    raised: see the ``weights`` note in the ``Jury``
    docstring and "tolerates individual failures" in
    docs/component_guides/evaluation/llm_judge_alignment.md.
    """

    def _sig(self, provider):
        provider.relevance.__signature__ = inspect.signature(_mock_relevance)
        return provider

    def _call(self, jury) -> float:
        score, _ = jury(prompt="x", response="y")
        return score

    def _real_jury(self, replies: list[str], aggregation="mean"):
        jurors = [
            _CannedReplyProvider(reply, model_engine=f"judge-{i}")
            for i, reply in enumerate(replies)
        ]
        return jurors, Jury(
            jurors,
            method="relevance_with_cot_reasons",
            aggregation=aggregation,
        )

    def _evaluate(self, jury) -> tuple[float, dict]:
        return jury(
            prompt="What is TruLens?",
            response="An evaluation library.",
            min_score_val=0,
            max_score_val=10,
        )

    def test_sentinel_dropped_from_mean(self):
        jurors = [
            self._sig(_make_provider("m0", 1.0)),
            self._sig(_make_provider("m1", 1.0)),
            self._sig(_make_unparsable_provider("m2")),
        ]
        j = Jury(jurors, method="relevance", aggregation="mean")
        j.__signature__ = inspect.signature(_mock_relevance)
        # Aggregate the two graded jurors; the failure is not a dissent.
        self.assertAlmostEqual(self._call(j), 1.0)

    def test_sentinel_weight_redistributed_in_weighted_mean(self):
        # juror[2] fails with weight 0.5, so surviving weights 0.2/0.3 are
        # renormalised: (1.0*0.2 + 0.5*0.3) / 0.5 == 0.7
        jurors = [
            self._sig(_make_provider("m0", 1.0)),
            self._sig(_make_provider("m1", 0.5)),
            self._sig(_make_unparsable_provider("m2")),
        ]
        j = Jury(
            jurors,
            method="relevance",
            aggregation="weighted_mean",
            weights=[0.2, 0.3, 0.5],
        )
        j.__signature__ = inspect.signature(_mock_relevance)
        self.assertAlmostEqual(self._call(j), 0.7)

    def test_sentinel_dropped_from_majority_vote(self):
        # Only one juror graded; it voted positive, so the panel did too.
        jurors = [
            self._sig(_make_provider("m0", 0.6)),
            self._sig(_make_unparsable_provider("m1")),
            self._sig(_make_unparsable_provider("m2")),
        ]
        j = Jury(jurors, method="relevance", aggregation="majority_vote")
        j.__signature__ = inspect.signature(_mock_relevance)
        self.assertAlmostEqual(self._call(j), 1.0)

    def test_sentinel_carried_in_cot_tuple_is_dropped(self):
        # *_with_cot_reasons methods report the sentinel as (score, meta).
        jurors = [
            self._sig(_make_cot_provider("m0", 0.8, "Supporting Evidence: ok")),
            self._sig(_make_cot_provider("m1", 0.8, "Supporting Evidence: ok")),
            self._sig(_make_cot_provider("m2", UNPARSABLE_SCORE, "no score")),
        ]
        j = Jury(jurors, method="relevance", aggregation="mean")
        j.__signature__ = inspect.signature(_mock_relevance)
        self.assertAlmostEqual(self._call(j), 0.8)

    def test_sentinel_juror_is_reported_as_warning(self):
        jurors = [
            self._sig(_make_provider("graded", 0.8)),
            self._sig(_make_unparsable_provider("ungraded")),
        ]
        j = Jury(jurors, method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        with self.assertLogs("trulens.feedback.jury", level="WARNING") as logs:
            self.assertAlmostEqual(self._call(j), 0.8)
        self.assertTrue(
            any("ungraded" in msg for msg in logs.output),
            msg=logs.output,
        )

    def test_all_jurors_sentinel_raises_like_all_failures(self):
        # Matches test_all_jurors_fail_raises: no graded vote is a jury error,
        # not a -1.0 verdict.
        jurors = [
            self._sig(_make_unparsable_provider("m0")),
            self._sig(_make_unparsable_provider("m1")),
        ]
        j = Jury(jurors, method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        with self.assertRaises(RuntimeError):
            j(prompt="x", response="y")

    def test_raising_juror_still_dropped_next_to_sentinel(self):
        # Control: a juror that raises keeps its existing handling.
        jurors = [
            self._sig(_make_provider("graded", 0.8)),
            self._sig(_make_failing_provider("crashed")),
            self._sig(_make_unparsable_provider("ungraded")),
        ]
        j = Jury(jurors, method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        self.assertAlmostEqual(self._call(j), 0.8)

    def test_bottom_of_scale_is_not_a_failure(self):
        # 0.0 is a real verdict; only the sentinel value means "no score".
        jurors = [
            self._sig(_make_provider("m0", 0.0)),
            self._sig(_make_provider("m1", 1.0)),
        ]
        j = Jury(jurors, method="relevance", aggregation="mean")
        j.__signature__ = inspect.signature(_mock_relevance)
        self.assertAlmostEqual(self._call(j), 0.5)

    def test_real_judge_without_a_score_raises_parse_error(self):
        """Precondition for the two tests below: an unparsable reply comes out
        of the provider as a ParseError, which the jury treats as a failed
        juror."""
        jurors, _ = self._real_jury([_UNPARSABLE_REPLY])
        with self.assertRaises(ParseError):
            jurors[0].relevance_with_cot_reasons(
                prompt="What is TruLens?",
                response="An evaluation library.",
                min_score_val=0,
                max_score_val=10,
            )

    def test_real_jury_drops_the_unscored_judge(self):
        _, j = self._real_jury([
            _TOP_OF_SCALE_REPLY,
            _TOP_OF_SCALE_REPLY,
            _UNPARSABLE_REPLY,
        ])
        score, meta = self._evaluate(j)
        # Two judges graded at the top of the scale; the third one failed to
        # grade, which is not a dissenting 0.
        self.assertAlmostEqual(score, 1.0)
        self.assertNotIn("judge-2", meta["reason"])

    def test_real_jury_with_no_graded_judge_raises(self):
        _, j = self._real_jury([_UNPARSABLE_REPLY, _UNPARSABLE_REPLY])
        with self.assertRaises(RuntimeError):
            self._evaluate(j)


class TestJuryNonFiniteScore(unittest.TestCase):
    """A juror that returns NaN or an infinity did not produce a score.

    The built-in LLM providers never return one (``_validate_score_range``
    rejects it), but a custom juror or a non-LLM method can. The
    guardrails already reject a non-finite score as a failed evaluation, and
    the jury drops it the same way it drops the ``UNPARSABLE_SCORE`` sentinel.
    Kept, it reached ``statistics.pstdev`` in the reliability summary, which
    raised (AttributeError, ValueError or OverflowError, depending on the
    Python version) and failed the whole jury.
    """

    def _jury(self, scores, aggregation="mean"):
        jurors = [_make_provider(f"m{i}", s) for i, s in enumerate(scores)]
        for juror in jurors:
            juror.relevance.__signature__ = inspect.signature(_mock_relevance)
        j = Jury(jurors, method="relevance", aggregation=aggregation)
        j.__signature__ = inspect.signature(_mock_relevance)
        return j

    def _evaluate(self, jury) -> tuple[float, dict]:
        return jury(prompt="x", response="y")

    def test_nan_juror_does_not_vote_in_majority_vote(self):
        # Two jurors graded and both passed. The NaN jurors must not count as
        # failing votes, which would outvote them.
        score, meta = self._evaluate(
            self._jury(
                [1.0, 1.0, math.nan, math.nan, math.nan], "majority_vote"
            )
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(meta["reliability.n_scores"], 2)
        self.assertEqual(meta["reliability.scores"], [1.0, 1.0])

    def test_nan_juror_is_left_out_of_mean(self):
        score, meta = self._evaluate(self._jury([0.8, math.nan]))
        self.assertAlmostEqual(score, 0.8)
        self.assertEqual(meta["reliability.score_std"], 0.0)

    def test_median_does_not_depend_on_juror_order(self):
        # statistics.median sorts its input and NaN breaks the sort: on its
        # own it returns nan, 0.1 or 0.9 for these scores depending on order.
        for scores in itertools.permutations([0.9, math.nan, 0.1]):
            with self.subTest(scores=scores):
                score, _ = self._evaluate(self._jury(list(scores), "median"))
                self.assertAlmostEqual(score, 0.5)

    def test_infinite_juror_is_left_out(self):
        for bad in (math.inf, -math.inf):
            with self.subTest(bad=bad):
                score, _ = self._evaluate(self._jury([0.4, bad]))
                self.assertAlmostEqual(score, 0.4)

    def test_nan_carried_in_cot_tuple_is_dropped(self):
        jurors = [
            _make_cot_provider("m0", 0.6, "Supporting Evidence: ok"),
            _make_cot_provider("m1", math.nan, "empty statement"),
        ]
        for juror in jurors:
            juror.relevance.__signature__ = inspect.signature(_mock_relevance)
        j = Jury(jurors, method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        with self.assertLogs("trulens.feedback.jury", level="WARNING") as logs:
            score, meta = self._evaluate(j)
        self.assertAlmostEqual(score, 0.6)
        self.assertNotIn("m1", meta["reason"])
        self.assertTrue(any("m1" in msg for msg in logs.output), logs.output)

    def test_all_jurors_non_finite_raises(self):
        with self.assertRaises(RuntimeError):
            self._evaluate(self._jury([math.nan, math.inf]))

    def test_finite_scores_outside_the_unit_range_still_vote(self):
        # Control: only non-finite values are dropped. A bottom-of-scale 0.0
        # and a negative score that is not the sentinel are real verdicts.
        score, meta = self._evaluate(self._jury([0.0, -0.5, 1.0]))
        self.assertAlmostEqual(score, 0.5 / 3)
        self.assertEqual(meta["reliability.n_scores"], 3)


class TestJuryReturnFormat(unittest.TestCase):
    """Jury always returns (float, {"reason": ...}) — the _with_cot_reasons convention."""

    def _provider_with_sig(self, name, score):
        p = _make_provider(name, score)
        p.relevance.__signature__ = inspect.signature(_mock_relevance)
        return p

    def test_always_returns_tuple(self):
        p = self._provider_with_sig("gpt-4o", 0.75)
        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        result = j(prompt="x", response="y")
        self.assertIsInstance(result, tuple)
        score, meta = result
        self.assertIsInstance(score, float)
        self.assertIsInstance(meta, dict)
        self.assertIn("reason", meta)

    def test_reason_contains_aggregation_header(self):
        p = self._provider_with_sig("gpt-4o", 0.8)
        j = Jury([p], method="relevance", aggregation="mean")
        j.__signature__ = inspect.signature(_mock_relevance)
        _, meta = j(prompt="x", response="y")
        self.assertIn("Aggregation: mean", meta["reason"])

    def test_reason_contains_per_juror_scores(self):
        p1 = self._provider_with_sig("gpt-4o-mini", 0.6)
        p2 = self._provider_with_sig("claude-haiku", 0.9)
        j = Jury([p1, p2], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        _, meta = j(prompt="x", response="y")
        self.assertIn("gpt-4o-mini", meta["reason"])
        self.assertIn("claude-haiku", meta["reason"])
        self.assertIn("0.600", meta["reason"])
        self.assertIn("0.900", meta["reason"])

    def test_juror_cot_reason_passthrough(self):
        # When jurors return (score, {"reason": "..."}) the explanation
        # should appear indented in the aggregated reason string.
        p = _make_cot_provider(
            "gpt-4o", 0.8, "Supporting Evidence: directly answers"
        )
        p.relevance.__signature__ = inspect.signature(_mock_relevance)
        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        _, meta = j(prompt="x", response="y")
        self.assertIn("Supporting Evidence: directly answers", meta["reason"])

    def test_plain_float_juror_has_no_reason_lines(self):
        # Float-returning jurors produce no CoT lines — only the score line.
        p = self._provider_with_sig("gpt-4o", 0.7)
        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        _, meta = j(prompt="x", response="y")
        lines = meta["reason"].splitlines()
        # Header + reliability line + one juror score line, no indented
        # reason lines
        self.assertEqual(len(lines), 3)

    def test_tuple_result_score_extracted_correctly(self):
        p = _make_cot_provider("gpt-4o", 0.7, "ok")
        p.relevance.__signature__ = inspect.signature(_mock_relevance)
        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        score, _ = j(prompt="x", response="y")
        self.assertAlmostEqual(score, 0.7)

    def test_accepts_positional_arguments_matching_provider_signature(self):
        p = self._provider_with_sig("gpt-4o", 0.75)
        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)

        score, _ = j("What is TruLens?", "An eval library.")

        self.assertAlmostEqual(score, 0.75)
        p.relevance.assert_called_once_with(
            "What is TruLens?", "An eval library."
        )

    def test_preserves_extra_keyword_arguments(self):
        p = _make_provider("gpt-4o", 0.8)
        p.relevance.__signature__ = inspect.signature(
            _mock_relevance_with_kwargs
        )
        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance_with_kwargs)

        score, _ = j("x", "y", custom_instructions="be strict")

        self.assertAlmostEqual(score, 0.8)
        p.relevance.assert_called_once_with(
            "x",
            "y",
            custom_instructions="be strict",
        )

    def test_each_juror_receives_independent_kwargs(self):
        class MutatingKwargsJury(Jury):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.seen_custom_instructions = []

            def _call_juror(self, juror, args, kwargs):
                self.seen_custom_instructions.append(
                    kwargs.get("custom_instructions")
                )
                kwargs.pop("custom_instructions", None)
                return super()._call_juror(juror, args, kwargs)

        p1 = _make_provider("gpt-4o-mini", 0.6)
        p1.relevance.__signature__ = inspect.signature(
            _mock_relevance_with_kwargs
        )
        p2 = _make_provider("claude-haiku", 0.8)
        p2.relevance.__signature__ = inspect.signature(
            _mock_relevance_with_kwargs
        )
        j = MutatingKwargsJury(
            [p1, p2],
            method="relevance",
            max_workers=1,
        )
        j.__signature__ = inspect.signature(_mock_relevance_with_kwargs)

        score, _ = j("x", "y", custom_instructions="be strict")

        self.assertAlmostEqual(score, 0.7)
        self.assertEqual(
            j.seen_custom_instructions,
            ["be strict", "be strict"],
        )


class TestJuryMetricIntegration(unittest.TestCase):
    """Verify Jury integrates with Metric without changes to Metric."""

    def test_metric_accepts_jury_as_implementation(self):
        from trulens.core import Metric

        p1 = _make_provider("gpt-4o-mini", 0.8)
        p1.relevance.__signature__ = inspect.signature(_mock_relevance)
        p2 = _make_provider("claude-haiku", 0.6)
        p2.relevance.__signature__ = inspect.signature(_mock_relevance)

        j = Jury([p1, p2], method="relevance", aggregation="mean")
        j.__signature__ = inspect.signature(_mock_relevance)

        m = Metric(implementation=j, name="Test Jury").on_input().on_output()
        self.assertIsNotNone(m)
        self.assertEqual(m.supplied_name, "Test Jury")

    def test_metric_selector_validation_passes(self):
        from trulens.core import Metric

        p = _make_provider("gpt-4o", 0.9)
        p.relevance.__signature__ = inspect.signature(_mock_relevance)

        j = Jury([p], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)

        m = Metric(implementation=j).on_input().on_output()
        self.assertIn("prompt", m.selectors)
        self.assertIn("response", m.selectors)

    def test_metric_temperature_reaches_kwargs_only_judge(self):
        # The judge takes temperature only through **kwargs, so the Metric
        # must still forward it to every trial and the jury must record it.
        from trulens.core import Metric

        p = _make_sequence_provider("gpt-4o-mini", [0.8])
        p.relevance.__signature__ = inspect.signature(
            _mock_relevance_with_kwargs
        )
        j = Jury.repeated(p, method="relevance", n_trials=3)

        m = Metric(implementation=j, name="Repeated", temperature=0.7)
        _, meta = m(prompt="x", response="y")
        self.assertEqual(meta["reliability.temperature"], 0.7)
        self.assertEqual(p.relevance.call_count, 3)
        for call in p.relevance.call_args_list:
            self.assertEqual(call.kwargs.get("temperature"), 0.7)


class TestJuryDuplicateNames(unittest.TestCase):
    def test_duplicate_model_engine_names_disambiguated(self):
        p1 = _make_provider("gpt-4o-mini", 0.7)
        p1.relevance.__signature__ = inspect.signature(_mock_relevance)
        p2 = _make_provider("gpt-4o-mini", 0.9)
        p2.relevance.__signature__ = inspect.signature(_mock_relevance)
        j = Jury([p1, p2], method="relevance")
        j.__signature__ = inspect.signature(_mock_relevance)
        _, meta = j(prompt="x", response="y")
        self.assertIn("gpt-4o-mini[0]", meta["reason"])
        self.assertIn("gpt-4o-mini[1]", meta["reason"])


def _make_sequence_provider(model_engine: str, scores: list[float]):
    """Mock provider whose relevance() returns *scores* in turn.

    Trials run in parallel threads, so the counter is lock-guarded. Which
    trial gets which score is not fixed, but the set of scores is, and the
    reliability summary depends only on that set.
    """
    provider = MagicMock()
    provider.model_engine = model_engine
    lock = threading.Lock()
    calls = itertools.count()

    def _relevance(prompt, response, **kw):
        with lock:
            i = next(calls)
        return scores[i % len(scores)]

    provider.relevance.side_effect = _relevance
    provider.relevance.__signature__ = inspect.signature(_mock_relevance)
    return provider


class TestJuryRepeated(unittest.TestCase):
    """Jury.repeated runs one judge n_trials times."""

    def test_rejects_non_positive_trials(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.5])
        with self.assertRaises(ValueError):
            Jury.repeated(p, method="relevance", n_trials=0)

    def test_rejects_missing_method(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.5])
        p.relevance = None
        with self.assertRaises(AttributeError):
            Jury.repeated(p, method="relevance")

    def test_runs_the_judge_n_trials_times(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.5])
        j = Jury.repeated(p, method="relevance", n_trials=4)
        j(prompt="x", response="y")
        self.assertEqual(p.relevance.call_count, 4)

    def test_default_aggregation_is_mean(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.2, 0.4, 0.6, 0.8, 1.0])
        j = Jury.repeated(p, method="relevance")
        score, _ = j(prompt="x", response="y")
        self.assertAlmostEqual(score, 0.6)

    def test_aggregation_option_passed_through(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.1, 0.2, 0.9])
        j = Jury.repeated(
            p, method="relevance", n_trials=3, aggregation="median"
        )
        score, _ = j(prompt="x", response="y")
        self.assertAlmostEqual(score, 0.2)

    def test_trials_labeled_by_index(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.7])
        j = Jury.repeated(p, method="relevance", n_trials=3)
        _, meta = j(prompt="x", response="y")
        for i in range(3):
            self.assertIn(f"gpt-4o-mini[{i}]", meta["reason"])

    def test_exposes_wrapped_signature(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.7])
        j = Jury.repeated(p, method="relevance", n_trials=2)
        self.assertEqual(
            list(j.__signature__.parameters), ["prompt", "response"]
        )

    def test_temperature_reaches_every_trial(self):
        # Metric(implementation=jury, temperature=0.7) forwards temperature
        # as a keyword argument; each trial must see it.
        p = _make_sequence_provider("gpt-4o-mini", [0.7])
        j = Jury.repeated(p, method="relevance", n_trials=3)
        j(prompt="x", response="y", temperature=0.7)
        for call in p.relevance.call_args_list:
            self.assertEqual(call.kwargs.get("temperature"), 0.7)


class TestJuryReliability(unittest.TestCase):
    """Every Jury result carries flat reliability.* metadata."""

    def _panel(self, scores, **kw):
        providers = []
        for i, s in enumerate(scores):
            p = _make_provider(f"m{i}", s)
            p.relevance.__signature__ = inspect.signature(_mock_relevance)
            providers.append(p)
        return Jury(providers, method="relevance", **kw)

    def test_unanimous_sampled_trials_report_zero_dispersion(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.9])
        _, meta = Jury.repeated(p, method="relevance", n_trials=5)(
            prompt="x", response="y", temperature=0.7
        )
        self.assertEqual(meta["reliability.n_scores"], 5)
        self.assertEqual(meta["reliability.flip_rate"], 0.0)
        self.assertEqual(meta["reliability.outcome_entropy"], 0.0)
        self.assertEqual(meta["reliability.score_std"], 0.0)

    def test_even_split_is_maximally_unstable(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.0, 1.0])
        _, meta = Jury.repeated(p, method="relevance", n_trials=4)(
            prompt="x", response="y"
        )
        self.assertAlmostEqual(meta["reliability.flip_rate"], 0.5)
        self.assertAlmostEqual(meta["reliability.outcome_entropy"], 1.0)
        self.assertAlmostEqual(meta["reliability.score_std"], 0.5)

    def test_minority_share_is_the_flip_rate(self):
        _, meta = self._panel([0.9, 0.8, 0.7, 0.6, 0.1])(
            prompt="x", response="y"
        )
        self.assertAlmostEqual(meta["reliability.flip_rate"], 0.2)
        expected_entropy = -(0.8 * math.log2(0.8) + 0.2 * math.log2(0.2))
        self.assertAlmostEqual(
            meta["reliability.outcome_entropy"], expected_entropy
        )

    def test_threshold_sets_the_pass_fail_split(self):
        scores = [0.55, 0.65, 0.75]
        _, at_half = self._panel(scores)(prompt="x", response="y")
        _, at_point_seven = self._panel(scores, threshold=0.7)(
            prompt="x", response="y"
        )
        self.assertEqual(at_half["reliability.flip_rate"], 0.0)
        self.assertAlmostEqual(at_point_seven["reliability.flip_rate"], 1 / 3)

    def test_scores_listed_in_juror_order(self):
        _, meta = self._panel([0.3, 0.9, 0.6])(prompt="x", response="y")
        self.assertEqual(meta["reliability.scores"], [0.3, 0.9, 0.6])

    def test_n_scores_counts_only_jurors_that_scored(self):
        ok = _make_provider("ok", 0.8)
        raises = _make_failing_provider("raises")
        unparsable = _make_unparsable_provider("unparsable")
        for p in (ok, raises, unparsable):
            p.relevance.__signature__ = inspect.signature(_mock_relevance)
        _, meta = Jury([ok, raises, unparsable], method="relevance")(
            prompt="x", response="y"
        )
        self.assertEqual(meta["reliability.n_scores"], 1)
        self.assertEqual(meta["reliability.scores"], [0.8])

    def test_keys_are_flat_and_typed(self):
        # Nested dicts would collapse into one JSON string on the eval span;
        # flat keys keep their types.
        _, meta = self._panel([0.4, 0.8])(prompt="x", response="y")
        reliability = {
            k: v for k, v in meta.items() if k.startswith("reliability.")
        }
        self.assertEqual(
            set(reliability),
            {
                "reliability.n_scores",
                "reliability.scores",
                "reliability.score_std",
                "reliability.flip_rate",
                "reliability.outcome_entropy",
                "reliability.temperature",
            },
        )
        self.assertIsNone(reliability["reliability.temperature"])
        self.assertIsInstance(reliability["reliability.n_scores"], int)
        self.assertIsInstance(reliability["reliability.scores"], list)
        for key in (
            "reliability.score_std",
            "reliability.flip_rate",
            "reliability.outcome_entropy",
        ):
            self.assertIsInstance(reliability[key], float)

    def test_reason_carries_a_reliability_line(self):
        _, meta = self._panel([0.0, 1.0])(prompt="x", response="y")
        self.assertIn(
            "Reliability: 2 scores, std 0.500, flip rate 0.500, entropy 1.000",
            meta["reason"].splitlines(),
        )


class TestJuryTemperature(unittest.TestCase):
    """A repeated judge only samples its trials at non-zero temperature."""

    _LOGGER = "trulens.feedback.jury"

    def test_temperature_recorded_as_float(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.7])
        _, meta = Jury.repeated(p, method="relevance", n_trials=2)(
            prompt="x", response="y", temperature=1
        )
        self.assertEqual(meta["reliability.temperature"], 1.0)
        self.assertIsInstance(meta["reliability.temperature"], float)

    def test_repeated_at_temperature_zero_warns_once(self):
        # Metric passes temperature=0.0 by default, so this is the case a
        # caller hits without opting in to sampling.
        p = _make_sequence_provider("gpt-4o-mini", [0.8])
        j = Jury.repeated(p, method="relevance", n_trials=5)
        with self.assertLogs(self._LOGGER, level="WARNING") as logs:
            j(prompt="x", response="y", temperature=0.0)
            j(prompt="x", response="y", temperature=0.0)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("not sampled", logs.output[0])

    def test_repeated_without_temperature_warns(self):
        # A judge method that takes no temperature cannot be sampled either.
        p = _make_sequence_provider("gpt-4o-mini", [0.8])
        j = Jury.repeated(p, method="relevance", n_trials=3)
        with self.assertLogs(self._LOGGER, level="WARNING"):
            _, meta = j(prompt="x", response="y")
        self.assertIsNone(meta["reliability.temperature"])

    def test_repeated_at_sampling_temperature_does_not_warn(self):
        p = _make_sequence_provider("gpt-4o-mini", [0.8])
        j = Jury.repeated(p, method="relevance", n_trials=3)
        with self.assertNoLogs(self._LOGGER, level="WARNING"):
            j(prompt="x", response="y", temperature=0.7)

    def test_mixed_panel_at_temperature_zero_does_not_warn(self):
        # Different judges can disagree at temperature 0, so the numbers mean
        # something without sampling.
        p1 = _make_sequence_provider("gpt-4o-mini", [0.8])
        p2 = _make_sequence_provider("gemini-flash", [0.3])
        j = Jury([p1, p2], method="relevance")
        with self.assertNoLogs(self._LOGGER, level="WARNING"):
            j(prompt="x", response="y", temperature=0.0)


if __name__ == "__main__":
    unittest.main()

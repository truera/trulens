"""Regression tests for IR metric bounds on duplicate retrieved chunks.

recall_at_k counted occurrences of golden chunks in the retrieved list while
its denominator is the number of unique golden chunks, so a retriever that
returned the same relevant chunk twice produced recall > 1. ndcg_at_k credited
every duplicate retrieved position, pushing DCG above the ideal DCG and
yielding NDCG > 1. Both metrics are ratios bounded to [0, 1].
"""

from __future__ import annotations

import json
import math
import pathlib
import tempfile
import unittest

import pytest
from trulens.feedback.dummy.provider import DummyProvider
from trulens.feedback.groundtruth import GroundTruthAgreement


def _agreement(expected_chunks):
    return GroundTruthAgreement(
        ground_truth=[
            {
                "query": "q",
                "expected_response": "",
                "expected_chunks": expected_chunks,
            }
        ],
        provider=DummyProvider(),
    )


class TestIRMetricDuplicateChunks(unittest.TestCase):
    def test_recall_at_k_bounded_on_duplicate_relevant_chunk(self):
        a = _agreement([{"text": "A", "expect_score": 1}])
        self.assertEqual(a.recall_at_k("q", ["A", "A", "X"], k=3), 1.0)

    def test_recall_at_k_true_value_with_duplicates(self):
        a = _agreement([{"text": "A"}, {"text": "B"}])
        # One of two golden chunks retrieved (twice) -> recall 0.5, not 1.0.
        self.assertEqual(a.recall_at_k("q", ["A", "A"], k=2), 0.5)

    def test_recall_at_k_unchanged_without_duplicates(self):
        a = _agreement([{"text": "A"}, {"text": "B"}])
        self.assertEqual(a.recall_at_k("q", ["A", "B"], k=2), 1.0)

    def test_ndcg_at_k_bounded_on_duplicate_relevant_chunk(self):
        a = _agreement([{"text": "A", "expect_score": 1}])
        self.assertLessEqual(a.ndcg_at_k("q", ["A", "A"], k=2), 1.0)

    def test_ndcg_at_k_perfect_ranking_unchanged(self):
        a = _agreement([{"text": "A"}, {"text": "B"}])
        self.assertAlmostEqual(a.ndcg_at_k("q", ["A", "B"], k=2), 1.0)

    def test_ndcg_at_k_perfect_with_duplicate_golden_chunk(self):
        # The golden set counts each distinct chunk once, so retrieving A first is
        # a perfect ranking even when the same chunk is annotated twice.
        a = _agreement([
            {"text": "A", "expect_score": 1},
            {"text": "A", "expect_score": 1},
        ])
        self.assertAlmostEqual(a.ndcg_at_k("q", ["A", "A"], k=2), 1.0)

    def test_ndcg_at_k_perfect_with_partly_duplicated_golden_chunks(self):
        # A repeated chunk is one golden chunk, scored once, by its first annotation.
        a = _agreement([
            {"text": "A", "expect_score": 1},
            {"text": "A", "expect_score": 0.5},
        ])
        self.assertAlmostEqual(a.ndcg_at_k("q", ["A", "X"], k=2), 1.0)


class TestIRMetricZeroScoreGoldenChunks(unittest.TestCase):
    """A golden chunk with expect_score 0 was judged not relevant.

    ndcg_at_k gives it no gain; the other IR metrics counted it as relevant,
    so retrieving only that chunk scored a perfect hit rate, MRR and precision.
    """

    def setUp(self):
        self.a = _agreement([
            {"text": "A", "expect_score": 1},
            {"text": "B", "expect_score": 0},
        ])

    def test_retrieving_only_the_irrelevant_chunk_is_a_miss(self):
        self.assertEqual(self.a.ndcg_at_k("q", ["B"], k=1), 0.0)
        self.assertEqual(self.a.ir_hit_rate("q", ["B"], k=1), 0.0)
        self.assertEqual(self.a.mrr("q", ["B"]), 0.0)
        self.assertEqual(self.a.precision_at_k("q", ["B"], k=1), 0.0)

    def test_retrieving_the_only_relevant_chunk_is_full_recall(self):
        self.assertEqual(self.a.recall_at_k("q", ["A"], k=1), 1.0)

    def test_relevant_chunk_ranked_after_the_irrelevant_one(self):
        self.assertEqual(self.a.mrr("q", ["B", "A"]), 0.5)
        self.assertEqual(self.a.precision_at_k("q", ["B", "A"], k=2), 0.5)

    def test_only_irrelevant_golden_chunks_is_undefined(self):
        a = _agreement([{"text": "B", "expect_score": 0}])
        self.assertTrue(math.isnan(a.recall_at_k("q", ["B"], k=1)))
        self.assertTrue(math.isnan(a.mrr("q", ["B"])))
        self.assertTrue(math.isnan(a.ir_hit_rate("q", ["B"], k=1)))
        # Precision stays defined: none of the retrieved chunks is relevant.
        self.assertEqual(a.precision_at_k("q", ["B"], k=1), 0.0)

    def test_chunk_annotated_twice_keeps_its_first_score_as_in_ndcg(self):
        a = _agreement([
            {"text": "A", "expect_score": 1},
            {"text": "B", "expect_score": 0},
            {"text": "B", "expect_score": 1},
        ])
        self.assertEqual(a.ndcg_at_k("q", ["B"], k=1), 0.0)
        self.assertEqual(a.mrr("q", ["B"]), 0.0)
        self.assertEqual(a.ir_hit_rate("q", ["B"], k=1), 0.0)
        self.assertEqual(a.precision_at_k("q", ["B"], k=1), 0.0)


class TestIRMetricGoldenChunkScoreKeys(unittest.TestCase):
    """`expected_score` is the documented key for a golden chunk's relevance.

    `TruBEIRDataLoader` writes it too. Only `expect_score` was read, so every
    chunk annotated with `expected_score` counted as fully relevant.
    """

    def test_expected_score_grades_ndcg(self):
        a = _agreement([
            {"text": "A", "expected_score": 2},
            {"text": "B", "expected_score": 1},
        ])
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(
            a.ndcg_at_k("q", ["B", "A"], k=2),
            (1 + 2 * discount) / (2 + 1 * discount),
        )
        self.assertAlmostEqual(a.ndcg_at_k("q", ["A", "B"], k=2), 1.0)

    def test_expected_score_zero_is_not_relevant(self):
        a = _agreement([
            {"text": "A", "expected_score": 1},
            {"text": "B", "expected_score": 0},
        ])
        self.assertEqual(a.ndcg_at_k("q", ["B"], k=1), 0.0)
        self.assertEqual(a.precision_at_k("q", ["B"], k=1), 0.0)
        self.assertEqual(a.mrr("q", ["B"]), 0.0)
        self.assertEqual(a.ir_hit_rate("q", ["B"], k=1), 0.0)
        self.assertEqual(a.recall_at_k("q", ["A"], k=1), 1.0)

    def test_expect_score_wins_when_both_keys_are_set(self):
        a = _agreement([
            {"text": "A", "expect_score": 1, "expected_score": 0},
            {"text": "B", "expect_score": 0, "expected_score": 1},
        ])
        self.assertEqual(a.ndcg_at_k("q", ["A"], k=1), 1.0)
        self.assertEqual(a.ir_hit_rate("q", ["B"], k=1), 0.0)

    def test_missing_score_counts_as_not_annotated(self):
        # Parquet fills a key that only some chunks have with None. An empty CSV
        # cell is NaN with pandas ("nan" as text) and "" with the csv module.
        for key in ("expect_score", "expected_score"):
            for missing in (None, float("nan"), "", "nan"):
                with self.subTest(key=key, missing=missing):
                    a = _agreement([{"text": "A", key: missing}])
                    self.assertEqual(a.ndcg_at_k("q", ["A"], k=1), 1.0)
                    self.assertEqual(a.recall_at_k("q", ["A"], k=1), 1.0)

    def test_negative_score_counts_as_zero(self):
        # Some BEIR qrels have -1 or -2 labels. trec_eval gives them no gain.
        for key in ("expect_score", "expected_score"):
            with self.subTest(key=key):
                a = _agreement([{"text": "A", key: 2}, {"text": "B", key: -1}])
                self.assertEqual(a.ndcg_at_k("q", ["B"], k=1), 0.0)
                self.assertEqual(a.ir_hit_rate("q", ["B"], k=1), 0.0)
                self.assertEqual(a.ndcg_at_k("q", ["A"], k=1), 1.0)
                self.assertEqual(a.recall_at_k("q", ["A"], k=1), 1.0)

    def test_score_stored_as_text(self):
        for key in ("expect_score", "expected_score"):
            with self.subTest(key=key):
                a = _agreement([
                    {"text": "A", key: "1"},
                    {"text": "B", key: "0"},
                ])
                self.assertEqual(a.ndcg_at_k("q", ["A"], k=1), 1.0)
                self.assertEqual(a.recall_at_k("q", ["A"], k=1), 1.0)
                self.assertEqual(a.ndcg_at_k("q", ["B"], k=1), 0.0)
                self.assertEqual(a.ir_hit_rate("q", ["B"], k=1), 0.0)

    def test_text_that_is_no_number_raises(self):
        for key in ("expect_score", "expected_score"):
            with self.subTest(key=key):
                a = _agreement([{"text": "A", key: "high"}])
                with self.assertRaisesRegex(ValueError, f"`{key}`.*'high'"):
                    a.ndcg_at_k("q", ["A"], k=1)

    def test_infinite_score_raises(self):
        # With an infinite grade, nDCG would be inf / inf, so NaN.
        for key in ("expect_score", "expected_score"):
            for score in (float("inf"), float("-inf"), "inf", "-inf"):
                with self.subTest(key=key, score=score):
                    a = _agreement([
                        {"text": "A", key: score},
                        {"text": "B", key: 1},
                    ])
                    with self.assertRaisesRegex(ValueError, f"`{key}`.*finite"):
                        a.ndcg_at_k("q", ["A"], k=1)

    def test_callable_ground_truth_follows_the_same_rules(self):
        def metrics(a):
            chunks = ["B", "A"]
            return [
                a.ndcg_at_k("q", chunks, k=2),
                a.precision_at_k("q", chunks, k=2),
                a.recall_at_k("q", chunks, k=2),
                a.mrr("q", chunks),
                a.ir_hit_rate("q", ["B"], k=1),
            ]

        for score_a, score_b in ((2, -1), ("2", "0"), (2, None)):
            with self.subTest(score_a=score_a, score_b=score_b):
                from_callable = GroundTruthAgreement(
                    lambda _: [("A", score_a), ("B", score_b)],
                    provider=DummyProvider(),
                )
                from_list = _agreement([
                    {"text": "A", "expected_score": score_a},
                    {"text": "B", "expected_score": score_b},
                ])
                self.assertEqual(metrics(from_callable), metrics(from_list))

        infinite = GroundTruthAgreement(
            lambda _: [("A", float("inf")), ("B", 1)],
            provider=DummyProvider(),
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            infinite.ndcg_at_k("q", ["A"], k=1)

    def test_callable_ground_truth_without_chunks_is_undefined(self):
        for nothing in (None, []):
            with self.subTest(nothing=nothing):
                a = GroundTruthAgreement(
                    lambda _: nothing, provider=DummyProvider()
                )
                self.assertTrue(math.isnan(a.ndcg_at_k("q", ["A"], k=1)))

    @pytest.mark.optional
    def test_graded_qrels_from_beir_loader(self):
        from trulens.benchmark.benchmark_frameworks.dataset import beir_loader

        with tempfile.TemporaryDirectory() as folder:
            # The zip and its folder exist, so nothing is downloaded.
            pathlib.Path(folder, "tiny.zip").touch()
            root = pathlib.Path(folder, "tiny")
            (root / "qrels").mkdir(parents=True)
            (root / "corpus.jsonl").write_text(
                "\n".join(
                    json.dumps({"_id": text, "title": "", "text": text})
                    for text in ("A", "B", "C")
                )
            )
            (root / "queries.jsonl").write_text(
                json.dumps({"_id": "q1", "text": "q", "metadata": {}})
            )
            (root / "qrels" / "test.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\tA\t2\nq1\tB\t1\nq1\tC\t0\n"
            )
            df = beir_loader.TruBEIRDataLoader(
                folder, "tiny"
            ).load_dataset_to_df()

        a = GroundTruthAgreement(ground_truth=df, provider=DummyProvider())
        self.assertAlmostEqual(
            a.ndcg_at_k("q", ["B", "A"], k=2),
            (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)),
        )
        self.assertEqual(a.ir_hit_rate("q", ["C"], k=1), 0.0)
        self.assertEqual(a.recall_at_k("q", ["A", "B"], k=2), 1.0)


if __name__ == "__main__":
    unittest.main()

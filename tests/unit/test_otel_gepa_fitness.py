"""Tests for TruGEPA logging with OTEL tracing enabled."""

from concurrent import futures
import logging
from typing import Dict, List

import pandas as pd
from trulens.apps.gepa import fitness as gepa_fitness
from trulens.core import session as core_session

from tests.util.otel_test_case import OtelTestCase

_FITNESS_LOGGER = "trulens.apps.gepa.fitness"


def _length_score(prompt: str) -> float:
    return len(prompt) / 100.0


def _mutate(prompt: str) -> str:
    return prompt + "!"


class TestOtelTruGEPA(OtelTestCase):
    def _get_records(self, app_name: str, app_version: str) -> pd.DataFrame:
        tru_session = core_session.TruSession()
        tru_session.force_flush()
        records, _ = tru_session.get_records_and_feedback(
            app_name=app_name, app_versions=[app_version]
        )
        return records

    def _assert_records(
        self, records: pd.DataFrame, expected: Dict[str, float]
    ) -> None:
        self.assertEqual(len(records), len(expected))
        logged = {
            row["input"]: float(row["output"]) for _, row in records.iterrows()
        }
        self.assertEqual(set(logged), set(expected))
        for prompt, score in expected.items():
            self.assertAlmostEqual(logged[prompt], score)

    def test_each_evaluation_is_logged_as_a_record(self):
        fitness = gepa_fitness.TruGEPA(
            _length_score, app_name="gepa_otel", app_version="v1"
        )
        with self.assertNoLogs(_FITNESS_LOGGER, level=logging.WARNING):
            score_a = fitness("short")
            score_b = fitness("a somewhat longer prompt")

        self.assertAlmostEqual(score_a, 0.05)
        self.assertAlmostEqual(score_b, 0.24)
        records = self._get_records("gepa_otel", "v1")
        self._assert_records(
            records, {"short": 0.05, "a somewhat longer prompt": 0.24}
        )

    def test_feedback_args_kwargs_and_tuple_result_on_logged_path(self):
        received: List[dict] = []

        def feedback(**kwargs):
            received.append(kwargs)
            return (0.25, {"reason": "ok"})

        fitness = gepa_fitness.TruGEPA(
            feedback,
            optimize_key="question",
            feedback_args={"context": "background"},
            app_name="gepa_otel_args",
            app_version="v1",
        )
        score = fitness("what is it?", temperature=0.0)

        self.assertIsInstance(score, float)
        self.assertAlmostEqual(score, 0.25)
        self.assertEqual(
            received,
            [
                {
                    "question": "what is it?",
                    "context": "background",
                    "temperature": 0.0,
                }
            ],
        )
        records = self._get_records("gepa_otel_args", "v1")
        self._assert_records(records, {"what is it?": 0.25})

    def test_concurrent_evaluations_are_each_logged(self):
        fitness = gepa_fitness.TruGEPA(
            _length_score, app_name="gepa_otel_threads", app_version="v1"
        )
        prompts = ["x" * n for n in range(1, 9)]
        with futures.ThreadPoolExecutor(max_workers=8) as executor:
            scores = list(executor.map(fitness, prompts))

        for prompt, score in zip(prompts, scores):
            self.assertAlmostEqual(score, _length_score(prompt))
        records = self._get_records("gepa_otel_threads", "v1")
        self._assert_records(records, {p: _length_score(p) for p in prompts})

    def test_run_evolution_logs_every_evaluation(self):
        fitness = gepa_fitness.TruGEPA(
            _length_score, app_name="gepa_otel_evolution", app_version="v1"
        )
        gepa_fitness.run_evolution(
            base_prompt="base",
            fitness_fn=fitness,
            mutate_fn=_mutate,
            n_generations=3,
            population_size=3,
            top_k=1,
            seed=0,
        )

        records = self._get_records("gepa_otel_evolution", "v1")
        self.assertEqual(len(records), 3 * 3)
        for _, row in records.iterrows():
            self.assertAlmostEqual(
                float(row["output"]), _length_score(row["input"])
            )

    def test_feedback_exception_propagates(self):
        def failing_feedback(prompt: str) -> float:
            raise ValueError("judge unavailable")

        fitness = gepa_fitness.TruGEPA(
            failing_feedback, app_name="gepa_otel_error", app_version="v1"
        )
        with self.assertRaisesRegex(ValueError, "judge unavailable"):
            fitness("prompt")

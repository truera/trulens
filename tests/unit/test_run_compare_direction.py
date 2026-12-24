"""Run.compare uses the direction each metric was computed with."""

import uuid

import pandas as pd
from trulens.apps.app import TruApp
from trulens.core import Metric
from trulens.core import Selector
from trulens.core import TruSession
from trulens.core.enums import Mode
from trulens.core.run import RunConfig

from tests.util.otel_test_case import OtelTestCase


class _App:
    pass


def criminality(text: str) -> float:
    return 0.9 if "steal" in text else 0.1


class TestRunCompareDirection(OtelTestCase):
    def _run(self, version, outputs, metric, feedbacks):
        session = TruSession()
        tru_app = TruApp(
            _App(),
            app_name="compare_direction_app",
            app_version=version,
            connector=session.connector,
            feedbacks=feedbacks,
            start_evaluator=False,
        )
        run = tru_app.add_run(
            RunConfig(
                run_name=f"{version}_{uuid.uuid4().hex[:8]}",
                dataset_name="questions",
                source_type="DATAFRAME",
                mode=Mode.LOG_INGESTION,
                dataset_spec={
                    "record_root.input": "input",
                    "record_root.output": "output",
                },
            )
        )
        run.start(
            input_df=pd.DataFrame({
                "input": ["q1", "q2", "q3"],
                "output": outputs,
            })
        )
        run.compute_metrics([metric])
        return run

    def _metric(self, higher_is_better=False):
        return Metric(
            implementation=criminality,
            name="Criminality",
            higher_is_better=higher_is_better,
            selectors={"text": Selector.select_record_output()},
        )

    def _diff(self, register):
        metric = self._metric()
        feedbacks = [metric] if register else []
        bad = self._run("v1", ["steal it"] * 3, metric, feedbacks)
        good = self._run("v2", ["buy it"] * 3, metric, feedbacks)
        return (
            bad.compare(good).metrics["Criminality"],
            good.compare(bad).metrics["Criminality"],
        )

    def test_metric_passed_only_to_compute_metrics(self):
        improved, worsened = self._diff(register=False)
        self.assertFalse(improved.higher_is_better)
        self.assertAlmostEqual(improved.mean_delta, -0.8)
        self.assertEqual(improved.n_regressed, 0)
        self.assertEqual(worsened.n_regressed, 3)

    def test_metric_also_registered_on_the_app(self):
        improved, worsened = self._diff(register=True)
        self.assertFalse(improved.higher_is_better)
        self.assertEqual(improved.n_regressed, 0)
        self.assertEqual(worsened.n_regressed, 3)

    def test_recorded_direction_wins_over_the_stored_definition(self):
        metric = self._metric()
        stored = [self._metric(higher_is_better=True)]
        bad = self._run("v1", ["steal it"] * 3, metric, stored)
        good = self._run("v2", ["buy it"] * 3, metric, stored)
        diff = bad.compare(good).metrics["Criminality"]
        self.assertFalse(diff.higher_is_better)
        self.assertEqual(diff.n_regressed, 0)

    def test_runs_that_disagree_use_the_baseline_and_warn(self):
        bad = self._run("v1", ["steal it"] * 3, self._metric(), [])
        good = self._run("v2", ["buy it"] * 3, self._metric(True), [])
        with self.assertLogs("trulens.core.run", "WARNING") as logs:
            diff = bad.compare(good).metrics["Criminality"]
        self.assertFalse(diff.higher_is_better)
        self.assertIn("'Criminality' was recorded with both", logs.output[0])
        diff = bad.compare(good, metric_directions={"Criminality": True})
        self.assertEqual(diff.metrics["Criminality"].n_regressed, 3)

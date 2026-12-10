"""
Tests for OTEL Evaluator.
"""

import json
import time
from unittest.mock import MagicMock
from unittest.mock import patch
import weakref

import pandas as pd
import pytest
from trulens.core import metric as core_metric
from trulens.core import sampling as core_sampling
from trulens.core import session as core_session
from trulens.core.database import base as core_db
from trulens.core.feedback import selector as core_selector
from trulens.core.utils.evaluator import Evaluator
from trulens.feedback import computer as feedback_computer
from trulens.otel.semconv.trace import ResourceAttributes
from trulens.otel.semconv.trace import SpanAttributes

from tests.util.otel_test_case import OtelTestCase


@pytest.mark.optional
class TestOtelEvaluator(OtelTestCase):
    def test_evaluator_lifecycle(self) -> None:
        # Create a mock app.
        mock_app = MagicMock()
        mock_app.app_name = "Test App"
        mock_app.app_version = "v1"
        mock_app.app_id = "test_app_id"
        # Create evaluator.
        evaluator = Evaluator(mock_app)
        # Start evaluator.
        evaluator.start_evaluator()
        self.assertIsNotNone(evaluator._thread)
        self.assertTrue(evaluator._thread.is_alive())
        # Stop evaluator.
        evaluator_ref = weakref.ref(evaluator)
        thread_ref = weakref.ref(evaluator._thread)
        evaluator.stop_evaluator()
        time.sleep(2)
        self.assertIsNone(evaluator._thread)
        # Ensure everything is garbage collected.
        del evaluator
        self.assertCollected(evaluator_ref)
        self.assertCollected(thread_ref)

    def test_evaluator_processes_events(self) -> None:
        # Create a mock app.
        mock_app = MagicMock()
        mock_app.app_name = "App"
        mock_app.app_version = "v1"
        mock_app.app_id = "app_id"
        # Mock the get_events method to return test data.
        test_events = pd.DataFrame([
            {
                "trace": {"span_id": "span1", "parent_id": None},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RECORD_ROOT,
                    SpanAttributes.RECORD_ID: "test_record_id",
                },
            },
            {
                "trace": {"span_id": "span2", "parent_id": "span1"},
                "record_attributes": {
                    SpanAttributes.RECORD_ID: "test_record_id"
                },
            },
        ])
        # Mock the connector to return test events.
        mock_app.connector.get_events.return_value = test_events
        evaluator = Evaluator(mock_app)
        # Start evaluator.
        evaluator.start_evaluator()
        time.sleep(1)
        # Verify compute_feedbacks was called correctly.
        mock_app.compute_feedbacks.assert_called_once()
        pd.testing.assert_frame_equal(
            test_events,
            mock_app.compute_feedbacks.call_args_list[0].kwargs["events"],
        )
        # Stop evaluator
        evaluator.stop_evaluator()

    def test_evaluator_error_handling(self) -> None:
        """Test that evaluator handles errors gracefully."""
        # Create a mock app that raises an error when compute_feedbacks is
        # called.
        mock_app = MagicMock()
        mock_app.app_name = "Error App"
        mock_app.app_version = "v1"
        mock_app.app_id = "error_app_id"
        mock_app.compute_feedbacks.side_effect = Exception("Test error")
        # Create test data
        test_events = pd.DataFrame([
            {
                "trace": {"span_id": "span1", "parent_id": None},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RECORD_ROOT,
                    SpanAttributes.RECORD_ID: "test_record_id",
                },
            }
        ])
        # Mock the connector to return test events.
        mock_app.connector.get_events.return_value = test_events
        # Start evaluator.
        evaluator = Evaluator(mock_app)
        evaluator.start_evaluator()
        time.sleep(1)
        # Verify compute_feedbacks was called even though it raised an error.
        mock_app.compute_feedbacks.assert_called()

    def test_evaluator_invalid_start(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Test App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)
        # Try starting evaluator twice.
        evaluator.start_evaluator()
        with self.assertRaises(RuntimeError):
            evaluator.start_evaluator()
        evaluator.stop_evaluator()
        # Try starting evaluator without OTEL tracing.
        with patch(
            "trulens.core.utils.evaluator.is_otel_tracing_enabled",
            return_value=False,
        ):
            with self.assertRaises(ValueError):
                evaluator.start_evaluator()

    def test__get_record_id_to_unprocessed_events(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Test App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)
        # Mock the connector to return test events.
        test_events = pd.DataFrame([
            {
                "trace": {"span_id": "span1", "parent_id": None},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RECORD_ROOT,
                    SpanAttributes.RECORD_ID: "test_record_id",
                },
            },
            {
                "trace": {"span_id": "span2", "parent_id": "span1"},
                "record_attributes": {
                    SpanAttributes.RECORD_ID: "test_record_id"
                },
            },
        ])
        mock_app.connector.get_events.return_value = test_events
        # Get unprocessed events.
        record_id_to_events = evaluator._get_record_id_to_unprocessed_events(
            record_ids=["test_record_id"],
            start_time=None,
        )
        self.assertIn("test_record_id", record_id_to_events)
        pd.testing.assert_frame_equal(
            test_events, record_id_to_events["test_record_id"]
        )

    def test_compute_now(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Compute Now App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)
        evaluator.stop_evaluator()
        evaluator._get_record_id_to_unprocessed_events = MagicMock()
        evaluator._get_record_id_to_unprocessed_events.return_value = {
            "test_record_id": pd.DataFrame({
                "record_attributes": [
                    {SpanAttributes.RECORD_ID: "test_record_id"}
                ]
            })
        }
        evaluator.compute_now(record_ids=["test_record_id"])
        mock_app.compute_feedbacks.assert_called_once()
        self.assertEqual(
            ["test_record_id"],
            [
                curr["record_attributes"][SpanAttributes.RECORD_ID]
                for _, curr in mock_app.compute_feedbacks
                .call_args_list[0]
                .kwargs["events"]
                .iterrows()
            ],
        )

    def test_conversation_job_waits_for_complete_batch(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Conversation App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)
        evaluator._get_exact_batch_events = MagicMock(return_value=None)

        evaluator.enqueue_conversation(
            "conversation-1", ["record-1", "record-2"]
        )
        evaluator._compute_queued_conversations()

        mock_app.compute_feedbacks.assert_not_called()
        self.assertEqual(1, len(evaluator._conversation_jobs))

    def test_conversation_job_computes_exact_batch_once(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Conversation App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)
        events = pd.DataFrame({
            "record_attributes": [{SpanAttributes.RECORD_ID: "record-2"}]
        })
        events = pd.concat([
            pd.DataFrame({
                "record_attributes": [{SpanAttributes.RECORD_ID: "record-1"}]
            }),
            events,
        ])
        evaluator._get_exact_batch_events = MagicMock(return_value=events)

        evaluator.enqueue_conversation(
            "conversation-1", ["record-1", "record-2"]
        )
        evaluator._compute_queued_conversations()
        evaluator._compute_queued_conversations()

        mock_app.compute_feedbacks.assert_called_once()
        call = mock_app.compute_feedbacks.call_args.kwargs
        self.assertEqual("conversation", call["metric_scope"])
        self.assertEqual(
            ["record-1", "record-2"],
            call["events"]["record_attributes"]
            .apply(lambda attributes: attributes[SpanAttributes.RECORD_ID])
            .tolist(),
        )
        self.assertEqual([], evaluator._conversation_jobs)

    def test_failed_conversation_job_remains_retryable(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Conversation App"
        mock_app.app_version = "v1"
        mock_app.compute_feedbacks.side_effect = [
            RuntimeError("transient"),
            None,
        ]
        evaluator = Evaluator(mock_app)
        events = pd.DataFrame({
            "record_attributes": [{SpanAttributes.RECORD_ID: "record-1"}]
        })
        evaluator._get_exact_batch_events = MagicMock(return_value=events)

        evaluator.enqueue_conversation("conversation-1", ["record-1"])
        evaluator._compute_queued_conversations()
        self.assertEqual(1, len(evaluator._conversation_jobs))
        evaluator._compute_queued_conversations()

        self.assertEqual(2, mock_app.compute_feedbacks.call_count)
        self.assertEqual([], evaluator._conversation_jobs)

    def test_preroot_child_spans_wait_for_root_without_burning_throttle(
        self,
    ) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Throttle App"
        mock_app.app_version = "v1"
        mock_app.app_id = "throttle_app_id"
        evaluator = Evaluator(mock_app)

        session = core_session.TruSession()
        ctrl = core_sampling.SamplingController(
            core_sampling.SamplingConfig(sample_rate=1.0, throttle=1)
        )
        session.sampling_controller = ctrl

        mock_app.connector.get_events.return_value = pd.DataFrame([
            {
                "trace": {"span_id": "child_1", "parent_id": "root_1"},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-1",
                },
            }
        ])
        evaluator._compute_feedbacks(in_evaluator_thread=True)

        mock_app.compute_feedbacks.assert_not_called()
        self.assertEqual(0, ctrl.counters["evaluated"])
        self.assertEqual(0, ctrl.counters["throttled"])
        self.assertNotIn("rec-1", evaluator._record_id_to_event_count)
        self.assertNotIn("rec-1", evaluator._sampled_out_record_ids)

        complete_events = pd.DataFrame([
            {
                "trace": {"span_id": "root_1", "parent_id": None},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-1",
                },
            },
            {
                "trace": {"span_id": "child_1", "parent_id": "root_1"},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-1",
                },
            },
        ])
        mock_app.connector.get_events.return_value = complete_events
        evaluator._compute_feedbacks(in_evaluator_thread=True)

        mock_app.compute_feedbacks.assert_called_once()
        self.assertEqual(
            2, len(mock_app.compute_feedbacks.call_args.kwargs["events"])
        )
        self.assertEqual(1, ctrl.counters["evaluated"])
        self.assertEqual(0, ctrl.counters["throttled"])
        self.assertNotIn("rec-1", evaluator._sampled_out_record_ids)

    def test_late_child_span_does_not_resample_evaluated_record(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Late Span App"
        mock_app.app_version = "v1"
        mock_app.app_id = "late_span_app_id"
        evaluator = Evaluator(mock_app)

        session = core_session.TruSession()
        ctrl = core_sampling.SamplingController(
            core_sampling.SamplingConfig(sample_rate=1.0, throttle=1)
        )
        session.sampling_controller = ctrl

        mock_app.connector.get_events.return_value = pd.DataFrame([
            {
                "trace": {"span_id": "root_2", "parent_id": None},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-2",
                },
            }
        ])
        with self.assertLogs(
            "trulens.core.utils.evaluator", level="DEBUG"
        ) as first_logs:
            evaluator._compute_feedbacks(in_evaluator_thread=True)
        self.assertFalse(
            any(
                "Skipping sampling" in msg and "rec-2" in msg
                for msg in first_logs.output
            )
        )

        mock_app.connector.get_events.return_value = pd.DataFrame([
            {
                "trace": {"span_id": "root_2", "parent_id": None},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-2",
                },
            },
            {
                "trace": {"span_id": "child_2", "parent_id": "root_2"},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-2",
                },
            },
        ])
        with self.assertLogs(
            "trulens.core.utils.evaluator", level="DEBUG"
        ) as second_logs:
            evaluator._compute_feedbacks(in_evaluator_thread=True)

        self.assertTrue(
            any(
                "Skipping sampling for record_id=rec-2: already evaluated"
                in msg
                for msg in second_logs.output
            ),
            f"Expected already-evaluated sampling skip log, got: {second_logs.output}",
        )

        self.assertEqual(2, mock_app.compute_feedbacks.call_count)
        self.assertEqual(
            2, len(mock_app.compute_feedbacks.call_args.kwargs["events"])
        )
        self.assertEqual(1, ctrl.counters["evaluated"])
        self.assertEqual(0, ctrl.counters["throttled"])
        self.assertNotIn("rec-2", evaluator._sampled_out_record_ids)

    def test_compute_now_skips_incomplete_record_without_root(self) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Incomplete Force App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)

        mock_app.connector.get_events.return_value = pd.DataFrame([
            {
                "trace": {"span_id": "child_only", "parent_id": "root_missing"},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-incomplete",
                },
            }
        ])
        evaluator.compute_now(record_ids=["rec-incomplete"])

        mock_app.compute_feedbacks.assert_not_called()
        self.assertNotIn("rec-incomplete", evaluator._record_id_to_event_count)

    def test_json_string_record_column_coerced_for_parent_span_linkage(
        self,
    ) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Snowflake App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)

        resource_attrs = json.dumps({
            ResourceAttributes.APP_NAME: "Snowflake App",
            ResourceAttributes.APP_VERSION: "v1",
            ResourceAttributes.APP_ID: "sf_app_id",
        })
        raw_events = pd.DataFrame([
            {
                "trace": json.dumps({"span_id": "root_span", "trace_id": "t1"}),
                "record": json.dumps({"name": "root"}),
                "record_attributes": json.dumps({
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-sf",
                    SpanAttributes.INPUT_ID: "input-1",
                    SpanAttributes.RECORD_ROOT.INPUT: "question",
                    SpanAttributes.RECORD_ROOT.OUTPUT: "answer",
                }),
                "resource_attributes": resource_attrs,
            },
            {
                "trace": json.dumps({
                    "span_id": "child_none",
                    "trace_id": "t1",
                }),
                "record": json.dumps({
                    "name": "retriever",
                    "parent_span_id": "root_span",
                }),
                "record_attributes": json.dumps({
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-sf",
                    SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: ["ctx-1"],
                }),
                "resource_attributes": resource_attrs,
            },
            {
                "trace": json.dumps({
                    "span_id": "child_empty",
                    "trace_id": "t1",
                    "parent_id": "",
                }),
                "record": json.dumps({
                    "name": "generation",
                    "parent_span_id": "root_span",
                }),
                "record_attributes": json.dumps({
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.GENERATION
                    ),
                    SpanAttributes.RECORD_ID: "rec-sf",
                    SpanAttributes.CALL.RETURN: "gen-output",
                }),
                "resource_attributes": resource_attrs,
            },
        ])
        mock_app.connector.get_events.return_value = raw_events

        unprocessed = evaluator._get_record_id_to_unprocessed_events(None, None)
        self.assertIn("rec-sf", unprocessed)
        sf_events = unprocessed["rec-sf"]
        self.assertEqual(3, len(sf_events))
        self.assertTrue(all(isinstance(r, dict) for r in sf_events["record"]))
        self.assertTrue(
            all(isinstance(r, dict) for r in sf_events["resource_attributes"])
        )
        parent_by_span = {
            row["trace"]["span_id"]: row["trace"]["parent_id"]
            for _, row in sf_events.iterrows()
        }
        self.assertEqual(
            {
                "root_span": None,
                "child_none": "root_span",
                "child_empty": "root_span",
            },
            parent_by_span,
        )

        root_row = sf_events.iloc[0]
        app_name, app_version, app_id, _ = core_db.DB.extract_app_and_run_info(
            root_row["record_attributes"],
            root_row["resource_attributes"],
        )
        self.assertEqual(
            ("Snowflake App", "v1", "sf_app_id"),
            (app_name, app_version, app_id),
        )

        seen_inputs = []

        def record_inputs(ctx: str, gen: str) -> float:
            seen_inputs.append((ctx, gen))
            return 1.0

        metric = core_metric.Metric(
            implementation=record_inputs,
            name="sf_child_linkage",
            selectors={
                "ctx": core_selector.Selector(
                    span_type=SpanAttributes.SpanType.RETRIEVAL,
                    span_attribute=SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS,
                    collect_list=False,
                ),
                "gen": core_selector.Selector(
                    span_type=SpanAttributes.SpanType.GENERATION,
                    span_attribute=SpanAttributes.CALL.RETURN,
                    collect_list=False,
                ),
            },
        )
        feedback_computer.compute_feedback_by_span_group(
            sf_events,
            metric,
            raise_error_on_no_feedbacks_computed=True,
        )
        self.assertEqual([("ctx-1", "gen-output")], seen_inputs)

        batch = evaluator._get_exact_batch_events(("rec-sf",))
        self.assertIsNotNone(batch)
        self.assertTrue(all(isinstance(r, dict) for r in batch["record"]))
        self.assertTrue(
            all(isinstance(r, dict) for r in batch["resource_attributes"])
        )
        batch_parents = {
            row["trace"]["span_id"]: row["trace"]["parent_id"]
            for _, row in batch.iterrows()
        }
        self.assertEqual(
            {
                "root_span": None,
                "child_none": "root_span",
                "child_empty": "root_span",
            },
            batch_parents,
        )

    def test_empty_parent_id_normalizes_to_none_without_fallback(
        self,
    ) -> None:
        mock_app = MagicMock()
        mock_app.app_name = "Parent Id App"
        mock_app.app_version = "v1"
        evaluator = Evaluator(mock_app)

        without_record_col = pd.DataFrame([
            {
                "trace": {"span_id": "root_no_rec", "parent_id": ""},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-no-record",
                },
            },
            {
                "trace": {
                    "span_id": "child_no_rec",
                    "parent_id": "root_no_rec",
                },
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-no-record",
                },
            },
        ])
        mock_app.connector.get_events.return_value = without_record_col
        unprocessed = evaluator._get_record_id_to_unprocessed_events(None, None)
        self.assertIn("rec-no-record", unprocessed)
        no_rec_events = unprocessed["rec-no-record"]
        self.assertEqual(2, len(no_rec_events))
        no_rec_parents = {
            row["trace"]["span_id"]: row["trace"]["parent_id"]
            for _, row in no_rec_events.iterrows()
        }
        self.assertIsNone(no_rec_parents["root_no_rec"])
        self.assertEqual("root_no_rec", no_rec_parents["child_no_rec"])

        with_empty_fallbacks = pd.DataFrame([
            {
                "trace": {"span_id": "root_missing_fb", "parent_id": ""},
                "record": {"name": "root"},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-missing-fb",
                },
            },
            {
                "trace": {
                    "span_id": "child_missing_fb",
                    "parent_id": "root_missing_fb",
                },
                "record": {"name": "retriever"},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-missing-fb",
                },
            },
            {
                "trace": {"span_id": "root_empty_fb", "parent_id": ""},
                "record": {"name": "root", "parent_span_id": ""},
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: (
                        SpanAttributes.SpanType.RECORD_ROOT
                    ),
                    SpanAttributes.RECORD_ID: "rec-empty-fb",
                },
            },
            {
                "trace": {"span_id": "child_empty_fb", "parent_id": ""},
                "record": {
                    "name": "retriever",
                    "parent_span_id": "root_empty_fb",
                },
                "record_attributes": {
                    SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RETRIEVAL,
                    SpanAttributes.RECORD_ID: "rec-empty-fb",
                },
            },
        ])
        mock_app.connector.get_events.return_value = with_empty_fallbacks
        unprocessed = evaluator._get_record_id_to_unprocessed_events(None, None)
        self.assertEqual(
            {"rec-missing-fb", "rec-empty-fb"}, set(unprocessed.keys())
        )
        missing_fb_parents = {
            row["trace"]["span_id"]: row["trace"]["parent_id"]
            for _, row in unprocessed["rec-missing-fb"].iterrows()
        }
        self.assertIsNone(missing_fb_parents["root_missing_fb"])
        self.assertEqual(
            "root_missing_fb", missing_fb_parents["child_missing_fb"]
        )
        empty_fb_parents = {
            row["trace"]["span_id"]: row["trace"]["parent_id"]
            for _, row in unprocessed["rec-empty-fb"].iterrows()
        }
        self.assertIsNone(empty_fb_parents["root_empty_fb"])
        self.assertEqual("root_empty_fb", empty_fb_parents["child_empty_fb"])

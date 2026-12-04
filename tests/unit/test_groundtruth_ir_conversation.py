"""IR metrics must score a retrieval against its own conversation's ground truth."""

import math

import pytest
from trulens.feedback import groundtruth as feedback_groundtruth
from trulens.feedback.dummy import provider as dummy_provider


def _callable_ground_truth(query, conversation_id=None):
    assert query == "preferences?"
    chunks = {
        "dark": [("User prefers dark mode", 1)],
        "light": [("User prefers light mode", 1)],
    }
    if conversation_id is None:
        return chunks["dark"] + chunks["light"]
    return chunks.get(conversation_id, [])


@pytest.fixture
def agreement():
    return feedback_groundtruth.GroundTruthAgreement(
        ground_truth=[
            {
                "query": "preferences?",
                "conversation_id": "dark",
                "expected_chunks": [{"text": "User prefers dark mode"}],
            },
            {
                "query": "preferences?",
                "conversation_id": "light",
                "expected_chunks": [{"text": "User prefers light mode"}],
            },
        ],
        provider=dummy_provider.DummyProvider(),
    )


@pytest.mark.parametrize(
    "metric_name",
    ["ndcg_at_k", "precision_at_k", "recall_at_k", "mrr", "ir_hit_rate"],
)
def test_ir_metrics_use_only_the_requested_conversation(agreement, metric_name):
    metric = getattr(agreement, metric_name)
    retrieved = ["User prefers dark mode"]

    assert metric("preferences?", retrieved, conversation_id="dark") == 1.0
    assert metric("preferences?", retrieved, conversation_id="light") == 0.0
    assert math.isnan(
        metric("preferences?", retrieved, conversation_id="unknown")
    )


def test_unscoped_recall_keeps_existing_aggregate_behavior(agreement):
    assert (
        agreement.recall_at_k("preferences?", ["User prefers dark mode"]) == 0.5
    )


@pytest.mark.parametrize(
    "metric_name",
    ["ndcg_at_k", "precision_at_k", "recall_at_k", "mrr", "ir_hit_rate"],
)
def test_ir_metrics_default_to_instance_conversation_id(agreement, metric_name):
    scoped = feedback_groundtruth.GroundTruthAgreement(
        ground_truth=agreement.ground_truth,
        provider=dummy_provider.DummyProvider(),
        conversation_id="dark",
    )
    metric = getattr(scoped, metric_name)
    retrieved = ["User prefers dark mode"]

    assert metric("preferences?", retrieved) == 1.0
    assert metric("preferences?", retrieved, conversation_id="light") == 0.0


def test_callable_ground_truth_receives_conversation_id():
    agreement = feedback_groundtruth.GroundTruthAgreement(
        ground_truth=_callable_ground_truth,
        provider=dummy_provider.DummyProvider(),
    )

    assert (
        agreement.recall_at_k(
            "preferences?", ["User prefers dark mode"], conversation_id="dark"
        )
        == 1.0
    )
    assert (
        agreement.recall_at_k(
            "preferences?", ["User prefers dark mode"], conversation_id="light"
        )
        == 0.0
    )


def test_callable_ground_truth_uses_instance_conversation_id():
    agreement = feedback_groundtruth.GroundTruthAgreement(
        ground_truth=_callable_ground_truth,
        provider=dummy_provider.DummyProvider(),
        conversation_id="dark",
    )

    assert (
        agreement.recall_at_k("preferences?", ["User prefers dark mode"]) == 1.0
    )
    assert (
        agreement.recall_at_k(
            "preferences?", ["User prefers dark mode"], conversation_id="light"
        )
        == 0.0
    )

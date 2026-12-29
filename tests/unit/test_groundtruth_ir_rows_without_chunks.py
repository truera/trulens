"""A ground truth row without `expected_chunks` must not break the IR metrics.

`expected_chunks` is optional in a ground truth row. A row can leave the key
out, set it to None, or hold NaN in a DataFrame cell. Each of these used to
raise for every query, because the lookup read the chunks of every row before
it checked the query.
"""

import numpy as np
import pandas as pd
import pytest
from trulens.feedback import groundtruth as feedback_groundtruth
from trulens.feedback.dummy import provider as dummy_provider

METHODS = ["ir_hit_rate", "ndcg_at_k", "precision_at_k", "recall_at_k", "mrr"]
RETRIEVED = ["AI is the future."]
IR_ROW = {
    "query": "what is AI?",
    "expected_response": "Artificial Intelligence",
    "expected_chunks": [{"text": "AI is the future."}],
}
ANSWER_ROW = {"query": "hello", "expected_response": "greeting"}

GROUND_TRUTHS = {
    "key left out": lambda: [IR_ROW, ANSWER_ROW],
    "None": lambda: [IR_ROW, {**ANSWER_ROW, "expected_chunks": None}],
    "NaN": lambda: [IR_ROW, {**ANSWER_ROW, "expected_chunks": float("nan")}],
    "pandas NA": lambda: [IR_ROW, {**ANSWER_ROW, "expected_chunks": pd.NA}],
    "empty list": lambda: [IR_ROW, {**ANSWER_ROW, "expected_chunks": []}],
    "DataFrame with an empty cell": lambda: pd.DataFrame([IR_ROW, ANSWER_ROW]),
    "DataFrame with a None cell": lambda: pd.DataFrame({
        "query": [IR_ROW["query"], ANSWER_ROW["query"]],
        "expected_chunks": [IR_ROW["expected_chunks"], None],
    }),
}


def _agreement(ground_truth):
    return feedback_groundtruth.GroundTruthAgreement(
        ground_truth=ground_truth,
        provider=dummy_provider.DummyProvider(),
    )


@pytest.fixture(params=list(GROUND_TRUTHS), ids=list(GROUND_TRUTHS))
def agreement(request):
    return _agreement(GROUND_TRUTHS[request.param]())


@pytest.mark.parametrize("method", METHODS)
def test_a_query_with_chunks_still_scores(agreement, method):
    assert getattr(agreement, method)("what is AI?", RETRIEVED) == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_a_query_without_chunks_is_nan(agreement, method):
    # The same result as for a query that is not in the golden set.
    assert np.isnan(getattr(agreement, method)("hello", RETRIEVED))
    assert np.isnan(getattr(agreement, method)("unknown query", RETRIEVED))


@pytest.mark.parametrize("method", METHODS)
def test_chunks_of_another_query_are_not_read(method):
    # The other row does not hold a list of chunks at all.
    agreement = _agreement([IR_ROW, {**ANSWER_ROW, "expected_chunks": 3}])
    assert getattr(agreement, method)("what is AI?", RETRIEVED) == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_chunks_in_one_of_two_rows_of_a_query_are_used(method):
    agreement = _agreement([
        {"query": "what is AI?", "expected_response": "AI"},
        IR_ROW,
    ])
    assert getattr(agreement, method)("what is AI?", RETRIEVED) == 1.0


@pytest.mark.parametrize("method", METHODS)
def test_chunks_in_a_numpy_array_still_score(method):
    # A list column read from Parquet comes back as a NumPy array.
    chunks = [{"text": "AI is the future."}, {"text": "AI is a tool."}]
    agreement = _agreement([
        {
            "query": "what is AI?",
            "expected_chunks": np.array(chunks, dtype=object),
        },
        ANSWER_ROW,
    ])
    retrieved = [chunk["text"] for chunk in chunks]
    assert getattr(agreement, method)("what is AI?", retrieved) == 1.0

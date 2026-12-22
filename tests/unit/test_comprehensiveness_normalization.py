"""Tests for how comprehensiveness_with_cot_reasons normalizes key point ratings."""

from typing import ClassVar, List, Optional

import pytest
from trulens.feedback import llm_provider


class _StubProvider(llm_provider.LLMProvider):
    """Returns canned key point assessments, one rating per key point."""

    model_config: ClassVar[dict] = {"extra": "allow"}

    def __init__(self, ratings: List[int]):
        super().__init__(endpoint=None, model_engine="mock-model")
        self._ratings = ratings

    def _create_chat_completion(self, *args, **kwargs) -> str:
        raise AssertionError("no judge call expected")

    def _generate_key_points(self, source: str, temperature: float = 0.0):
        return "\n".join(f"Point {i}." for i in range(len(self._ratings)))

    def _assess_key_point_inclusion(
        self,
        key_points: str,
        summary: str,
        min_score_val: int = 0,
        max_score_val: int = 3,
        criteria: Optional[str] = None,
        additional_instructions: Optional[str] = None,
        temperature: float = 0.0,
    ) -> List[str]:
        return [
            f"Score: {r}\nCriteria: point\nSupporting Evidence: x"
            for r in self._ratings
        ]


@pytest.mark.parametrize(
    "ratings,min_score_val,max_score_val,expected",
    [
        ([3, 3], 0, 3, 1.0),
        ([0, 3], 0, 3, 0.5),
        ([4, 4], 1, 4, 1.0),
        ([1, 1], 1, 4, 0.0),
        ([1, 4], 1, 4, 0.5),
    ],
)
def test_ratings_are_normalized_against_the_configured_scale(
    ratings, min_score_val, max_score_val, expected
):
    provider = _StubProvider(ratings)

    score, _ = provider.comprehensiveness_with_cot_reasons(
        source="source text",
        summary="summary text",
        min_score_val=min_score_val,
        max_score_val=max_score_val,
    )

    assert score == pytest.approx(expected)
    assert 0.0 <= score <= 1.0

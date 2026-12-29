import asyncio

import pytest
from trulens.core.utils import pace as pace_utils


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seconds_per_period": 60.0, "rpm": -60.0},
        {"seconds_per_period": 60.0, "rpm": 0.0},
        {"seconds_per_period": 60.0, "marks_per_second": -1.0},
        {"seconds_per_period": 60.0, "marks_per_second": float("inf")},
        {"seconds_per_period": 60.0, "marks_per_second": float("nan")},
        {"seconds_per_period": -60.0, "marks_per_second": 1.0},
        {"seconds_per_period": 0.0, "marks_per_second": 1.0},
        {"seconds_per_period": float("inf"), "marks_per_second": 1.0},
        {"seconds_per_period": float("nan"), "marks_per_second": 1.0},
    ],
)
def test_pace_rejects_non_positive_or_non_finite_rate(kwargs):
    with pytest.raises(ValueError, match="positive and finite"):
        pace_utils.Pace(**kwargs)


def test_pace_accepts_valid_rate():
    pace = pace_utils.Pace(seconds_per_period=60.0, rpm=120.0)
    assert pace.max_marks == 120
    assert pace.mark() >= 0.0


def test_pace_amark_accepts_valid_rate():
    pace = pace_utils.Pace(seconds_per_period=60.0, marks_per_second=2.0)
    assert asyncio.run(pace.amark()) >= 0.0

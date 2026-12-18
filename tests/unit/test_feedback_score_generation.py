"""
Test suites meant for testing the reliability and robustness of the regex
pattern matching of feedback scores from LLM responses.
"""

import pytest
from trulens.feedback import generated as feedback_generated

test_data = [
    ("The relevance score is 7.", 7),
    ("I rate this an 8 out of 10.", 8),
    ("In the range of 0-10, I give this a 9.", 9),
    ("This should be a 10!", 10),
    ("The score is 5", 5),
    ("A perfect score: 10.", 10),
    ("Irrelevant text 123 Main Street.", None),
    ("Score: 9.", 9),
    ("7", 7),
    ("This deserves a 6, I believe.", 6),
    ("Not relevant. Score: 0.", 0),
    ("Some text here. Score: 10.0", 10.0),
    ("Score: 4.5", 4.5),
    ("Score is 8.333", 8.333),
]


@pytest.mark.parametrize("test_input,expected", test_data)
def test_re_0_10_rating(test_input, expected):
    """Check that re_0_10_rating can extract the correct score from a string."""

    try:
        result = feedback_generated.re_0_10_rating(test_input)
    except feedback_generated.ParseError:
        result = None

    assert result == expected, (
        f"Failed on {test_input}: expected {expected}, got {result}"
    )


# A judge that states its own scale before answering used to have those bounds
# read as candidate ratings, so the minimum was returned instead of the rating.
scale_statement_data = [
    ("On a scale of 0 to 10, I rate this 8", 8),
    ("Using a 0 to 10 scale, the answer deserves a 7.", 7),
    ("Rate from 0-10. Score: 9", 9),
    ("Between 0 and 10, this is a 6.", 6),
    ("Scoring 0 through 10, I give it a 4.", 4),
    ("Legend: 0 = irrelevant, 10 = perfect. I give this a 8.", 8),
]


@pytest.mark.parametrize("test_input,expected", scale_statement_data)
def test_re_0_10_rating_ignores_a_stated_scale(test_input, expected):
    """The stated bounds are not candidate ratings."""

    result = feedback_generated.re_0_10_rating(test_input)

    assert result == expected, (
        f"Failed on {test_input}: expected {expected}, got {result}"
    )


configured_scale_data = [
    ("On a scale of 0 to 3, I rate this 3", 3),
    ("Score 0-3: the context is fully relevant, so 3", 3),
    ("Rating scale 0 to 3. My rating: 2", 2),
    ("Given the criteria (0 = irrelevant, 3 = highly relevant), I give 3", 3),
]


@pytest.mark.parametrize("test_input,expected", configured_scale_data)
def test_re_configured_rating_ignores_a_stated_scale(test_input, expected):
    """Same, on the 0-3 scale re_configured_rating defaults to."""

    result = feedback_generated.re_configured_rating(test_input)

    assert result == expected, (
        f"Failed on {test_input}: expected {expected}, got {result}"
    )


# Raised in review on #2726: when stripping the scale leaves MORE than one candidate,
# the old code fell back to the un-stripped string and re-injected the bounds, so the
# floor won anyway. The stripped text is now used consistently.
multi_candidate_data = [
    ("scale of 0 to 3, I give 2 or 3", 2),
    ("Rating 0 to 3: between 2 and 3, call it 3", 2),
]


@pytest.mark.parametrize("test_input,expected", multi_candidate_data)
def test_re_configured_rating_stripped_text_used_throughout(
    test_input, expected
):
    """The stated bounds do not come back when several candidates remain."""

    result = feedback_generated.re_configured_rating(test_input)

    assert result == expected, (
        f"Failed on {test_input}: expected {expected}, got {result}"
    )


# Raised in review on #3008: a rating outside the stated scale fell back to the whole
# string, so the stated bounds came back and the floor won.
out_of_range_after_scale_data = [
    ("Rating (0-3): -1", 0, 3),
    ("On a scale of 0 to 3, I rate this 5", 0, 3),
]


@pytest.mark.parametrize(
    "test_input,min_score_val,max_score_val", out_of_range_after_scale_data
)
def test_re_configured_rating_raises_on_out_of_range_rating_after_scale(
    test_input, min_score_val, max_score_val
):
    """The stated bounds are not read when the rating is out of range."""

    with pytest.raises(feedback_generated.ParseError):
        feedback_generated.re_configured_rating(
            test_input, min_score_val, max_score_val
        )


# Raised in review on #3008: a stated scale with no rating after it fell back to
# the whole string, so its bounds came back and the floor won.
no_rating_after_scale_data = [
    ("On a scale of 0 to 3, the answer is excellent.", 0, 3),
    ("Rating: 0 to 3", 0, 3),
    ("0 = irrelevant, 3 = highly relevant. The answer is excellent.", 0, 3),
    ("Legend: 0 = bad, 3 = good", 0, 3),
]


@pytest.mark.parametrize(
    "test_input,min_score_val,max_score_val", no_rating_after_scale_data
)
def test_re_configured_rating_raises_when_only_a_scale_is_stated(
    test_input, min_score_val, max_score_val
):
    """The bounds of a stated scale are not a rating."""

    with pytest.raises(feedback_generated.ParseError):
        feedback_generated.re_configured_rating(
            test_input, min_score_val, max_score_val
        )


def test_re_configured_rating_reads_a_legend_only_answer():
    """A judge that answers with a legend entry still gives that rating."""

    assert feedback_generated.re_configured_rating("3 = highly relevant") == 3


out_of_data = [
    ("The rating is 1 out of 3.", 1),
]


@pytest.mark.parametrize("test_input,expected", out_of_data)
def test_re_configured_rating_keeps_out_of_phrasing(test_input, expected):
    """ "N out of M" is not a scale statement and keeps its existing handling."""

    result = feedback_generated.re_configured_rating(test_input)

    assert result == expected, (
        f"Failed on {test_input}: expected {expected}, got {result}"
    )


# The minus sign belongs to the number, so "-2" is out of range and not a 2.
signed_data = [
    ("Rating: -2", 0, 3, None),
    ("Score: 3 (-1 for repetition)", 0, 3, 3),
    ("-1", -1, 1, -1),
    # A date is not a rating, so its "-10" month is not read as 10.
    ("2026-10-27", 0, 10, None),
    # In "3-1" the "-1" is out of range, so it is not read as 1.
    ("3-1", 0, 10, 3),
]


@pytest.mark.parametrize(
    "test_input,min_score_val,max_score_val,expected", signed_data
)
def test_re_configured_rating_keeps_the_sign(
    test_input, min_score_val, max_score_val, expected
):
    """A negative integer is not read as its absolute value."""

    try:
        result = feedback_generated.re_configured_rating(
            test_input, min_score_val, max_score_val
        )
    except feedback_generated.ParseError:
        result = None

    assert result == expected, (
        f"Failed on {test_input}: expected {expected}, got {result}"
    )

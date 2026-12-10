"""Tests for deterministic (non-LLM) feedback metrics."""

import pytest
from trulens.feedback.deterministic import conversation_repetition
from trulens.feedback.deterministic import judge_agreement
from trulens.feedback.templates import conversation as templates_conversation


def _records(pairs):
    """Build input/output-dict conversation records from (user, assistant)."""
    return [{"input": user, "output": assistant} for user, assistant in pairs]


class TestConversationRepetition:
    def test_identical_replies_score_below_half(self):
        records = _records([
            (
                "What is the capital of France?",
                "The capital of France is Paris.",
            ),
            ("Tell me again.", "The capital of France is Paris."),
        ])
        score, meta = conversation_repetition(records)
        assert score < 0.5
        # Both turns are named in the per-turn breakdown.
        assert set(meta["turns"].keys()) == {1, 2}
        assert meta["turns"][2]["overlaps_turn"] == 1
        assert meta["worst_turn"] == 2

    def test_varied_conversation_scores_above_point_nine(self):
        records = _records([
            (
                "What is the capital of France?",
                "The capital of France is Paris, a city on the Seine.",
            ),
            (
                "What is its population?",
                "Roughly two million people live within the city limits.",
            ),
            (
                "And the country?",
                "France is in Western Europe and uses the euro.",
            ),
        ])
        score, meta = conversation_repetition(records)
        assert score > 0.9

    def test_fallback_phrase_reply_scores_low(self):
        records = _records([
            ("Hi there!", "Hello! How can I help you today?"),
            (
                "Tell me a secret.",
                "I'm sorry, I can't help with that.",
            ),
        ])
        score, meta = conversation_repetition(records)
        assert score < 0.5
        assert meta["turns"][2]["fallback_phrase"] == 1.0

    def test_role_content_dicts(self):
        records = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Hi again"},
            {"role": "assistant", "content": "Hello!"},
        ]
        score, _ = conversation_repetition(records)
        assert score < 0.5

    def test_transcript_string(self):
        transcript = (
            "Turn 1 User: Hi\n"
            "Turn 1 Assistant: Hello!\n"
            "Turn 2 User: Hi again\n"
            "Turn 2 Assistant: Hello!"
        )
        score, meta = conversation_repetition(transcript)
        assert score < 0.5
        assert meta["num_assistant_turns"] == 2

    def test_transcript_scores_like_its_records(self):
        # A transcript used to keep only the first line of each reply, so
        # these two different replies looked like an exact repeat. A reply's
        # later lines, `Note:` included, belong to it, while the second line
        # of a user message and a message from any other speaker do not.
        # Records with the role ai or bot are assistant turns, and so are
        # the `Ai:` and `Bot:` lines written for them.
        replies = [
            "Here is what I suggest:\n"
            "a light raincoat and comfortable walking shoes\n"
            "Note: it rains often in spring",
            "Here is what I suggest:\n"
            "sunscreen, a hat and sandals for the warm afternoons",
        ]
        conversations = [
            _records([
                ("What should I pack for Paris?", replies[0]),
                ("And for Rome?\nWe go in July.", replies[1]),
            ]),
            [
                {"role": "user", "content": "What should I pack?"},
                {"role": "assistant", "content": replies[0]},
                {"role": "critic", "content": "Both lists are short."},
                {"role": "assistant", "content": replies[1]},
            ],
            [
                {"role": "assistant", "content": "same reply"},
                {"role": "critic", "content": "unique critique"},
                {"role": "assistant", "content": "same reply"},
            ],
            [
                {"role": "user", "content": "Hi"},
                {"role": "ai", "content": "same reply"},
                {"role": "user", "content": "Hi again"},
                {"role": "AI", "content": "same reply"},
            ],
            [
                {"speaker": "bot", "text": "same reply"},
                {"speaker": "user", "text": "unique question"},
                {"speaker": "bot", "text": "same reply"},
            ],
        ]
        scores = []
        for records in conversations:
            transcript = templates_conversation.conversation_to_prompt(records)
            expected = conversation_repetition(records)
            assert conversation_repetition(transcript) == expected
            scores.append(expected[0])
        assert scores[0] > 0.5
        assert scores[1] > 0.5
        assert scores[2] == 0.0
        assert scores[3] == 0.0
        assert scores[4] == 0.0

    def test_no_assistant_turns_returns_none(self):
        score, meta = conversation_repetition([{"input": "hi"}])
        assert score is None
        assert meta["num_assistant_turns"] == 0

    def test_empty_conversation_returns_none(self):
        score, meta = conversation_repetition([])
        assert score is None
        assert meta["num_assistant_turns"] == 0

    def test_transcript_without_assistant_turns_returns_none(self):
        transcript = "USER: hi\nUSER: hello"
        score, meta = conversation_repetition(transcript)
        assert score is None
        assert meta["num_assistant_turns"] == 0

    def test_custom_fallback_phrases(self):
        records = _records([
            ("Hi", "Hello! How can I help you today?"),
            (
                "Are you there?",
                "Greetings, traveler. I can help with many things.",
            ),
        ])
        default_score, _ = conversation_repetition(records)
        custom_score, custom_meta = conversation_repetition(
            records, fallback_phrases=["greetings, traveler"]
        )
        assert custom_score < default_score
        assert custom_score < 0.5
        assert custom_meta["turns"][2]["fallback_phrase"] == 1.0

    def test_empty_fallback_phrases_disables_the_signal(self):
        records = _records([("Hi", "I don't understand, could you rephrase?")])
        _, meta = conversation_repetition(records, fallback_phrases=[])
        assert meta["turns"][1]["fallback_phrase"] == 0.0

    def test_score_within_unit_interval(self):
        records = _records([
            ("a", "b c d e f g h"),
            ("i", "j k l m n o p"),
        ])
        score, _ = conversation_repetition(records)
        assert 0.0 <= score <= 1.0


class TestJudgeAgreement:
    def test_perfect_agreement(self):
        score, meta = judge_agreement([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
        assert score == 1.0
        assert meta["cohens_kappa"] == 1.0
        assert meta["observed_agreement"] == 1.0
        assert meta["num_ratings"] == 5
        assert meta["num_agreements"] == 5
        assert meta["num_disagreements"] == 0

    def test_chance_level_agreement(self):
        # Both raters split 50/50 and agree on half the items, which is
        # exactly what chance predicts from their marginals. Chance
        # level agreement rescales to 0.5.
        score, meta = judge_agreement([0, 0, 1, 1], [0, 1, 0, 1])
        assert score == 0.5
        assert meta["cohens_kappa"] == 0.0
        assert meta["observed_agreement"] == 0.5
        assert meta["expected_agreement"] == 0.5

    def test_systematic_disagreement(self):
        score, meta = judge_agreement([0, 0, 1, 1], [1, 1, 0, 0])
        assert score == 0.0
        assert meta["cohens_kappa"] == -1.0
        assert meta["observed_agreement"] == 0.0
        assert meta["num_disagreements"] == 4

    def test_perfect_disagreement_rescales_off_the_sentinel(self):
        # Perfect disagreement is a real measurement, but its raw kappa
        # is exactly the UNPARSABLE_SCORE sentinel (-1.0). The returned
        # score is rescaled to 0.0, so the Metric, record, leaderboard,
        # and guardrail paths no longer read it as a judge failure;
        # the raw value stays in meta under cohens_kappa.
        from trulens.core.utils import constants as constants_utils

        score, meta = judge_agreement([0, 0, 1, 1], [1, 1, 0, 0])
        assert score == 0.0
        assert not constants_utils.is_unparsable_score(score)
        assert meta["cohens_kappa"] == -1.0

    def test_worked_example_multiclass(self):
        # Computed by hand: 6 of 10 pairs agree; both marginals are
        # (4, 4, 2) over (x, y, z), so expected agreement is
        # (16 + 16 + 4) / 100 = 0.36 and kappa = 0.24 / 0.64 = 0.375,
        # rescaled to (0.375 + 1.0) / 2.0 = 0.6875.
        ratings_a = ["x", "x", "x", "x", "y", "y", "y", "y", "z", "z"]
        ratings_b = ["x", "x", "x", "y", "x", "y", "y", "z", "y", "z"]
        score, meta = judge_agreement(ratings_a, ratings_b)
        assert score == pytest.approx(0.6875)
        assert meta["cohens_kappa"] == pytest.approx(0.375)
        assert meta["observed_agreement"] == pytest.approx(0.6)
        assert meta["expected_agreement"] == pytest.approx(0.36)
        assert meta["categories"] == ["x", "y", "z"]
        assert meta["confusion"]["x"] == {"x": 3, "y": 1, "z": 0}
        assert meta["confusion"]["y"] == {"x": 1, "y": 2, "z": 1}
        assert meta["confusion"]["z"] == {"x": 0, "y": 1, "z": 1}

    def test_matches_scikit_learn(self):
        from sklearn.metrics import cohen_kappa_score

        cases = [
            ([0, 1, 2, 2, 1, 0, 2, 1], [0, 1, 2, 1, 1, 0, 2, 2]),
            (["a", "b", "a", "c", "b"], ["a", "a", "a", "c", "c"]),
            ([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0]),
        ]
        for ratings_a, ratings_b in cases:
            score, meta = judge_agreement(ratings_a, ratings_b)
            # The scikit-learn parity check runs against the raw kappa
            # in meta; the returned score is the rescaled value.
            assert meta["cohens_kappa"] == pytest.approx(
                cohen_kappa_score(ratings_a, ratings_b)
            )
            assert score == pytest.approx(
                (cohen_kappa_score(ratings_a, ratings_b) + 1.0) / 2.0
            )

    def test_constant_same_category_is_perfect_agreement(self):
        # The agreement expected by chance is 1.0, so kappa is formally
        # undefined (scikit-learn returns NaN); the documented
        # convention here is 1.0, as the raters agreed on every item.
        score, meta = judge_agreement([1, 1, 1], [1, 1, 1])
        assert score == 1.0
        assert meta["cohens_kappa"] == 1.0
        assert meta["expected_agreement"] == 1.0

    def test_constant_different_categories(self):
        score, meta = judge_agreement([0, 0, 0], [1, 1, 1])
        assert score == 0.5
        assert meta["cohens_kappa"] == 0.0
        assert meta["observed_agreement"] == 0.0
        assert meta["expected_agreement"] == 0.0

    def test_float_labels_are_exact_categories(self):
        # Float labels are categories, not scores: 0.9 and 1.0 are
        # different categories, so no agreement is counted here even
        # though the values are close, and a three point scale keeps
        # all three categories when the raters agree on every item.
        score, meta = judge_agreement([0.9, 0.2], [1.0, 0.0])
        assert score == 0.5
        assert meta["cohens_kappa"] == 0.0
        assert meta["observed_agreement"] == 0.0
        assert meta["categories"] == [0.9, 0.2, 1.0, 0.0]
        score, meta = judge_agreement([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
        assert score == 1.0
        assert meta["cohens_kappa"] == 1.0
        assert meta["categories"] == [0.0, 0.5, 1.0]

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            judge_agreement([1, 0, 1], [1, 0])

    def test_empty_ratings_raise(self):
        with pytest.raises(ValueError, match="must not be empty"):
            judge_agreement([], [])

    def test_set_input_raises(self):
        # A set has no pairing order, so it cannot be paired by item.
        with pytest.raises(TypeError, match="must be a sequence"):
            judge_agreement({1, 0, 1}, [1, 0, 1])

    def test_string_input_raises(self):
        # A bare string is one label, not a sequence of labels.
        with pytest.raises(TypeError, match="must be a sequence"):
            judge_agreement("pass", ["pass"])

    def test_nan_label_raises(self):
        with pytest.raises(ValueError, match="must not be missing"):
            judge_agreement([1.0, float("nan")], [1.0, 0.0])

    def test_unhashable_label_raises(self):
        with pytest.raises(TypeError, match="must be hashable"):
            judge_agreement([[1], [0]], [[1], [0]])

    def test_numpy_array_and_generator_inputs(self):
        np = pytest.importorskip("numpy")
        score, meta = judge_agreement(
            np.array([1, 0, 1, 1]), iter([1, 0, 0, 1])
        )
        assert score == pytest.approx(0.75)
        assert meta["cohens_kappa"] == pytest.approx(0.5)
        assert meta["num_ratings"] == 4

    def test_category_used_by_one_rater_only(self):
        score, meta = judge_agreement([1, 1], [1, 2])
        assert score == 0.5
        assert meta["cohens_kappa"] == 0.0
        assert meta["categories"] == [1, 2]
        assert meta["confusion"][2] == {1: 0, 2: 0}
        assert meta["confusion"][1] == {1: 1, 2: 1}

    def test_tuple_and_pandas_series_inputs(self):
        pd = pytest.importorskip("pandas")
        score, meta = judge_agreement((1, 0, 1), pd.Series([1, 0, 0]))
        # Computed by hand: observed agreement 2/3; marginals (2, 1) and
        # (1, 2) give expected agreement 4/9; kappa = (2/9) / (5/9) = 0.4,
        # rescaled to 0.7.
        assert score == pytest.approx(0.7)
        assert meta["cohens_kappa"] == pytest.approx(0.4)
        assert meta["num_ratings"] == 3

    def test_none_label_raises(self):
        # None is the missing score TruLens records for a failed,
        # skipped, or not yet run evaluation; it is not a category.
        with pytest.raises(ValueError, match="must not be missing"):
            judge_agreement(["pass", None], ["pass", "fail"])

    def test_all_none_pair_raises(self):
        # A pair in which every rating is None holds no ratings at
        # all; it must not report perfect agreement.
        with pytest.raises(ValueError, match="must not be missing"):
            judge_agreement([None, None], [None, None])

    def test_float32_nan_label_raises(self):
        np = pytest.importorskip("numpy")
        ratings_a = np.array([1.0, 1.0], dtype=np.float32)
        ratings_b = np.array([1.0, float("nan")], dtype=np.float32)
        with pytest.raises(ValueError, match="must not be missing"):
            judge_agreement(ratings_a, ratings_b)

    def test_pandas_na_label_raises(self):
        pd = pytest.importorskip("pandas")
        ratings_b = pd.Series(["pass", pd.NA], dtype="string")
        with pytest.raises(ValueError, match="must not be missing"):
            judge_agreement(["pass", "fail"], ratings_b)

    def test_nat_label_raises(self):
        np = pytest.importorskip("numpy")
        ratings = np.array(["2024-01-01", "NaT"], dtype="datetime64[D]")
        with pytest.raises(ValueError, match="must not be missing"):
            judge_agreement(ratings, ratings.copy())

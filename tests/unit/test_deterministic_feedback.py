"""Tests for deterministic (non-LLM) feedback metrics."""

from trulens.feedback.deterministic import conversation_repetition
from trulens.feedback.deterministic import tool_argument_validity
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


def test_tool_argument_validity_excludes_unknown_schemas():
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }
    calls = [
        {"span_id": "one", "name": "search", "arguments": {"query": "a"}},
        {"span_id": "two", "name": "search", "arguments": {}},
        {
            "span_id": "three",
            "name": "search",
            "arguments": {"query": "c"},
        },
        {"span_id": "unknown", "name": "other", "arguments": {}},
    ]

    score, meta = tool_argument_validity(calls, {"search": schema})

    assert score == 2 / 3
    assert meta["num_calls_with_known_schema"] == 3
    assert meta["num_valid_calls"] == 2
    assert meta["invalid_calls"][0]["span_id"] == "two"
    assert "query" in meta["invalid_calls"][0]["errors"][0]


def test_tool_argument_validity_excludes_conflicting_schemas_in_either_order():
    object_schema = {"type": "object"}
    string_schema = {"type": "string"}
    calls = [{"name": "search"}, {"name": "other"}]
    for first, second in (
        (object_schema, string_schema),
        (string_schema, object_schema),
    ):
        score, meta = tool_argument_validity(
            calls,
            [
                {"search": first, "other": object_schema},
                {"search": second},
                {"search": first},
            ],
        )
        assert score == 1.0
        assert meta["num_calls_with_known_schema"] == 1
        assert meta["invalid_calls"] == []
        assert meta["schema_errors"] == [
            {"name": "search", "error": "Conflicting recorded schemas."}
        ]


def test_tool_argument_validity_allows_identical_duplicate_schemas():
    score, meta = tool_argument_validity(
        [{"name": "search"}],
        [
            {"search": {"type": "object", "properties": {}}},
            {"search": {"properties": {}, "type": "object"}},
        ],
    )
    assert score == 1.0
    assert meta["num_calls_with_known_schema"] == 1
    assert meta["schema_errors"] == []


def test_tool_argument_validity_excludes_all_calls_for_failed_schema():
    definitions = {
        "search": {
            "type": "object",
            "properties": {"query": {"$ref": "#/$defs/missing"}},
        },
        "other": {"type": "object"},
    }
    calls = [
        {"name": "search", "span_id": "initial-valid", "arguments": {}},
        {"name": "search", "span_id": "initial-invalid", "arguments": "bad"},
        {
            "name": "search",
            "span_id": "broken-ref",
            "arguments": {"query": "x"},
        },
        {"name": "other", "span_id": "unaffected", "arguments": "not-json"},
    ]
    for ordered_calls in (calls, list(reversed(calls))):
        score, meta = tool_argument_validity(ordered_calls, definitions)
        assert score == 0.0
        assert meta["num_calls_with_known_schema"] == 1
        assert meta["num_valid_calls"] == 0
        assert [call["span_id"] for call in meta["invalid_calls"]] == [
            "unaffected"
        ]
        assert [error["name"] for error in meta["schema_errors"]] == ["search"]


def test_tool_argument_validity_reports_malformed_schemas():
    calls = [
        {"span_id": "bad-type", "name": "bad_type", "arguments": {}},
        {"span_id": "bad-ref", "name": "bad_ref", "arguments": {}},
        {"span_id": "valid", "name": "valid", "arguments": {}},
    ]
    definitions = {
        "bad_type": {"type": "nope"},
        "bad_ref": {"$ref": "#/definitions/missing"},
        "valid": {"type": "object"},
    }

    score, meta = tool_argument_validity(calls, definitions)

    assert score == 1.0
    assert meta["num_calls_with_known_schema"] == 1
    assert meta["num_valid_calls"] == 1
    assert {error["name"] for error in meta["schema_errors"]} == {
        "bad_type",
        "bad_ref",
    }


def test_tool_argument_validity_does_not_round_invalid_calls_to_one():
    schema = {"type": "object"}
    calls = [{"name": "tool", "arguments": {}} for _ in range(299)] + [
        {"name": "tool", "arguments": "not-json"}
    ]

    score, meta = tool_argument_validity(calls, {"tool": schema})

    assert score == 299 / 300
    assert score < 1.0
    assert meta["num_calls_with_known_schema"] == 300
    assert meta["num_valid_calls"] == 299
    assert len(meta["invalid_calls"]) == 1


def test_tool_argument_validity_normalizes_missing_no_parameter_arguments():
    calls = [
        {"span_id": "none", "name": "no_args", "arguments": None},
        {"span_id": "empty", "name": "no_args", "arguments": ""},
        {"span_id": "blank", "name": "no_args", "arguments": "  "},
        {"span_id": "required", "name": "required", "arguments": None},
    ]
    definitions = {
        "no_args": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "required": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }

    score, meta = tool_argument_validity(calls, definitions)

    assert score == 0.75
    assert meta["num_calls_with_known_schema"] == 4
    assert meta["num_valid_calls"] == 3
    assert [call["span_id"] for call in meta["invalid_calls"]] == ["required"]

"""Tests for SchemaValidator with a Pydantic model as the schema."""

import datetime
import enum
import json
import uuid

import pydantic
import pytest
from trulens.feedback import schema_validator as feedback_schema_validator


class Verdict(enum.Enum):
    PASS = "pass"
    FAIL = "fail"


class Answer(pydantic.BaseModel):
    answer: str
    score: float


class StrictReport(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(strict=True)

    verdict: Verdict
    checked_at: datetime.datetime
    run_id: uuid.UUID
    span: tuple[int, int]
    count: int


def _strict_report_json(**overrides) -> str:
    fields = {
        "verdict": "pass",
        "checked_at": "2026-12-01T09:30:00Z",
        "run_id": "6f1c1d1e-0a4b-4c8e-9d2f-3b7a5e6c8d90",
        "span": [3, 17],
        "count": 2,
    }
    fields.update(overrides)
    return json.dumps(fields)


class TestPydanticSchema:
    def test_valid_output_scores_one(self):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json(
            '{"answer": "Paris", "score": 0.9}'
        )
        assert score == 1.0
        assert meta == {"explanation": "Output conforms to the schema."}

    def test_missing_field_scores_zero_and_is_named(self):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json('{"answer": "Paris"}')
        assert score == 0.0
        assert meta["explanation"].startswith(
            "Schema validation failed: score:"
        )

    def test_output_that_is_not_json_scores_zero(self):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json("The answer is Paris.")
        assert score == 0.0
        assert meta["explanation"].startswith("Output is not valid JSON:")

    def test_strict_model_accepts_the_json_forms_of_its_fields(self):
        # JSON has no enum, datetime, UUID or tuple type, so a strict model
        # takes their JSON forms (strings and an array) when it validates
        # JSON text, as Pydantic does here.
        output = _strict_report_json()
        StrictReport.model_validate_json(output)

        validator = feedback_schema_validator.SchemaValidator(
            schema=StrictReport
        )
        score, meta = validator.validate_json(output)
        assert score == 1.0, meta["explanation"]

    @pytest.mark.parametrize(
        "field, value",
        [("count", "2"), ("verdict", "maybe"), ("span", [3, 17, 20])],
    )
    def test_strict_model_still_rejects_a_wrong_value(self, field, value):
        validator = feedback_schema_validator.SchemaValidator(
            schema=StrictReport
        )
        score, meta = validator.validate_json(
            _strict_report_json(**{field: value})
        )
        assert score == 0.0
        # Only the wrong field is reported, not the valid ones next to it.
        explanation = meta["explanation"]
        assert explanation.startswith(f"Schema validation failed: {field}: ")
        assert ";" not in explanation


class TestNonFiniteNumbers:
    # NaN, Infinity and -Infinity are not JSON (RFC 8259, section 6), but
    # `json.loads` reads them unless told not to.
    NON_FINITE = ["NaN", "Infinity", "-Infinity"]

    @pytest.mark.parametrize("token", NON_FINITE)
    def test_pydantic_schema_rejects_a_non_finite_number(self, token):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json(
            f'{{"answer": "Paris", "score": {token}}}'
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{token} is not a valid JSON value"
        }

    @pytest.mark.parametrize("token", NON_FINITE)
    def test_partial_check_rejects_a_non_finite_number(self, token):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json_partial(
            f'{{"answer": "Paris", "score": {token}}}',
            required_keys=["score"],
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{token} is not a valid JSON value"
        }

    @pytest.mark.parametrize("token", NON_FINITE)
    def test_json_schema_dict_rejects_a_non_finite_number(self, token):
        pytest.importorskip("jsonschema")
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "score": {"type": "number"},
            },
            "required": ["answer", "score"],
        }
        validator = feedback_schema_validator.SchemaValidator(schema=schema)
        score, meta = validator.validate_json(
            f'{{"answer": "Paris", "score": {token}}}'
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{token} is not a valid JSON value"
        }

    OVERFLOWING = ["1e999", "-1e400"]

    @pytest.mark.parametrize("literal", OVERFLOWING)
    def test_pydantic_schema_rejects_an_overflowing_number(self, literal):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json(
            f'{{"answer": "Paris", "score": {literal}}}'
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{literal} is out of range for a JSON number"
        }

    @pytest.mark.parametrize("literal", OVERFLOWING)
    def test_partial_check_rejects_an_overflowing_number(self, literal):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json_partial(
            f'{{"answer": "Paris", "score": {literal}}}',
            required_keys=["score"],
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{literal} is out of range for a JSON number"
        }

    @pytest.mark.parametrize("literal", OVERFLOWING)
    def test_json_schema_dict_rejects_an_overflowing_number(self, literal):
        pytest.importorskip("jsonschema")
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "score": {"type": "number"},
            },
            "required": ["answer", "score"],
        }
        validator = feedback_schema_validator.SchemaValidator(schema=schema)
        score, meta = validator.validate_json(
            f'{{"answer": "Paris", "score": {literal}}}'
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{literal} is out of range for a JSON number"
        }

    # The same numbers as 1e400 written out as integers. Pydantic turns them
    # into infinity for a float field.
    OVERFLOWING_INTEGERS = ["1" + "0" * 400, "-1" + "0" * 400]
    OVERFLOWING_INTEGER_IDS = ["10**400", "-10**400"]

    @pytest.mark.parametrize(
        "literal", OVERFLOWING_INTEGERS, ids=OVERFLOWING_INTEGER_IDS
    )
    def test_pydantic_schema_rejects_an_overflowing_integer(self, literal):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json(
            f'{{"answer": "Paris", "score": {literal}}}'
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{literal} is out of range for a JSON number"
        }

    @pytest.mark.parametrize(
        "literal", OVERFLOWING_INTEGERS, ids=OVERFLOWING_INTEGER_IDS
    )
    def test_partial_check_rejects_an_overflowing_integer(self, literal):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, meta = validator.validate_json_partial(
            f'{{"answer": "Paris", "score": {literal}}}',
            required_keys=["score"],
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{literal} is out of range for a JSON number"
        }

    @pytest.mark.parametrize(
        "literal", OVERFLOWING_INTEGERS, ids=OVERFLOWING_INTEGER_IDS
    )
    def test_json_schema_dict_rejects_an_overflowing_integer(self, literal):
        pytest.importorskip("jsonschema")
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "score": {"type": "number"},
            },
            "required": ["answer", "score"],
        }
        validator = feedback_schema_validator.SchemaValidator(schema=schema)
        score, meta = validator.validate_json(
            f'{{"answer": "Paris", "score": {literal}}}'
        )
        assert score == 0.0
        assert meta == {
            "explanation": "Output is not valid JSON: "
            f"{literal} is out of range for a JSON number"
        }

    def test_large_finite_and_exponent_numbers_are_still_valid(self):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, _ = validator.validate_json(
            '{"answer": "Paris", "score": 1.5e300}'
        )
        assert score == 1.0

    def test_the_word_nan_in_a_string_is_still_valid(self):
        validator = feedback_schema_validator.SchemaValidator(schema=Answer)
        score, _ = validator.validate_json('{"answer": "NaN", "score": 0.5}')
        assert score == 1.0

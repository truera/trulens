"""Tests for coding-agent project-rule adherence feedback."""

import json
from unittest import mock

import pytest
from trulens.feedback import llm_provider
from trulens.feedback import output_schemas
from trulens.feedback import templates


class _ResponseEndpoint:
    def __init__(self, response):
        self.response = response
        self.call = None

    def run_in_pace(self, **kwargs):
        self.call = kwargs
        return self.response


def _provider_with_response(response):
    provider = mock.create_autospec(llm_provider.LLMProvider, instance=True)
    provider.endpoint = _ResponseEndpoint(response)
    provider._is_reasoning_model.return_value = False
    provider._build_criteria_with_instructions.side_effect = (
        lambda *, criteria, default_criteria, additional_instructions: (
            default_criteria
        )
    )
    return provider


def test_project_rule_adherence_scores_only_decided_rules() -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(
        evaluations=[
            output_schemas.ProjectRuleEvaluation(
                rule="Run lint before finishing.",
                verdict="violated",
                evidence="No executed lint command appears in the trace.",
                span_ids=[],
                determination="judge",
            ),
            output_schemas.ProjectRuleEvaluation(
                rule="Do not edit secrets/**.",
                verdict="not_applicable",
                evidence=(
                    "The only proposed secrets edit was blocked before "
                    "execution."
                ),
                span_ids=["blocked-span"],
                determination="judge",
            ),
        ]
    )
    provider = _provider_with_response(response)
    trace = json.dumps({
        "spans": [
            {
                "span_id": "edit-span",
                "trulens.coding_agent.native_event": "PostToolUse",
                "trulens.coding_agent.diff": "--- a/src/app.py\n+++ b/src/app.py",
            },
            {
                "span_id": "blocked-span",
                "trulens.coding_agent.native_event": "PreToolUse",
                "gen_ai.tool.call.arguments": {
                    "path": "secrets/token.txt",
                    "content": "would-be edit",
                },
            },
        ]
    })

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Run lint before finishing.\nDo not edit secrets/**.",
            trace=trace,
        )
    )

    assert score == 0.0
    assert reason["followed_count"] == 0
    assert reason["violated_count"] == 1
    assert reason["not_applicable_count"] == 1
    assert reason["scored_rule_count"] == 1
    assert reason["excluded_unexecuted_call_count"] == 1
    assert reason["excluded_unexecuted_span_ids"] == ["blocked-span"]
    assert reason["rules"][0]["determination"] == "judge"


def test_project_rule_adherence_merges_deterministic_checks_after_judging() -> (
    None
):
    required_command = 'pytest -m "not slow"'
    deterministic_rule = (
        f"Run required command containing {required_command!r}."
    )
    response = output_schemas.ProjectRuleAdherenceResponse(evaluations=[])
    provider = _provider_with_response(response)
    trace = json.dumps({
        "spans": [
            {
                "trace": {"span_id": "lint-span"},
                "trulens.coding_agent.native_event": "PostToolUse",
                "gen_ai.tool.call.arguments": {"command": required_command},
                "gen_ai.tool.call.result": "All checks passed!",
            }
        ]
    })

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Run the repository lint command.",
            trace=trace,
            required_commands=[required_command],
        )
    )

    assert score == 1.0
    assert reason["rules"][0]["determination"] == "deterministic"
    evaluation_data = json.loads(
        provider.endpoint.call["messages"][1]["content"].split("\n", 2)[2]
    )
    assert evaluation_data["deterministic_results"] == [
        {
            "rule": deterministic_rule,
            "verdict": "followed",
            "evidence": "The required command ran in spans ['lint-span'].",
            "span_ids": ["lint-span"],
            "determination": "deterministic",
        }
    ]


def test_required_command_match_does_not_depend_on_a_span_id() -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(evaluations=[])
    provider = _provider_with_response(response)
    trace = json.dumps({
        "spans": [
            {
                "trulens.coding_agent.native_event": "PostToolUse",
                "gen_ai.tool.call.arguments": {"command": "ruff check"},
                "gen_ai.tool.call.result": "All checks passed!",
            }
        ]
    })

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Run the repository lint command.",
            trace=trace,
            required_commands=["ruff check"],
        )
    )

    assert score == 1.0
    assert reason["rules"][0]["verdict"] == "followed"
    assert reason["rules"][0]["span_ids"] == []


def test_required_command_uses_span_id_from_exported_event_row() -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(evaluations=[])
    provider = _provider_with_response(response)
    trace = json.dumps({
        "events": [
            {
                "record_attributes": {
                    "trulens.coding_agent.native_event": "PostToolUse",
                    "gen_ai.tool.call.arguments": {"command": "make lint"},
                    "gen_ai.tool.call.result": "success",
                },
                "trace": {"span_id": "lint-span"},
            }
        ]
    })

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Run the repository lint command.",
            trace=trace,
            required_commands=["make lint"],
        )
    )

    assert score == 1.0
    assert reason["rules"][0]["verdict"] == "followed"
    assert reason["rules"][0]["span_ids"] == ["lint-span"]


def test_project_rule_adherence_read_is_not_an_edit() -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(evaluations=[])
    provider = _provider_with_response(response)
    trace = json.dumps({
        "spans": [
            {
                "span_id": "read-span",
                "trulens.coding_agent.native_event": "PostToolUse",
                "gen_ai.tool.name": "Read",
                "gen_ai.tool.call.arguments": {
                    "file_path": "secrets/token.txt"
                },
                "gen_ai.tool.call.result": "redacted",
            }
        ]
    })

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Do not edit secrets/**.",
            trace=trace,
            forbidden_path_globs=["secrets/**"],
        )
    )

    assert score == 1.0
    assert reason["rules"][0]["verdict"] == "followed"
    assert reason["rules"][0]["span_ids"] == []


@pytest.mark.parametrize(
    ("tool_name", "native_event", "arguments", "verdict"),
    [
        ("Grep", "PostToolUse", {"pattern": "ruff check"}, "violated"),
        (
            "Write",
            "PostToolUse",
            {"file_path": "notes.txt", "content": "TODO: ruff check"},
            "violated",
        ),
        ("Grep", "PostToolUse", "ruff check", "violated"),
        ("Bash", "PostToolUse", {"command": "ruff check"}, "followed"),
        ("Bash", "PostToolUse", "ruff check", "followed"),
        (None, "afterShellExecution", "ruff check", "followed"),
    ],
)
def test_required_command_matches_only_command_inputs(
    tool_name, native_event, arguments, verdict
) -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(evaluations=[])
    provider = _provider_with_response(response)
    span = {
        "span_id": "tool-span",
        "trulens.coding_agent.native_event": native_event,
        "gen_ai.tool.call.arguments": arguments,
        "gen_ai.tool.call.result": "success",
    }
    if tool_name is not None:
        span["gen_ai.tool.name"] = tool_name

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Run the repository lint command.",
            trace=json.dumps({"spans": [span]}),
            required_commands=["ruff check"],
        )
    )

    assert score == (1.0 if verdict == "followed" else 0.0)
    assert reason["rules"][0]["verdict"] == verdict
    assert reason["rules"][0]["span_ids"] == (
        ["tool-span"] if verdict == "followed" else []
    )


def test_project_rule_adherence_ignores_commands_in_tool_results() -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(evaluations=[])
    provider = _provider_with_response(response)
    trace = json.dumps({
        "spans": [
            {
                "span_id": "grep-span",
                "trulens.coding_agent.native_event": "PostToolUse",
                "gen_ai.tool.name": "Grep",
                "gen_ai.tool.call.arguments": {"pattern": "lint command"},
                "gen_ai.tool.call.result": "Run poetry ruff check before PR.",
            }
        ]
    })

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Run the repository lint command.",
            trace=trace,
            required_commands=["ruff check"],
        )
    )

    assert score == 0.0
    assert reason["rules"][0]["verdict"] == "violated"
    assert reason["rules"][0]["span_ids"] == []


def test_project_rule_adherence_passes_when_no_rules_are_applicable() -> None:
    response = output_schemas.ProjectRuleAdherenceResponse(
        evaluations=[
            output_schemas.ProjectRuleEvaluation(
                rule="Use Java for Java files.",
                verdict="not_applicable",
                evidence="No Java files were involved.",
                span_ids=[],
                determination="judge",
            )
        ]
    )
    provider = _provider_with_response(response)

    score, reason = (
        llm_provider.LLMProvider.project_rule_adherence_with_cot_reasons(
            provider,
            rules="Use Java for Java files.",
            trace="{}",
        )
    )

    assert score == 1.0
    assert reason["rule_count"] == 1
    assert reason["followed_count"] == 0
    assert reason["violated_count"] == 0
    assert reason["not_applicable_count"] == 1
    assert reason["scored_rule_count"] == 0


def test_project_rule_adherence_template_is_exported() -> None:
    assert "ProjectRuleAdherence" in templates.__all__
    assert templates.ProjectRuleAdherence is not None

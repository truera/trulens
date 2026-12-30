"""Tests for Claude Code and Cursor hook instrumentation."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from datetime import timezone
import json
from pathlib import Path

from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import format_trace_id
import pytest
from trulens.core.enums import Mode
from trulens.core.otel.client_hooks import journal
from trulens.core.otel.client_hooks import parsers
from trulens.core.otel.client_hooks import privacy
from trulens.core.otel.client_hooks import runs
from trulens.core.otel.client_hooks import service
from trulens.core.otel.client_hooks import tracing
from trulens.core.otel.client_hooks import worker
from trulens.experimental.otel_tracing.core.exporter import (
    utils as exporter_utils,
)
from trulens.otel.semconv.trace import ErrorAttributes
from trulens.otel.semconv.trace import GenAIAttributes
from trulens.otel.semconv.trace import GenAIEvents
from trulens.otel.semconv.trace import ResourceAttributes
from trulens.otel.semconv.trace import SpanAttributes


def _claude(event_name: str, **values):
    return {
        "session_id": "session-1",
        "hook_event_name": event_name,
        **values,
    }


def _cursor(event_name: str, **values):
    return {
        "conversation_id": "conversation-1",
        "generation_id": "generation-1",
        "hook_event_name": event_name,
        **values,
    }


def _opencode(event_name: str, **values):
    return {
        "session_id": "session-1",
        "message_id": "message-1",
        "hook_event_name": event_name,
        **values,
    }


def test_claude_parser_normalizes_tool_failure():
    event = parsers.parse_claude(
        _claude(
            "PostToolUseFailure",
            tool_name="Bash",
            tool_use_id="tool-1",
            tool_input={"command": "pytest"},
            error="exit 1",
            duration_ms=10,
        )
    )

    assert event.category == "tool"
    assert event.phase == "end"
    assert event.failed
    assert event.operation_id == "tool-1"
    assert event.duration_ms == 10


def test_opencode_parser_normalizes_tool_and_idle_events():
    start = parsers.parse_opencode(
        _opencode(
            "tool.execute.before",
            tool="bash",
            call_id="call-1",
            tool_input={"command": "pytest"},
        )
    )
    stop = parsers.parse_opencode(_opencode("session.idle"))

    assert start.category == "tool"
    assert start.phase == "start"
    assert start.operation_id == "call-1"
    assert stop.terminal
    assert not stop.failed


def test_cursor_parser_preserves_unknown_metadata():
    event = parsers.parse_cursor(
        _cursor("customFutureEvent", future_field="future-value")
    )

    assert event.category == "workflow"
    assert event.metadata == {"future_field": "future-value"}


def test_capture_policy_is_metadata_only_by_default():
    event = parsers.parse_claude(
        _claude(
            "UserPromptSubmit",
            prompt="secret prompt",
            transcript_path="/secret/transcript.jsonl",
        )
    )

    captured = privacy.CapturePolicy().apply(event)

    assert captured.prompt is None
    assert captured.paths is None


def test_capture_policy_redacts_and_bounds_content():
    event = parsers.parse_claude(
        _claude(
            "PostToolUse",
            tool_name="MCP:example",
            tool_input={"token": "secret", "value": "x" * 500},
        )
    )

    captured = privacy.CapturePolicy(
        capture_tool_payloads=True, max_field_bytes=256
    ).apply(event)

    serialized = json.dumps(captured.tool_input)
    assert "secret" not in serialized
    assert "[REDACTED]" in serialized
    assert "[TRUNCATED]" in serialized


def test_capture_policy_truncates_long_prompt_as_plain_text():
    prompt = "line one\nline two\n" * 40
    event = parsers.parse_claude(_claude("UserPromptSubmit", prompt=prompt))

    captured = privacy.CapturePolicy(
        capture_content=True, max_field_bytes=256
    ).apply(event)

    assert captured.prompt == prompt[:256] + "...[TRUNCATED]"


def test_capture_policy_bounds_non_ascii_prompt_by_utf8_bytes():
    prompt = "你好" * 100
    event = parsers.parse_claude(_claude("UserPromptSubmit", prompt=prompt))

    captured = privacy.CapturePolicy(
        capture_content=True, max_field_bytes=256
    ).apply(event)

    # 256 bytes hold 85 three-byte characters; the cut never splits one.
    assert captured.prompt == prompt[:85] + "...[TRUNCATED]"


def test_capture_policy_keeps_non_ascii_tool_payload_readable():
    event = parsers.parse_claude(
        _claude(
            "PostToolUse",
            tool_name="MCP:example",
            tool_input={"query": "café " * 100},
        )
    )

    captured = privacy.CapturePolicy(
        capture_tool_payloads=True, max_field_bytes=256
    ).apply(event)

    assert captured.tool_input.startswith('{"query":"café café')
    assert "\\u00e9" not in captured.tool_input
    assert captured.tool_input.endswith("...[TRUNCATED]")


def test_capture_policy_hides_error_content_by_default():
    event = parsers.parse_claude(
        _claude("PostToolUseFailure", error="token=secret")
    )

    captured = privacy.CapturePolicy().apply(event)

    assert captured.error == "[error content not captured]"


def test_cursor_file_edit_captures_diff_only_when_enabled():
    event = parsers.parse_cursor(
        _cursor(
            "afterFileEdit",
            file_path="src/app.py",
            edits=[
                {
                    "old_string": "password = 'secret'",
                    "new_string": "password = os.environ['PASSWORD']",
                }
            ],
        )
    )

    assert event.category == "tool"
    assert privacy.CapturePolicy().apply(event).diff is None
    captured = privacy.CapturePolicy(
        capture_diffs=True, capture_paths=True
    ).apply(event)
    assert captured.diff["file_path"] == "src/app.py"
    assert captured.paths["file_path"] == "src/app.py"


def test_apply_patch_diff_is_bounded_and_emitted_on_span():
    event = parsers.parse_claude(
        _claude(
            "PostToolUse",
            tool_name="ApplyPatch",
            tool_use_id="patch-1",
            tool_input={"patch": "@@\n- old\n+ new\n" + "x" * 500},
        )
    )
    captured = privacy.CapturePolicy(
        capture_diffs=True, max_field_bytes=256
    ).apply(event)

    spans = tracing.TraceAssembler().assemble([captured])
    patch_span = next(
        span for span in spans if span.name == "execute_tool ApplyPatch"
    )
    assert (
        "[TRUNCATED]" in patch_span.attributes[SpanAttributes.CODING_AGENT.DIFF]
    )
    assert "vcs.change.diff" not in patch_span.attributes


def test_journal_deduplicates_and_correlates_turn(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)
    prompt = privacy.CapturePolicy(capture_content=True).apply(
        parsers.parse_claude(_claude("UserPromptSubmit", prompt="hello"))
    )
    tool = parsers.parse_claude(
        _claude("PreToolUse", tool_name="Read", tool_use_id="tool-1")
    )
    stop = parsers.parse_claude(_claude("Stop"))

    turn_id, _ = event_journal.append(prompt)
    event_journal.append(tool)
    event_journal.append(tool)
    event_journal.append(stop)

    turn = event_journal.get_turn("claude", "session-1", turn_id)
    assert [event.event_name for event in turn] == [
        "UserPromptSubmit",
        "PreToolUse",
        "Stop",
    ]
    assert event_journal.pending_turns(
        "claude", "session-1", stale_after=timedelta(days=1)
    ) == [turn_id]


def test_journal_gives_identical_prompts_distinct_turn_ids(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)

    first, _ = event_journal.append(
        parsers.parse_claude(_claude("UserPromptSubmit", prompt="same"))
    )
    event_journal.append(parsers.parse_claude(_claude("Stop")))
    event_journal.mark_exported("claude", "session-1", first)
    second, _ = event_journal.append(
        parsers.parse_claude(_claude("UserPromptSubmit", prompt="same"))
    )

    assert second != first


def test_journal_deduplicates_retried_prompt_before_stop(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)
    prompt = parsers.parse_claude(_claude("UserPromptSubmit", prompt="same"))

    first, _ = event_journal.append(prompt)
    second, _ = event_journal.append(prompt)

    assert second == first
    assert len(event_journal.get_turn("claude", "session-1", first)) == 1


def test_journal_claims_pending_turn_once(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)
    turn_id, _ = event_journal.append(
        parsers.parse_claude(_claude("UserPromptSubmit"))
    )
    event_journal.append(parsers.parse_claude(_claude("Stop")))

    assert event_journal.claim_pending_turns("claude", "session-1") == [turn_id]
    assert event_journal.claim_pending_turns("claude", "session-1") == []


def test_journal_groups_sequential_turns_by_conversation(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)
    first_turn, _ = event_journal.append(
        parsers.parse_cursor(_cursor("beforeSubmitPrompt", prompt="first"))
    )
    event_journal.append(parsers.parse_cursor(_cursor("stop")))
    second_payload = _cursor("beforeSubmitPrompt", prompt="second")
    second_payload["generation_id"] = "generation-2"
    second_turn, _ = event_journal.append(parsers.parse_cursor(second_payload))

    first_events = event_journal.get_turn(
        "cursor", "conversation-1", first_turn
    )
    second_events = event_journal.get_turn(
        "cursor", "conversation-1", second_turn
    )
    assert first_events[0].conversation_id == second_events[0].conversation_id
    assert first_events[0].turn_id != second_events[0].turn_id


def test_journal_correlates_terminal_event_to_active_cursor_turn(
    tmp_path: Path,
):
    event_journal = journal.EventJournal(tmp_path)
    prompt_payload = _cursor("beforeSubmitPrompt", prompt="hello")
    prompt_payload["generation_id"] = "prompt-generation"
    stop_payload = _cursor("stop")
    stop_payload["generation_id"] = "stop-generation"

    turn_id, _ = event_journal.append(parsers.parse_cursor(prompt_payload))
    terminal_turn_id, terminal = event_journal.append(
        parsers.parse_cursor(stop_payload)
    )

    assert terminal
    assert terminal_turn_id == turn_id == "prompt-generation"
    assert [
        event.event_name
        for event in event_journal.get_turn("cursor", "conversation-1", turn_id)
    ] == ["beforeSubmitPrompt", "stop"]


def test_journal_correlates_opencode_response_to_active_prompt_turn(
    tmp_path: Path,
):
    event_journal = journal.EventJournal(tmp_path)
    prompt = parsers.parse_opencode(_opencode("chat.message", prompt="hello"))
    response_payload = _opencode("experimental.text.complete", text="done")
    response_payload["message_id"] = "response-message"
    response = parsers.parse_opencode(response_payload)
    idle = parsers.parse_opencode(_opencode("session.idle"))

    prompt_turn, _ = event_journal.append(prompt)
    response_turn, _ = event_journal.append(response)
    terminal_turn, terminal = event_journal.append(idle)

    assert terminal
    assert prompt_turn == response_turn == terminal_turn == "message-1"
    assert [
        event.event_name
        for event in event_journal.get_turn(
            "opencode", "session-1", prompt_turn
        )
    ] == ["chat.message", "experimental.text.complete", "session.idle"]


def test_assembler_creates_private_root_agent_and_tool_spans():
    policy = privacy.CapturePolicy()
    events = [
        policy.apply(
            parsers.parse_cursor(
                _cursor("beforeSubmitPrompt", prompt="private prompt")
            )
        ),
        policy.apply(
            parsers.parse_cursor(
                _cursor(
                    "beforeShellExecution",
                    command="pytest",
                    operation_id="shell-1",
                )
            )
        ),
        policy.apply(
            parsers.parse_cursor(
                _cursor(
                    "afterShellExecution",
                    output="private output",
                    duration=20,
                    operation_id="shell-1",
                )
            )
        ),
        policy.apply(parsers.parse_cursor(_cursor("stop", status="completed"))),
    ]

    spans = tracing.TraceAssembler().assemble(events)

    root = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.RECORD_ROOT.value
    )
    agent = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.AGENT.value
    )
    tool = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.TOOL.value
    )
    assert root.attributes[SpanAttributes.RECORD_ROOT.INPUT] == (
        "[content not captured]"
    )
    assert root.attributes[SpanAttributes.RUN_NAME] == "conversation-1"
    assert root.attributes[SpanAttributes.INPUT_RECORDS_COUNT] == 1
    assert (
        root.context.trace_id == agent.context.trace_id == tool.context.trace_id
    )
    assert root.parent is None
    assert agent.parent.span_id == root.context.span_id
    assert tool.parent.span_id == agent.context.span_id
    assert GenAIAttributes.TOOL.CALL_ARGUMENTS not in tool.attributes


def test_cursor_after_response_waits_for_stop_and_captures_text():
    policy = privacy.CapturePolicy(capture_content=True)
    events = [
        policy.apply(
            parsers.parse_cursor(_cursor("beforeSubmitPrompt", prompt="hello"))
        ),
        policy.apply(
            parsers.parse_cursor(
                _cursor("afterAgentResponse", text="final response")
            )
        ),
        policy.apply(parsers.parse_cursor(_cursor("stop", status="completed"))),
    ]

    assert not events[1].terminal
    spans = tracing.TraceAssembler().assemble(events)
    root = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.RECORD_ROOT.value
    )
    assert (
        root.attributes[SpanAttributes.RECORD_ROOT.OUTPUT] == "final response"
    )
    assert root.attributes[SpanAttributes.CALL.RETURN] == '"final response"'
    assert not root.events
    response_span = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.GENERATION.value
    )
    agent = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.AGENT.value
    )
    assert response_span.parent.span_id == agent.context.span_id
    assert response_span.name == "chat"
    assert json.loads(
        response_span.events[0].attributes[
            GenAIEvents.EventAttributes.INPUT_MESSAGES
        ]
    ) == [
        {
            "role": "user",
            "parts": [{"type": "text", "content": "hello"}],
        }
    ]
    assert json.loads(
        response_span.events[0].attributes[
            GenAIEvents.EventAttributes.OUTPUT_MESSAGES
        ]
    ) == [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": "final response"}],
        }
    ]
    assert response_span.attributes[SpanAttributes.CALL.RETURN] == (
        '"final response"'
    )


def test_parser_normalizes_timezone_less_timestamp_to_utc():
    event = parsers.parse_claude(
        _claude("UserPromptSubmit", timestamp="2026-08-25T12:00:00")
    )

    assert event.observed_at.tzinfo == timezone.utc


def test_assembler_marks_stale_turn_as_error():
    events = [parsers.parse_claude(_claude("UserPromptSubmit"))]

    spans = tracing.TraceAssembler().assemble(events, stale=True)

    root = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.RECORD_ROOT.value
    )
    assert root.status.status_code.name == "ERROR"
    assert root.attributes[SpanAttributes.RECORD_ROOT.ERROR] == (
        "Incomplete hook turn"
    )


def test_tool_failure_does_not_fail_successful_turn():
    events = [
        parsers.parse_claude(_claude("UserPromptSubmit")),
        parsers.parse_claude(
            _claude(
                "PostToolUseFailure",
                tool_name="Bash",
                tool_use_id="tool-1",
                error="exit 1",
            )
        ),
        parsers.parse_claude(_claude("Stop")),
    ]

    spans = tracing.TraceAssembler().assemble(events)

    assert spans[0].status.status_code.name == "UNSET"
    tool = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.TOOL.value
    )
    assert tool.status.status_code.name == "ERROR"
    assert tool.status.description == "exit 1"
    assert tool.attributes[ErrorAttributes.TYPE] == "client_hook_error"
    assert tool.name == "execute_tool Bash"
    assert tool.attributes[GenAIAttributes.OPERATION.NAME] == "execute_tool"
    assert tool.attributes[GenAIAttributes.TOOL.NAME] == "Bash"
    assert tool.attributes[GenAIAttributes.TOOL.CALL_ID] == "tool-1"


def test_generation_span_contains_complete_genai_contract():
    events = [
        parsers.parse_cursor(
            _cursor("beforeSubmitPrompt", prompt="hello", model="claude-sonnet")
        ),
        parsers.parse_cursor(
            _cursor(
                "afterAgentResponse",
                text="world",
                model="claude-sonnet",
                input_tokens=12,
                output_tokens=4,
            )
        ),
        parsers.parse_cursor(_cursor("stop", model="claude-sonnet")),
    ]

    spans = tracing.TraceAssembler().assemble(events)
    generation = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.GENERATION.value
    )
    agent = next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.AGENT.value
    )

    assert generation.name == "chat claude-sonnet"
    assert generation.kind.name == "CLIENT"
    assert generation.attributes[GenAIAttributes.OPERATION.NAME] == "chat"
    assert (
        generation.attributes[GenAIAttributes.REQUEST.MODEL] == "claude-sonnet"
    )
    assert (
        generation.attributes[GenAIAttributes.RESPONSE.MODEL] == "claude-sonnet"
    )
    assert generation.attributes[GenAIAttributes.SYSTEM.NAME] == "anthropic"
    assert generation.attributes[GenAIAttributes.USAGE.INPUT_TOKENS] == 12
    assert generation.attributes[GenAIAttributes.USAGE.OUTPUT_TOKENS] == 4
    assert GenAIAttributes.REQUEST.MODEL not in agent.attributes
    assert GenAIAttributes.SYSTEM.NAME not in agent.attributes
    assert GenAIAttributes.USAGE.INPUT_TOKENS not in agent.attributes
    assert generation.resource.attributes["service.name"] == "cursor"


def test_generation_omits_provider_when_model_provider_is_unknown():
    events = [
        parsers.parse_cursor(
            _cursor("beforeSubmitPrompt", model="custom-model")
        ),
        parsers.parse_cursor(
            _cursor("afterAgentResponse", text="done", model="custom-model")
        ),
        parsers.parse_cursor(_cursor("stop", model="custom-model")),
    ]

    generation = next(
        span
        for span in tracing.TraceAssembler().assemble(events)
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.GENERATION.value
    )

    assert GenAIAttributes.SYSTEM.NAME not in generation.attributes


def test_generation_uses_latest_reported_usage_without_double_counting():
    events = [
        parsers.parse_cursor(
            _cursor("beforeSubmitPrompt", prompt="hello", input_tokens=10)
        ),
        parsers.parse_cursor(
            _cursor(
                "afterAgentResponse",
                text="done",
                input_tokens=10,
                output_tokens=3,
            )
        ),
        parsers.parse_cursor(_cursor("stop", status="failed")),
    ]

    generation = next(
        span
        for span in tracing.TraceAssembler().assemble(events)
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.GENERATION.value
    )

    assert generation.attributes[GenAIAttributes.USAGE.INPUT_TOKENS] == 10
    assert generation.attributes[GenAIAttributes.USAGE.OUTPUT_TOKENS] == 3
    assert generation.status.status_code.name == "UNSET"


class _Exporter:
    def __init__(self, result=SpanExportResult.SUCCESS):
        self.result = result
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return self.result


class _Session:
    def __init__(self, exporter):
        self.experimental_otel_exporter = exporter

    def force_flush(self):
        return True


class _FailedFlushSession(_Session):
    def force_flush(self):
        return False


def test_service_journals_without_exporting_until_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    exporter = _Exporter()
    event_journal = journal.EventJournal(tmp_path)
    hook_service = service.HookService(
        journal=event_journal,
        session=_Session(exporter),
    )

    turn_id, terminal = hook_service.ingest(
        "cursor", _cursor("beforeSubmitPrompt", prompt="private")
    )
    assert turn_id == "generation-1"
    assert not terminal
    _, terminal = hook_service.ingest(
        "cursor", _cursor("stop", status="completed")
    )
    assert terminal
    assert not exporter.spans

    assert hook_service.flush()
    assert exporter.spans
    assert event_journal.pending_turns("cursor", "conversation-1") == []


def test_service_reads_trace_identity_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("TRULENS_APP_NAME", "CURSOR_CODING_SESSION")
    monkeypatch.setenv("TRULENS_APP_VERSION", "hooks-v3")
    monkeypatch.setenv("TRULENS_RUN_NAME", "manual-cursor-run")

    hook_service = service.HookService(journal=journal.EventJournal(tmp_path))

    assert hook_service.assembler.app_name == "CURSOR_CODING_SESSION"
    assert hook_service.assembler.app_version == "hooks-v3"
    assert hook_service.assembler.run_name == "manual-cursor-run"


def test_capture_policy_reads_unscoped_environment_names(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("TRULENS_CAPTURE_CONTENT", "true")
    monkeypatch.setenv("TRULENS_CAPTURE_TOOL_PAYLOADS", "true")
    monkeypatch.setenv("TRULENS_CAPTURE_DIFFS", "true")
    monkeypatch.setenv("TRULENS_CAPTURE_PATHS", "true")
    monkeypatch.setenv("TRULENS_MAX_FIELD_BYTES", "256")

    policy = privacy.CapturePolicy.from_environment()

    assert policy.capture_content
    assert policy.capture_tool_payloads
    assert policy.capture_diffs
    assert policy.capture_paths
    assert policy.max_field_bytes == 256


def test_capture_policy_accepts_on_and_shares_tool_redaction(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("TRULENS_CAPTURE_TOOL_PAYLOADS", "on")
    event = parsers.parse_claude(
        _claude(
            "PostToolUse",
            tool_name="MCP:example",
            tool_input={
                "apiToken": "secret",
                "tokenValue": "secret-value",
                "token_id": "secret-id",
                "usage": {"input_tokens": 10, "output_tokens": 5},
                "token_budget": 1000,
                "tokenizer": "cl100k_base",
                "refresh_token_expires": 3600,
            },
        )
    )

    captured = privacy.CapturePolicy.from_environment().apply(event)

    assert captured.tool_input["apiToken"] == "[REDACTED]"
    assert captured.tool_input["tokenValue"] == "[REDACTED]"
    assert captured.tool_input["token_id"] == "[REDACTED]"
    assert captured.tool_input["usage"]["input_tokens"] == 10
    assert captured.tool_input["usage"]["output_tokens"] == 5
    assert captured.tool_input["token_budget"] == 1000
    assert captured.tool_input["tokenizer"] == "cl100k_base"
    assert captured.tool_input["refresh_token_expires"] == 3600


def test_assembler_defaults_identity_to_native_client_and_conversation():
    event = parsers.parse_cursor(_cursor("stop", cursor_version="3.17.19"))

    root = tracing.TraceAssembler().assemble([event])[0]

    assert root.attributes[ResourceAttributes.APP_NAME] == "cursor"
    assert root.attributes[ResourceAttributes.APP_VERSION] == "3.17.19"
    assert root.attributes[SpanAttributes.RUN_NAME] == "conversation-1"


def test_privacy_preserves_native_client_version_metadata():
    event = parsers.parse(
        "claude",
        {
            "session_id": "session-1",
            "hook_event_name": "Stop",
            "client_version": "2.1.19",
        },
    )

    captured = privacy.CapturePolicy().apply(event)

    assert captured.metadata["client_version"] == "2.1.19"


def test_service_flush_retries_completed_turn_without_new_event(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)
    event_journal.append(parsers.parse_cursor(_cursor("beforeSubmitPrompt")))
    event_journal.append(parsers.parse_cursor(_cursor("stop")))
    exporter = _Exporter(result=SpanExportResult.FAILURE)
    hook_service = service.HookService(
        journal=event_journal,
        session=_Session(exporter),
    )

    assert not hook_service.flush()
    event_journal.release_claim(
        "cursor", "conversation-1", "generation-1", failed=False
    )
    exporter.result = SpanExportResult.SUCCESS
    assert hook_service.flush()
    assert event_journal.pending_turns("cursor", "conversation-1") == []


def test_service_does_not_mark_exported_when_force_flush_fails(tmp_path: Path):
    exporter = _Exporter()
    event_journal = journal.EventJournal(tmp_path)
    hook_service = service.HookService(
        journal=event_journal,
        session=_FailedFlushSession(exporter),
    )

    hook_service.ingest("cursor", _cursor("beforeSubmitPrompt"))
    hook_service.ingest("cursor", _cursor("stop"))
    assert not hook_service.flush()
    assert event_journal.pending_turns("cursor", "conversation-1") == [
        "generation-1"
    ]


def test_service_releases_claim_when_export_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    event_journal = journal.EventJournal(tmp_path)
    hook_service = service.HookService(journal=event_journal)
    hook_service.ingest("cursor", _cursor("beforeSubmitPrompt"))
    hook_service.ingest("cursor", _cursor("stop"))
    monkeypatch.setattr(
        "trulens.core.otel.client_hooks.exporting.export_spans",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    assert not hook_service.flush()
    state = json.loads(next(tmp_path.glob("*.json")).read_text())
    turn = state["turns"]["generation-1"]
    assert turn["claimed_until"] is None
    assert turn["export_attempts"] == 1
    assert turn["next_retry_at"] is not None


def test_detached_worker_launcher_closes_parent_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("TRULENS_JOURNAL_DIR", str(tmp_path))
    launched = {}

    class _Process:
        pass

    def _popen(command, **kwargs):
        launched["command"] = command
        launched["kwargs"] = kwargs
        return _Process()

    monkeypatch.setattr(worker.subprocess, "Popen", _popen)

    assert worker.ensure_worker()
    assert launched["command"][-1] == "worker"
    assert launched["kwargs"]["stdin"] is worker.subprocess.DEVNULL
    assert launched["kwargs"]["close_fds"]
    assert launched["kwargs"].get("start_new_session", True)


def test_worker_launcher_failure_is_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("TRULENS_JOURNAL_DIR", str(tmp_path))
    monkeypatch.setattr(
        worker.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("blocked")),
    )

    assert not worker.ensure_worker()


def test_singleton_worker_allows_only_one_owner(tmp_path: Path):
    with worker.singleton_worker(tmp_path) as first:
        with worker.singleton_worker(tmp_path) as second:
            assert first
            assert not second


def test_worker_retries_without_another_native_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class _Journal:
        directory = tmp_path

        def __init__(self):
            self.checks = iter((True, False, False))

        def has_exportable_turns(self, **kwargs):
            return next(self.checks)

        def next_retry_delay(self):
            return 0

    class _Service:
        journal = _Journal()
        stale_after = timedelta(hours=24)

        def __init__(self):
            self.flushes = 0

        def flush(self):
            self.flushes += 1
            return self.flushes > 1

    fake_service = _Service()
    monkeypatch.setattr(service, "HookService", lambda: fake_service)
    monotonic = iter((0.0, 1.0))
    monkeypatch.setattr(worker.time, "monotonic", lambda: next(monotonic, 1.0))
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    monkeypatch.setenv("TRULENS_WORKER_IDLE_SECONDS", "0")

    assert worker.run_worker() == 0
    assert fake_service.flushes >= 2


def test_trace_batch_can_use_standard_in_memory_exporter():
    events = [
        parsers.parse_claude(_claude("UserPromptSubmit")),
        parsers.parse_claude(_claude("Stop")),
    ]
    spans = tracing.TraceAssembler().assemble(events)
    exporter = InMemorySpanExporter()

    assert exporter.export(spans) == SpanExportResult.SUCCESS
    assert len(exporter.get_finished_spans()) == len(spans)


def test_snowflake_span_proto_preserves_error_status():
    events = [parsers.parse_claude(_claude("UserPromptSubmit"))]
    root = tracing.TraceAssembler().assemble(events, stale=True)[0]

    proto = exporter_utils.convert_readable_span_to_proto(root)

    assert proto.status.code == proto.status.STATUS_CODE_ERROR
    assert proto.status.message == "Incomplete hook turn"


class _RecordingRunDao:
    def __init__(self, fail: bool = False):
        self.ingestions = []
        self.fail = fail

    def start_ingestion_query(
        self,
        object_name,
        object_version,
        object_type,
        run_name,
        input_records_count,
    ):
        if self.fail:
            raise RuntimeError("ingestion unavailable")
        self.ingestions.append((run_name, input_records_count))


class _FakeRun:
    def __init__(self, run_name, run_dao):
        self.run_name = run_name
        self.run_dao = run_dao
        self.object_name = "agent"
        self.object_type = "EXTERNAL AGENT"
        self.object_version = "v1"


class _FakeApp:
    def __init__(self, run_dao):
        self.run_dao = run_dao
        self.run_configs = []

    def add_run(self, run_config):
        self.run_configs.append(run_config)
        return _FakeRun(run_config.run_name, self.run_dao)


class _FakeCoordinator:
    """Records run lifecycle calls interleaved with span exports."""

    def __init__(self, exporter=None, fail_complete: bool = False):
        self.calls = []
        self.exporter = exporter
        self.fail_complete = fail_complete
        self.session = None

    def ensure_run(self, identity):
        self.calls.append(("ensure_run", identity.run_name, self._exported()))
        return _FakeRun(identity.run_name, _RecordingRunDao())

    def complete_turn(self, identity, run=None):
        self.calls.append((
            "complete_turn",
            identity.run_name,
            self._exported(),
        ))
        if self.fail_complete:
            raise RuntimeError("ingestion unavailable")
        return True

    def _exported(self):
        return 0 if self.exporter is None else len(self.exporter.spans)


def _coordinator_with_app(run_dao, **kwargs):
    coordinator = runs.RunCoordinator(session=object(), **kwargs)
    coordinator._apps[("cursor", "unknown")] = _FakeApp(run_dao)
    return coordinator


def _cursor_identity(turn_id: str = "generation-1"):
    events = [
        parsers.parse_cursor(_cursor("beforeSubmitPrompt")),
        parsers.parse_cursor(_cursor("stop")),
    ]
    identity = tracing.TraceAssembler().identify(events)
    return tracing.TurnIdentity(
        client=identity.client,
        conversation_id=identity.conversation_id,
        turn_id=turn_id,
        record_id=f"cursor:conversation-1:{turn_id}",
        app_name=identity.app_name,
        app_version=identity.app_version,
        run_name=identity.run_name,
    )


def test_turn_identity_matches_exported_span_attributes():
    events = [
        parsers.parse_cursor(_cursor("beforeSubmitPrompt")),
        parsers.parse_cursor(_cursor("stop")),
    ]
    assembler = tracing.TraceAssembler()

    identity = assembler.identify(events)
    root = assembler.assemble(events)[0]

    assert identity.run_name == "conversation-1"
    assert root.attributes[SpanAttributes.RUN_NAME] == identity.run_name, (
        "spans must carry the run name the coordinator creates"
    )
    assert root.attributes[SpanAttributes.RECORD_ID] == identity.record_id
    assert (
        root.attributes[SpanAttributes.INPUT_RECORDS_COUNT]
        == identity.input_records_count
    )
    assert root.attributes[ResourceAttributes.APP_NAME] == identity.app_name
    assert (
        root.attributes[ResourceAttributes.APP_VERSION] == identity.app_version
    )


def test_turn_identity_is_none_for_empty_turn():
    assert tracing.TraceAssembler().identify([]) is None


def test_service_flush_creates_run_before_export_and_ingests_after(
    tmp_path: Path,
):
    event_journal = journal.EventJournal(tmp_path)
    event_journal.append(parsers.parse_cursor(_cursor("beforeSubmitPrompt")))
    event_journal.append(parsers.parse_cursor(_cursor("stop")))
    exporter = _Exporter()
    coordinator = _FakeCoordinator(exporter=exporter)
    hook_service = service.HookService(
        journal=event_journal,
        session=_Session(exporter),
        coordinator=coordinator,
    )

    assert hook_service.flush()

    names = [call[0] for call in coordinator.calls]
    assert names == ["ensure_run", "complete_turn"]
    # The run must exist before any span carrying its name is exported, and
    # ingestion must only start once those spans have been sent.
    assert coordinator.calls[0][2] == 0
    assert coordinator.calls[1][2] == len(exporter.spans)
    assert exporter.spans


def test_service_flush_keeps_exported_turn_when_ingestion_fails(tmp_path: Path):
    event_journal = journal.EventJournal(tmp_path)
    event_journal.append(parsers.parse_cursor(_cursor("beforeSubmitPrompt")))
    event_journal.append(parsers.parse_cursor(_cursor("stop")))
    exporter = _Exporter()
    hook_service = service.HookService(
        journal=event_journal,
        session=_Session(exporter),
        coordinator=_FakeCoordinator(exporter=exporter, fail_complete=True),
    )

    assert hook_service.flush()
    assert exporter.spans
    assert event_journal.pending_turns("cursor", "conversation-1") == []


def test_service_flush_marks_exported_when_destination_has_no_runs(
    tmp_path: Path,
):
    event_journal = journal.EventJournal(tmp_path)
    event_journal.append(parsers.parse_cursor(_cursor("beforeSubmitPrompt")))
    event_journal.append(parsers.parse_cursor(_cursor("stop")))
    exporter = _Exporter()
    # _Session has no connector, so there is no run store to write to.
    hook_service = service.HookService(
        journal=event_journal,
        session=_Session(exporter),
    )

    assert hook_service.flush()
    assert exporter.spans
    assert event_journal.pending_turns("cursor", "conversation-1") == []


def test_run_coordinator_creates_run_once_and_ingests_each_turn():
    run_dao = _RecordingRunDao()
    coordinator = _coordinator_with_app(run_dao)
    first = _cursor_identity("generation-1")
    second = _cursor_identity("generation-2")

    for identity in (first, second):
        run = coordinator.ensure_run(identity)
        coordinator.complete_turn(identity, run)

    app = coordinator._apps[("cursor", "unknown")]
    # One run per conversation, reused across turns.
    assert len(app.run_configs) == 1
    assert app.run_configs[0].run_name == "conversation-1"
    assert app.run_configs[0].mode == Mode.LOG_INGESTION
    # One completed invocation per turn, each contributing a single record.
    assert run_dao.ingestions == [
        ("conversation-1", 1),
        ("conversation-1", 1),
    ]


def test_run_coordinator_raises_when_ingestion_fails():
    coordinator = _coordinator_with_app(_RecordingRunDao(fail=True))
    identity = _cursor_identity()
    run = coordinator.ensure_run(identity)

    with pytest.raises(RuntimeError):
        coordinator.complete_turn(identity, run)


def test_run_coordinator_can_be_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRULENS_MANAGE_RUNS", "false")
    run_dao = _RecordingRunDao()
    coordinator = runs.RunCoordinator(session=object())
    coordinator._apps[("cursor", "unknown")] = _FakeApp(run_dao)
    identity = _cursor_identity()

    assert not coordinator.enabled
    assert coordinator.ensure_run(identity) is None
    assert coordinator.complete_turn(identity) is False
    assert run_dao.ingestions == []


def test_run_coordinator_skips_destination_without_connector():
    coordinator = runs.RunCoordinator(session=_Session(_Exporter()))

    assert coordinator.ensure_run(_cursor_identity()) is None
    assert coordinator.complete_turn(_cursor_identity()) is False


_INHERITED_TRACE_ID = "07f8c88f000f3854aedaf55fa46a8b71"
_INHERITED_SPAN_ID = "e9e48039ccad0456"
_INHERITED_TRACEPARENT = f"00-{_INHERITED_TRACE_ID}-{_INHERITED_SPAN_ID}-01"


def _claude_turn(traceparent=None):
    """A complete Claude Code turn, optionally carrying inherited context."""

    policy = privacy.CapturePolicy()
    events = [
        policy.apply(parsers.parse_claude(_claude("UserPromptSubmit"))),
        policy.apply(
            parsers.parse_claude(
                _claude("PreToolUse", tool_name="Read", operation_id="tool-1")
            )
        ),
        policy.apply(
            parsers.parse_claude(
                _claude("PostToolUse", tool_name="Read", operation_id="tool-1")
            )
        ),
        policy.apply(parsers.parse_claude(_claude("Stop"))),
    ]
    if traceparent is None:
        return events
    return [replace(event, traceparent=traceparent) for event in events]


def _root_of(spans):
    return next(
        span
        for span in spans
        if span.attributes[SpanAttributes.SPAN_TYPE]
        == SpanAttributes.SpanType.RECORD_ROOT.value
    )


def test_assembler_adopts_trace_context_inherited_from_the_agent():
    spans = tracing.TraceAssembler().assemble(
        _claude_turn(_INHERITED_TRACEPARENT)
    )

    root = _root_of(spans)
    assert format_trace_id(root.context.trace_id) == _INHERITED_TRACE_ID
    assert root.parent is not None
    assert root.parent.span_id == int(_INHERITED_SPAN_ID, 16)
    assert root.parent.is_remote


def test_assembler_puts_every_span_of_the_turn_in_the_inherited_trace():
    spans = tracing.TraceAssembler().assemble(
        _claude_turn(_INHERITED_TRACEPARENT)
    )

    assert len(spans) > 1
    assert {format_trace_id(span.context.trace_id) for span in spans} == {
        _INHERITED_TRACE_ID
    }


def test_assembler_parents_only_the_root_outside_the_batch():
    spans = tracing.TraceAssembler().assemble(
        _claude_turn(_INHERITED_TRACEPARENT)
    )

    root = _root_of(spans)
    local_ids = {span.context.span_id for span in spans}
    for span in spans:
        if span is root:
            continue
        assert span.parent is not None
        assert span.parent.span_id in local_ids
        assert not span.parent.is_remote


def test_assembler_keeps_its_own_trace_without_inherited_context():
    spans = tracing.TraceAssembler().assemble(_claude_turn())

    root = _root_of(spans)
    assert root.parent is None
    assert format_trace_id(root.context.trace_id) != _INHERITED_TRACE_ID


def test_assembler_falls_back_when_inherited_context_does_not_parse():
    for value in (
        "not-a-traceparent",
        f"00-{'0' * 32}-{_INHERITED_SPAN_ID}-01",
        f"00-{_INHERITED_TRACE_ID}-{'0' * 16}-01",
    ):
        spans = tracing.TraceAssembler().assemble(_claude_turn(value))

        root = _root_of(spans)
        assert root.parent is None
        assert format_trace_id(root.context.trace_id) != _INHERITED_TRACE_ID


def test_assembler_uses_the_earliest_inherited_context_in_a_turn():
    # Hooks fire across a turn and only some run under an active span, so the
    # earliest usable context wins and the turn does not get split.
    later = f"00-{'f' * 32}-{'a' * 16}-01"
    events = _claude_turn(later)
    events[0] = replace(events[0], traceparent=_INHERITED_TRACEPARENT)

    root = _root_of(tracing.TraceAssembler().assemble(events))

    assert format_trace_id(root.context.trace_id) == _INHERITED_TRACE_ID


def test_assembler_skips_unusable_context_in_favor_of_a_later_valid_one():
    events = _claude_turn(_INHERITED_TRACEPARENT)
    events[0] = replace(events[0], traceparent="not-a-traceparent")

    root = _root_of(tracing.TraceAssembler().assemble(events))

    assert format_trace_id(root.context.trace_id) == _INHERITED_TRACE_ID


def test_assembler_adoption_is_stable_across_retries():
    events = _claude_turn(_INHERITED_TRACEPARENT)

    first = tracing.TraceAssembler().assemble(events)
    second = tracing.TraceAssembler().assemble(events)

    assert [span.context.trace_id for span in first] == [
        span.context.trace_id for span in second
    ]
    assert [span.context.span_id for span in first] == [
        span.context.span_id for span in second
    ]


def test_assembler_emits_genai_conversation_id_for_external_correlation():
    spans = tracing.TraceAssembler().assemble(_claude_turn())

    root = _root_of(spans)
    assert root.attributes[GenAIAttributes.CONVERSATION.ID] == "session-1"
    assert root.attributes[SpanAttributes.CONVERSATION_ID] == "session-1"


def test_service_captures_trace_context_from_the_hook_environment(
    tmp_path: Path,
):
    event_journal = journal.EventJournal(tmp_path)
    hook_service = service.HookService(journal=event_journal)

    turn_id, _ = hook_service.ingest(
        "claude",
        _claude("PreToolUse", tool_name="Read"),
        environ={
            "TRACEPARENT": _INHERITED_TRACEPARENT,
            "TRACESTATE": "vendor=1",
        },
    )

    client = parsers.parse("claude", _claude("PreToolUse")).client
    stored = event_journal.get_turn(client, "session-1", turn_id)
    assert [event.traceparent for event in stored] == [_INHERITED_TRACEPARENT]
    assert [event.tracestate for event in stored] == ["vendor=1"]


def test_service_records_no_trace_context_when_the_agent_exports_none(
    tmp_path: Path,
):
    event_journal = journal.EventJournal(tmp_path)
    hook_service = service.HookService(journal=event_journal)

    turn_id, _ = hook_service.ingest(
        "claude", _claude("PreToolUse", tool_name="Read"), environ={}
    )

    client = parsers.parse("claude", _claude("PreToolUse")).client
    stored = event_journal.get_turn(client, "session-1", turn_id)
    assert [event.traceparent for event in stored] == [None]
    assert [event.tracestate for event in stored] == [None]


def test_assembler_stamps_an_instrumentation_scope_on_every_span():
    # Spans are built as completed ReadableSpans rather than through a Tracer,
    # so the scope has to be set explicitly or consumers get an empty one.
    spans = tracing.TraceAssembler().assemble(_claude_turn())

    assert spans
    for span in spans:
        assert span.instrumentation_scope is not None
        assert span.instrumentation_scope.name == "trulens.client_hooks"
        assert span.instrumentation_scope.version


def test_instrumentation_scope_is_stamped_on_adopted_traces_too():
    spans = tracing.TraceAssembler().assemble(
        _claude_turn(_INHERITED_TRACEPARENT)
    )

    assert {span.instrumentation_scope.name for span in spans} == {
        "trulens.client_hooks"
    }

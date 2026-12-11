"""Privacy and size controls for coding-agent hook events."""

from __future__ import annotations

from dataclasses import replace
import json
import os
import re
from typing import Any, Dict, Mapping

from trulens.core.otel.client_hooks import models

_SECRET_KEY = re.compile(
    r"(?:api[_-]?key|authorization|cookie|credential|password|private[_-]?key|secret|token)",
    re.IGNORECASE,
)
_SAFE_METADATA_KEYS = {
    "is_interrupt",
    "loop_count",
    "permission_mode",
    "sandbox",
    "source",
    "cursor_version",
    "client_version",
}


def _enabled(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes"}


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]"
            if _SECRET_KEY.search(str(key))
            else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


def _utf8(text: str) -> bytes:
    # Hook payloads are parsed from JSON, which can carry lone surrogates.
    return text.encode("utf-8", errors="surrogatepass")


def _truncated(text: str, max_bytes: int) -> str:
    return _utf8(text)[:max_bytes].decode(errors="ignore") + "...[TRUNCATED]"


def _bounded(value: Any, max_bytes: int) -> Any:
    if value is None:
        return None
    redacted = _redact(value)
    if isinstance(redacted, str):
        # Bound text by its own bytes. Going through json.dumps would quote it,
        # escape newlines, and turn non-ASCII characters into \uXXXX escapes.
        if len(_utf8(redacted)) <= max_bytes:
            return redacted
        return _truncated(redacted, max_bytes)
    encoded = json.dumps(
        redacted,
        default=str,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if len(_utf8(encoded)) <= max_bytes:
        return redacted
    return _truncated(encoded, max_bytes)


class CapturePolicy:
    """Apply metadata-first capture rules before durable storage."""

    def __init__(
        self,
        *,
        capture_content: bool = False,
        capture_tool_payloads: bool = False,
        capture_diffs: bool = False,
        capture_paths: bool = False,
        max_field_bytes: int = 16_384,
    ) -> None:
        self.capture_content = capture_content
        self.capture_tool_payloads = capture_tool_payloads
        self.capture_diffs = capture_diffs
        self.capture_paths = capture_paths
        self.max_field_bytes = max_field_bytes

    @classmethod
    def from_environment(cls) -> "CapturePolicy":
        """Build a capture policy from TruLens hook environment variables."""

        max_bytes = os.environ.get("TRULENS_MAX_FIELD_BYTES", "16384")
        try:
            parsed_max_bytes = max(256, int(max_bytes))
        except ValueError:
            parsed_max_bytes = 16_384
        return cls(
            capture_content=_enabled("TRULENS_CAPTURE_CONTENT"),
            capture_tool_payloads=_enabled("TRULENS_CAPTURE_TOOL_PAYLOADS"),
            capture_diffs=_enabled("TRULENS_CAPTURE_DIFFS"),
            capture_paths=_enabled("TRULENS_CAPTURE_PATHS"),
            max_field_bytes=parsed_max_bytes,
        )

    def apply(self, event: models.HookEvent) -> models.HookEvent:
        """Return a sanitized copy of a normalized hook event."""

        safe_metadata: Dict[str, Any] = {
            key: _bounded(value, self.max_field_bytes)
            for key, value in event.metadata.items()
            if key in _SAFE_METADATA_KEYS
        }
        return replace(
            event,
            prompt=_bounded(event.prompt, self.max_field_bytes)
            if self.capture_content
            else None,
            response=_bounded(event.response, self.max_field_bytes)
            if self.capture_content
            else None,
            tool_input=_bounded(event.tool_input, self.max_field_bytes)
            if self.capture_tool_payloads
            else None,
            tool_output=_bounded(event.tool_output, self.max_field_bytes)
            if self.capture_tool_payloads
            else None,
            command=_bounded(event.command, self.max_field_bytes)
            if self.capture_tool_payloads
            else None,
            diff=_bounded(event.diff, self.max_field_bytes)
            if self.capture_diffs
            else None,
            paths=_bounded(event.paths, self.max_field_bytes)
            if self.capture_paths
            else None,
            error=_bounded(event.error, self.max_field_bytes)
            if self.capture_tool_payloads
            else "[error content not captured]"
            if event.error
            else None,
            metadata=safe_metadata,
        )

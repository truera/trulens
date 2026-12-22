# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""Tests for `LiteLLM._sanitize_reasoning_output` on reasoning model replies."""

import json
import types

import pytest


@pytest.fixture(autouse=True)
def _reset_model_capabilities_cache():
    try:
        from trulens.providers.litellm import (
            provider as litellm_provider,  # type: ignore[import-not-found]
        )
    except Exception:
        yield
        return

    litellm_provider.LiteLLM.clear_model_capabilities_cache()
    yield
    litellm_provider.LiteLLM.clear_model_capabilities_cache()


def _make_provider(monkeypatch, reply: str, model_engine: str):
    from trulens.providers.litellm import (
        provider as litellm_provider,  # type: ignore[import-not-found]
    )

    def _completion(**kwargs):
        message = types.SimpleNamespace(content=reply)
        choice = types.SimpleNamespace(message=message)
        return types.SimpleNamespace(choices=[choice])

    monkeypatch.setattr(litellm_provider, "completion", _completion)
    return litellm_provider.LiteLLM(model_engine=model_engine)


_JSON_WITH_FENCE = json.dumps({
    "criteria": "Is the response relevant?",
    "supporting_evidence": (
        "The response answers with ```python\nsorted(xs, reverse=True)\n```"
        " which is exactly what was asked."
    ),
    "score": 3,
})

_JSON_WITH_THINK_TAGS = json.dumps({
    "criteria": "Is the response relevant?",
    "supporting_evidence": "It quotes <think>important</think> text.",
    "score": 3,
})

_FENCED_CODE_TEXT = (
    "The response gives this code:\n```python\nprint(x)\n```\n"
    "It answers the question. Score: 3"
)

_CITATION_TEXT = (
    "The answer is supported by source [1] and fully relevant.\nScore: 3"
)


@pytest.mark.optional
def test_valid_json_reply_with_fence_is_kept_whole(monkeypatch):
    provider = _make_provider(monkeypatch, _JSON_WITH_FENCE, "openai/o3-mini")

    assert provider._sanitize_reasoning_output(_JSON_WITH_FENCE) == (
        _JSON_WITH_FENCE
    )
    assert provider.generate_score("sys", "user", 0, 3) == 1.0


@pytest.mark.optional
def test_valid_json_reply_keeps_quoted_think_tags(monkeypatch):
    provider = _make_provider(
        monkeypatch, _JSON_WITH_THINK_TAGS, "openai/o3-mini"
    )

    assert provider._sanitize_reasoning_output(_JSON_WITH_THINK_TAGS) == (
        _JSON_WITH_THINK_TAGS
    )


@pytest.mark.optional
def test_non_json_fenced_code_is_not_extracted(monkeypatch):
    reply = "<think>check the code</think>" + _FENCED_CODE_TEXT
    provider = _make_provider(monkeypatch, reply, "ollama/deepseek-r1")

    assert provider._sanitize_reasoning_output(reply) == _FENCED_CODE_TEXT
    assert provider.generate_score("sys", "user", 0, 3) == 1.0


@pytest.mark.optional
def test_citation_brackets_are_not_extracted(monkeypatch):
    reply = "<think>check</think>" + _CITATION_TEXT
    provider = _make_provider(monkeypatch, reply, "ollama/deepseek-r1")

    assert provider._sanitize_reasoning_output(reply) == _CITATION_TEXT


@pytest.mark.optional
@pytest.mark.parametrize(
    "reply, expected",
    [
        (
            '<think>reasoning</think>\n{"score": 2}',
            '{"score": 2}',
        ),
        (
            'Here is my rating:\n```json\n{"score": 2}\n```',
            '{"score": 2}',
        ),
        (
            "Code: ```python\nprint(x)\n```\n"
            'Result:\n```json\n{"score": 2}\n```',
            '{"score": 2}',
        ),
        (
            'I rate it as follows {"score": 2}',
            '{"score": 2}',
        ),
        (
            'Ratings:\n```\n[{"score": 1}, {"score": 3}]\n```',
            '[{"score": 1}, {"score": 3}]',
        ),
        (
            'Ratings:\n```json\n[{"score": 1}, 0, {"score": 3}]\n```',
            '[{"score": 1}, 0, {"score": 3}]',
        ),
        (
            'Important statements:\n```json\n["Rain fell."]\n```',
            '["Rain fell."]',
        ),
        (
            "Final score:\n```\n3\n```",
            "3",
        ),
    ],
)
def test_json_payload_is_still_extracted(monkeypatch, reply, expected):
    provider = _make_provider(monkeypatch, reply, "ollama/deepseek-r1")

    assert provider._sanitize_reasoning_output(reply) == expected

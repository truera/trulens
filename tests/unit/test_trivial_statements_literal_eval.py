"""Unit tests for parsing the trivial-statement filter reply.

The reply comes from the judge model, whose prompt contains the answer being
graded, so it must be parsed as a literal and never executed.
"""

from typing import ClassVar

import pytest
from trulens.feedback import llm_provider


class _MockEndpoint:
    def run_in_pace(self, func, *args, **kwargs):
        return func(*args, **kwargs)


class _ReplyStubProvider(llm_provider.LLMProvider):
    model_config: ClassVar[dict[str, str]] = {"extra": "allow"}

    def __init__(self, reply: str):
        super().__init__(endpoint=None, model_engine="mock-model")
        object.__setattr__(self, "endpoint", _MockEndpoint())
        object.__setattr__(self, "_reply", reply)

    def _create_chat_completion(self, prompt=None, messages=None, **kwargs):
        return self._reply


_EXECUTED = []


def _mark_executed():
    _EXECUTED.append(True)
    return ["injected"]


def test_list_literal_reply_is_parsed():
    provider = _ReplyStubProvider("['The sky is blue.']")
    assert provider._remove_trivial_statements([
        "Hello!",
        "The sky is blue.",
    ]) == ["The sky is blue."]


@pytest.mark.parametrize(
    "reply",
    [
        f"__import__('{__name__}')._mark_executed()",
        "[__import__('os').getpid()]",
    ],
)
def test_expression_reply_is_not_executed(reply):
    _EXECUTED.clear()
    provider = _ReplyStubProvider(reply)
    statements = ["Hello!", "The sky is blue."]
    with pytest.warns(UserWarning):
        assert provider._remove_trivial_statements(statements) == statements
    assert _EXECUTED == []


def test_non_string_list_reply_keeps_statements():
    provider = _ReplyStubProvider("[1, 2]")
    statements = ["Hello!", "The sky is blue."]
    assert provider._remove_trivial_statements(statements) == statements

# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""Cortex with reasoning models, for which `LLMProvider` adds
`reasoning_effort` to every scoring call."""

from typing import Any, Dict, List

import pytest

# trulens-providers-cortex is capped below Python 3.14 (snowflake-ml-python does
# not support 3.14 yet), so it is not installed in the 3.14 test environment.
pytest.importorskip(
    "trulens.providers.cortex",
    reason="trulens-providers-cortex is not installed",
)


def _stub_session():
    """A no-op Snowflake ``Session`` that opens no connection."""
    from snowflake import snowpark  # type: ignore[import-not-found]

    class _NoOpSession(snowpark.Session):
        def __init__(self):
            pass

    return _NoOpSession()


def _assert_relevance_prompt(prompt):
    """The judge got the system rubric and the question and answer."""
    assert [m["role"] for m in prompt] == ["system", "user"]
    assert "0 to 3" in prompt[0]["content"]
    assert "PROMPT: What is 2+2?" in prompt[1]["content"]
    assert "RESPONSE: 4" in prompt[1]["content"]


def _make_provider(monkeypatch, model_engine, complete_return):
    from trulens.providers.cortex import provider as cortex_provider

    calls: List[Dict[str, Any]] = []

    def fake_complete(*, model, prompt, options, session, stream, timeout):
        calls.append({"model": model, "prompt": prompt, "options": options})
        return complete_return

    # Replace the `complete` the provider imported from snowflake, so no
    # Snowflake account or network call is needed.
    monkeypatch.setattr(cortex_provider, "complete", fake_complete)

    provider = cortex_provider.Cortex(
        snowpark_session=_stub_session(), model_engine=model_engine
    )
    return provider, calls


@pytest.mark.optional
def test_reasoning_model_is_detected():
    """deepseek-r1 is a Cortex model that the base class treats as a
    reasoning model, which is what makes it send `reasoning_effort`."""
    from trulens.providers.cortex import provider as cortex_provider

    prov = cortex_provider.Cortex.model_construct(model_engine="deepseek-r1")
    assert prov._is_reasoning_model()


@pytest.mark.optional
def test_create_chat_completion_accepts_reasoning_effort(monkeypatch):
    """`reasoning_effort` is accepted and the call still reaches Cortex."""
    provider, calls = _make_provider(monkeypatch, "deepseek-r1", "cortex-ok")
    msgs = [{"role": "user", "content": "hi"}]

    out = provider._create_chat_completion(
        messages=msgs, reasoning_effort="medium"
    )

    assert out == "cortex-ok"
    assert len(calls) == 1
    assert calls[0]["model"] == "deepseek-r1"
    assert calls[0]["prompt"] == msgs
    assert "reasoning_effort" not in calls[0]["options"]


@pytest.mark.optional
def test_relevance_scores_with_reasoning_model(monkeypatch):
    """An LLM feedback on deepseek-r1 returns the judge's score."""
    provider, calls = _make_provider(monkeypatch, "deepseek-r1", '{"score": 2}')

    score = provider.relevance("What is 2+2?", "4")

    assert score == pytest.approx(2 / 3)
    assert len(calls) == 1
    assert calls[0]["model"] == "deepseek-r1"
    _assert_relevance_prompt(calls[0]["prompt"])


@pytest.mark.optional
def test_relevance_with_reasons_scores_with_reasoning_model(monkeypatch):
    """The with-reasons path on deepseek-r1 returns the score and reason."""
    provider, calls = _make_provider(
        monkeypatch,
        "deepseek-r1",
        '{"criteria": "c", "supporting_evidence": "because", "score": 3}',
    )

    score, reasons = provider.relevance_with_cot_reasons("What is 2+2?", "4")

    assert score == pytest.approx(1.0)
    assert "because" in reasons["reason"]
    assert len(calls) == 1
    assert calls[0]["model"] == "deepseek-r1"
    _assert_relevance_prompt(calls[0]["prompt"])


@pytest.mark.optional
def test_non_reasoning_model_unchanged(monkeypatch):
    """llama3.3-70b still gets temperature 0.0 and the same score."""
    provider, calls = _make_provider(
        monkeypatch, "llama3.3-70b", '{"score": 2}'
    )

    score = provider.relevance("What is 2+2?", "4")

    assert score == pytest.approx(2 / 3)
    assert calls[0]["options"]["temperature"] == 0.0


@pytest.mark.optional
def test_other_unknown_kwargs_still_rejected(monkeypatch):
    """Only `reasoning_effort` is dropped; other unsupported keyword
    arguments still raise as before."""
    provider, calls = _make_provider(monkeypatch, "deepseek-r1", "x")

    with pytest.raises(TypeError):
        provider._create_chat_completion(prompt="x", max_tokens=5)
    assert calls == []

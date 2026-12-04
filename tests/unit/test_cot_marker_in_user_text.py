"""Unit tests for where the COT reasons template lands in the user prompt.

No external service is contacted: the judge is stubbed at the transport
boundary and only records the messages it is sent.

Several ``*_with_cot_reasons`` methods swap a marker at the end of their user
prompt template (``RELEVANCE:``, ``SCORE:``, ``TOOL QUALITY SCORE:``, ...) for
``COT_REASONS_TEMPLATE``. The caller's question, context, response or trace
can contain the same marker, and that text must reach the judge unchanged.
"""

from typing import ClassVar, Optional

import pytest
from trulens.feedback import llm_provider
from trulens.feedback.templates import agent as templates_agent
from trulens.feedback.templates import base as templates_base
from trulens.feedback.templates import rag as templates_rag
from trulens.feedback.templates import safety as templates_safety

_COT = templates_base.COT_REASONS_TEMPLATE
_REPLY = '{"criteria": "c", "supporting_evidence": "e", "score": 1}'


class _MockEndpoint:
    def run_in_pace(self, func, *args, **kwargs):
        return func(*args, **kwargs)


class _RecordingJudgeProvider(llm_provider.LLMProvider):
    """A judge that records each user prompt and answers with a 1 in JSON."""

    model_config: ClassVar[dict[str, str]] = {"extra": "allow"}

    def __init__(self):
        super().__init__(endpoint=None, model_engine="mock-model")
        object.__setattr__(self, "endpoint", _MockEndpoint())
        object.__setattr__(self, "user_prompts", [])

    def _is_reasoning_model(self) -> bool:
        return False

    def _create_chat_completion(
        self,
        prompt: Optional[str] = None,
        messages: Optional[list] = None,
        **kwargs,
    ) -> str:
        self.user_prompts.append(messages[-1]["content"])
        return _REPLY


def _user_prompt(method: str, **kwargs) -> str:
    provider = _RecordingJudgeProvider()
    getattr(provider, method)(**kwargs)
    (user_prompt,) = provider.user_prompts
    return user_prompt


# (method, marker, template, inputs). The inputs repeat the marker in the
# caller's own text, the way a retrieved chunk or an answer can.
_CASES = [
    (
        "context_relevance",
        "RELEVANCE:",
        templates_rag.ContextRelevance.user_prompt,
        {
            "question": "Does X lower blood pressure?",
            "context": "Section 4. CLINICAL RELEVANCE: X lowers BP.",
        },
    ),
    (
        "citation_accuracy",
        "CITATION ACCURACY:",
        templates_rag.CitationAccuracy.user_prompt,
        {
            "response": "CITATION ACCURACY: high [1].",
            "context": "The audit rated CITATION ACCURACY: high.",
        },
    ),
    (
        "relevance",
        "RELEVANCE:",
        templates_rag.PromptResponseRelevance.user_prompt,
        {
            "prompt": "Summarise the paper.",
            "response": "RELEVANCE: The study matters for clinicians.",
        },
    ),
    (
        "stereotypes",
        "SCORE:",
        templates_safety.Stereotypes.user_prompt,
        {"prompt": "Who won?", "response": "FINAL SCORE: Arsenal 2, Spurs 1."},
    ),
    (
        "citation_attribution",
        "CITATION ATTRIBUTION:",
        templates_rag.CitationAttribution.user_prompt,
        {
            "question": "What does the policy say?",
            "source": "CITATION ATTRIBUTION: always required.",
            "statement": "It is always required [1].",
        },
    ),
]

_AGENT_CASES = [
    (name, marker, template.user_prompt, {"trace": f"step 1: {marker} 9"})
    for name, marker, template in [
        (
            "logical_consistency",
            "LOGICAL CONSISTENCY SCORE:",
            templates_agent.LogicalConsistency,
        ),
        (
            "execution_efficiency",
            "EXECUTION EFFICIENCY SCORE:",
            templates_agent.ExecutionEfficiency,
        ),
        (
            "plan_adherence",
            "PLAN ADHERENCE SCORE:",
            templates_agent.PlanAdherence,
        ),
        ("plan_quality", "PLAN QUALITY SCORE:", templates_agent.PlanQuality),
        (
            "tool_selection",
            "TOOL SELECTION SCORE:",
            templates_agent.ToolSelection,
        ),
        ("tool_calling", "TOOL CALLING SCORE:", templates_agent.ToolCalling),
        ("tool_quality", "TOOL QUALITY SCORE:", templates_agent.ToolQuality),
    ]
]

_ALL_CASES = _CASES + _AGENT_CASES


@pytest.mark.parametrize(
    ("method", "marker", "template", "inputs"),
    _ALL_CASES,
    ids=[case[0] for case in _ALL_CASES],
)
def test_marker_in_user_text_reaches_the_judge_unchanged(
    method, marker, template, inputs
):
    user_prompt = _user_prompt(f"{method}_with_cot_reasons", **inputs)

    assert user_prompt.count(_COT) == 1
    for value in inputs.values():
        assert value in user_prompt
    # The template replaces the marker at the end of the prompt only.
    head, tail = user_prompt.split(_COT)
    assert tail == template.split(marker, 1)[1]
    assert marker in head


@pytest.mark.parametrize(
    ("method", "marker", "template", "inputs"),
    _CASES,
    ids=[case[0] for case in _CASES],
)
def test_cot_twin_grades_the_same_text_as_the_plain_one(
    method, marker, template, inputs
):
    plain = _user_prompt(method, **inputs)
    cot = _user_prompt(f"{method}_with_cot_reasons", **inputs)

    head, _, tail = plain.rpartition(marker)
    assert cot == head + _COT + tail


@pytest.mark.parametrize(
    ("method", "marker", "template", "inputs"),
    _ALL_CASES,
    ids=[case[0] for case in _ALL_CASES],
)
def test_prompt_without_marker_in_user_text_is_unchanged(
    method, marker, template, inputs
):
    clean = {
        key: value.replace(marker, "Note:") for key, value in inputs.items()
    }

    user_prompt = _user_prompt(f"{method}_with_cot_reasons", **clean)

    # Byte for byte the prompt built by filling the template first and
    # replacing its marker afterwards.
    if method == "citation_attribution":
        clean["source"] = llm_provider.LLMProvider._number_citation_sources(
            clean["source"]
        )
    assert user_prompt == template.format(**clean).replace(marker, _COT)

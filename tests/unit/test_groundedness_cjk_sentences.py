"""Unit tests for how groundedness splits Chinese and Japanese statements.

No external service is contacted and NLTK data is not downloaded: Punkt is
replaced by a stand-in that returns what it returns for text without ASCII
sentence punctuation, the whole text as one sentence.

Groundedness judges a statement sentence by sentence. Punkt only ends a
sentence at ASCII punctuation followed by whitespace, so a Chinese or Japanese
answer, whose sentences end in `。`, `！` or `？` with no space, was judged as
one sentence.
"""

import json
import re
from typing import ClassVar

import pytest
from trulens.core.feedback import feedback as core_feedback
from trulens.feedback import llm_provider
from trulens.feedback.templates import rag as templates_rag

_MAX_SCORE = 3
_STATEMENT_LINE = re.compile(r"^STATEMENT: (.*)$", re.MULTILINE)


@pytest.fixture
def punkt_without_cjk(monkeypatch):
    """Punkt keeps text without ASCII sentence punctuation in one piece."""
    monkeypatch.setattr(llm_provider.nltk, "download", lambda *a, **k: True)
    monkeypatch.setattr(
        llm_provider, "sent_tokenize", lambda text: [text] if text else []
    )


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        (
            "東京は日本の首都です。大阪は二番目に大きい都市です！",
            ["東京は日本の首都です。", "大阪は二番目に大きい都市です！"],
        ),
        (
            "北京是中国的首都。上海是最大的城市？",
            ["北京是中国的首都。", "上海是最大的城市？"],
        ),
        (
            "他说：“好。”然后走了。最后一句没有句号",
            ["他说：“好。”然后走了。", "最后一句没有句号"],
        ),
        # Punctuation inside a quoted title or quoted speech does not end
        # the sentence.
        (
            "影片《你好吗？》于去年上映。它获得了奖项。",
            ["影片《你好吗？》于去年上映。", "它获得了奖项。"],
        ),
        (
            "彼は「本当？」と聞いた。私は「はい。」と答えた。",
            ["彼は「本当？」と聞いた。", "私は「はい。」と答えた。"],
        ),
        # A curly apostrophe inside a title or quote does not close it.
        (
            "《D’Arcy 去哪？》是这次活动的名称。下一场明天开始。",
            ["《D’Arcy 去哪？》是这次活动的名称。", "下一场明天开始。"],
        ),
        (
            "彼は「O’Connor は来ますか？」と聞いた。私は待った。",
            ["彼は「O’Connor は来ますか？」と聞いた。", "私は待った。"],
        ),
        (
            "「行こう。」「うん。」",
            ["「行こう。」「うん。」"],
        ),
        # A closing mark right after the punctuation stays with its sentence,
        # also when its opening mark was in an earlier Punkt sentence.
        ("好了。」然后走了。", ["好了。」", "然后走了。"]),
        ("真的吗？！我不信。", ["真的吗？！", "我不信。"]),
        ("The sky is blue.", ["The sky is blue."]),
        ("", []),
    ],
)
def test_split_sentences_ends_at_full_width_punctuation(
    punkt_without_cjk, statement, expected
):
    assert llm_provider._split_sentences(statement) == expected


def test_split_sentences_keeps_punkt_sentences(monkeypatch):
    monkeypatch.setattr(
        llm_provider,
        "sent_tokenize",
        lambda text: ["The sky is blue.", "Grass is green."],
    )
    assert llm_provider._split_sentences(
        "The sky is blue. Grass is green."
    ) == ["The sky is blue.", "Grass is green."]


class _MockEndpoint:
    def run_in_pace(self, func, *args, **kwargs):
        return func(*args, **kwargs)


class _RecordingProvider(llm_provider.LLMProvider):
    """Grades every statement at the top of the scale and records the exact
    statement each groundedness judge call received."""

    model_config: ClassVar[dict[str, str]] = {"extra": "allow"}

    def __init__(self):
        super().__init__(endpoint=None, model_engine="mock-model")
        object.__setattr__(self, "endpoint", _MockEndpoint())
        object.__setattr__(self, "judged", [])

    def _is_reasoning_model(self) -> bool:
        return False

    def _create_chat_completion(
        self,
        prompt: str | None = None,
        messages: list | None = None,
        response_format=None,
        **kwargs,
    ):
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else (prompt or "")
        if system == templates_rag.Trivial.system_prompt:
            return re.search(r"\[.*\]", user, re.DOTALL).group(0)
        if system.startswith("You are a ABSTENTION classifier"):
            return json.dumps({
                "criteria": "c",
                "supporting_evidence": "e",
                "score": 0,
            })
        if user.startswith("SOURCE:"):
            self.judged.append(_STATEMENT_LINE.search(user).group(1))
        return json.dumps({
            "criteria": "c",
            "supporting_evidence": "e",
            "score": _MAX_SCORE,
        })


@pytest.mark.parametrize("method", ["standard", "answerability"])
def test_groundedness_judges_each_japanese_sentence(punkt_without_cjk, method):
    provider = _RecordingProvider()
    configs = core_feedback.GroundednessConfigs(
        use_sent_tokenize=True, filter_trivial_statements=False
    )
    statement = "東京は日本の首都です。大阪は二番目に大きい都市です。"
    kwargs = dict(
        source="東京は日本の首都で、大阪は二番目に大きい都市である。",
        statement=statement,
        groundedness_configs=configs,
        max_score_val=_MAX_SCORE,
    )
    if method == "answerability":
        provider.groundedness_measure_with_cot_reasons_consider_answerability(
            question="日本の都市について教えてください。", **kwargs
        )
    else:
        provider.groundedness_measure_with_cot_reasons(**kwargs)

    assert sorted(provider.judged) == sorted([
        "東京は日本の首都です。",
        "大阪は二番目に大きい都市です。",
    ])

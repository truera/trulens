"""Deterministic (non-LLM) feedback metrics."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_FALLBACK_PHRASES",
    "conversation_repetition",
    "judge_agreement",
]


#: Fallback phrases checked by [conversation_repetition][trulens.feedback.
#: deterministic.conversation_repetition]. Matched case-insensitively as
#: substrings of an assistant reply. Users can override via the
#: `fallback_phrases` argument.
DEFAULT_FALLBACK_PHRASES: Tuple[str, ...] = (
    "i'm sorry, i can't help with that",
    "i'm sorry, but i can't help with that",
    "i don't understand",
    "could you rephrase",
    "could you please rephrase",
    "as an ai language model",
)

#: Roles read as the assistant, in records and as transcript speaker labels.
_ASSISTANT_ROLES = frozenset({"assistant", "ai", "bot"})

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_ASSISTANT_LINE_RE = re.compile(
    r"^\s*(?:turn\s+\d+\s+)?(?:"
    + "|".join(map(re.escape, sorted(_ASSISTANT_ROLES)))
    + r")\s*:\s*(.*?)\s*$",
    re.IGNORECASE,
)


def _tokenize(text: str) -> List[str]:
    """Split text into lowercase alphanumeric tokens."""
    return _TOKEN_RE.findall(text.lower())


def _assistant_text(record: Any) -> Optional[str]:
    """Extract the assistant utterance from a single conversation record."""
    if hasattr(record, "main_output"):
        output = record.main_output
        return str(output) if output is not None else None
    if isinstance(record, dict):
        if record.get("output") is not None:
            return str(record["output"])
        role = str(record.get("role", record.get("speaker", ""))).lower()
        content = record.get(
            "content", record.get("text", record.get("message"))
        )
        if role in _ASSISTANT_ROLES and content is not None:
            return str(content)
        return None
    return None


def _assistant_turns_from_transcript(transcript: str) -> List[str]:
    """Extract assistant utterances from a transcript string.

    A message continues on the blank lines and on the lines indented deeper
    than its first line, which is how `conversation_to_prompt` writes a
    message that spans several lines. Any other line starts another
    message, whatever its speaker label, so a line such as `Critic: ...`
    is not added to the reply above it.

    A reply starts at a line labeled with an assistant role (`assistant:`,
    `ai:` or `bot:`, as for records). Returns an empty list when no such
    line is present, so a transcript with only user turns agrees with the
    records path on "no assistant turns" instead of being scored as one
    turn.
    """
    replies: List[List[str]] = []
    reply: Optional[List[str]] = None
    message_indent: Optional[int] = None
    for line in transcript.splitlines():
        text = line.strip()
        indent = len(line) - len(line.lstrip())
        if not text or (message_indent is not None and indent > message_indent):
            if reply is not None:
                reply.append(text)
            continue
        message_indent = indent
        match = _ASSISTANT_LINE_RE.match(line)
        reply = [match.group(1)] if match else None
        if reply is not None:
            replies.append(reply)
    return [text for lines in replies if (text := "\n".join(lines).strip())]


def _assistant_turns(records: List[Any] | str) -> List[str]:
    """Extract assistant utterances, in order, from conversation records."""
    if isinstance(records, str):
        return _assistant_turns_from_transcript(records)
    turns: List[str] = []
    for record in records:
        text = _assistant_text(record)
        if text:
            turns.append(text)
    return turns


def _ngram_repetition(tokens: Sequence[str], n: int) -> float:
    """Fraction of n-grams in `tokens` that are repeats (0 = none)."""
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - len(set(ngrams)) / len(ngrams)


def _lcs_length(first: Sequence[str], second: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token sequences."""
    prev = [0] * (len(second) + 1)
    for token in first:
        curr = [0]
        for j, other in enumerate(second, start=1):
            if token == other:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[j - 1]))
        prev = curr
    return prev[-1]


def _rouge_l_f1(first: Sequence[str], second: Sequence[str]) -> float:
    """ROUGE-L F1 between two token sequences (0 = disjoint, 1 = same)."""
    if not first or not second:
        return 0.0
    lcs = _lcs_length(first, second)
    if lcs == 0:
        return 0.0
    precision = lcs / len(first)
    recall = lcs / len(second)
    return 2 * precision * recall / (precision + recall)


def _fallback_signal(text: str, phrases: Sequence[str]) -> float:
    """1.0 if `text` contains a known fallback phrase, else 0.0."""
    lowered = text.lower()
    return 1.0 if any(phrase in lowered for phrase in phrases) else 0.0


def _low_diversity_signal(tokens: Sequence[str]) -> float:
    """Low lexical diversity signal in [0, 1].

    Normal prose has a type-token ratio near 1.0, so the raw `1 - TTR`
    is rescaled to only fire when diversity is substantially below that:
    0.0 for short replies or TTR above 0.7.
    """
    if len(tokens) < 4:
        return 0.0
    raw = 1.0 - len(set(tokens)) / len(tokens)
    return max(0.0, (raw - 0.3) / 0.7)


def _combine_signals(signals: Sequence[float]) -> float:
    """Combine repetition signals into one score in [0, 1].

    Uses the noisy-OR form `1 - prod(1 - s)`: a turn scores high if *any*
    signal fires strongly. A plain mean cannot satisfy the acceptance
    criteria -- two identical non-fallback replies would score only 0.25
    (0.75 after the `1 -` flip), above the required 0.5 threshold -- while
    this form scores exact repeats at 1.0 and stays near 0.0 when no
    signal fires.
    """
    remaining = 1.0
    for signal in signals:
        remaining *= 1.0 - min(max(signal, 0.0), 1.0)
    return 1.0 - remaining


def conversation_repetition(
    records: List[Any] | str,
    fallback_phrases: Optional[Sequence[str]] = None,
    ngram_orders: Sequence[int] = (2, 3, 4),
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Score how repetitious the assistant's replies are (deterministic).

    For each assistant turn this computes four signals -- n-gram repetition
    within the reply, ROUGE-L overlap with the previous assistant reply,
    use of a known fallback phrase, and low lexical diversity -- combines
    them into a per-turn repetition score, and returns `1 -` the worst
    turn's score. No LLM calls are made.

    When the conversation contains no assistant turns to judge, the score
    is `None` rather than the maximum `1.0`, so that "no data" stays out
    of any average over conversations; `meta` still reports
    `num_assistant_turns` as 0.

    Example:
        ```python
        from trulens.core import Metric
        from trulens.feedback.deterministic import conversation_repetition

        feedback = Metric(implementation=conversation_repetition)
        feedback = feedback.on_conversation()
        ```

    Args:
        records: The ordered conversation records, or a transcript string.
            Records may be objects with `main_input`/`main_output`, dicts
            with `input`/`output`, or dicts with `role`/`content`, where the
            roles assistant, ai and bot are the assistant. In a transcript,
            a reply starts at an `assistant:`, `ai:` or `bot:` line and
            continues on the lines indented below it, as
            `conversation_to_prompt` writes them, and the next unindented
            line starts another message.
        fallback_phrases: Phrases marking a fallback reply, matched
            case-insensitively. Defaults to
            [DEFAULT_FALLBACK_PHRASES][trulens.feedback.deterministic.
            DEFAULT_FALLBACK_PHRASES]. An empty sequence turns the
            fallback signal off.
        ngram_orders: n-gram orders used for the within-reply repetition
            signal.

    Returns:
        Tuple[Optional[float], Dict[str, Any]]: A tuple of the
            conversation score between 0.0 (fully repetitious) and 1.0
            (no repetition) -- or `None` when there is nothing to
            measure -- and a meta dict with the per-turn signal
            breakdown, the worst turn, and the number of assistant turns.
    """
    if fallback_phrases is None:
        fallback_phrases = DEFAULT_FALLBACK_PHRASES
    phrases = tuple(phrase.lower() for phrase in fallback_phrases)
    replies = _assistant_turns(records)

    if not replies:
        return (
            None,
            {
                "turns": {},
                "worst_turn": None,
                "num_assistant_turns": 0,
            },
        )

    turns: Dict[int, Dict[str, Any]] = {}
    prev_tokens: Optional[List[str]] = None
    worst_score = 0.0
    worst_turn: Optional[int] = None

    for idx, reply in enumerate(replies, start=1):
        tokens = _tokenize(reply)
        ngram = sum(_ngram_repetition(tokens, n) for n in ngram_orders) / len(
            ngram_orders
        )
        # Squared to discount incidental shared phrases ("the city");
        # exact duplicates still score 1.0.
        overlap = (
            _rouge_l_f1(tokens, prev_tokens) ** 2
            if prev_tokens is not None
            else 0.0
        )
        fallback = _fallback_signal(reply, phrases)
        diversity = _low_diversity_signal(tokens)
        score = _combine_signals([ngram, overlap, fallback, diversity])
        turns[idx] = {
            "ngram_repetition": round(ngram, 4),
            "overlap_with_previous": round(overlap, 4),
            "fallback_phrase": fallback,
            "lexical_diversity": round(diversity, 4),
            "score": round(score, 4),
            "overlaps_turn": idx - 1 if overlap > 0.0 else None,
        }
        if score > worst_score:
            worst_score = score
            worst_turn = idx
        prev_tokens = tokens

    meta: Dict[str, Any] = {
        "turns": turns,
        "worst_turn": worst_turn,
        "num_assistant_turns": len(replies),
    }
    return (round(1.0 - worst_score, 4), meta)


def _is_missing_rating(label: Any) -> bool:
    """True when `label` is a missing rating rather than a category.

    A rating is missing when it is None (the value TruLens records
    for an evaluation that failed, was skipped, or has not run) or
    when it is a value that is not a number, in any spelling its
    container carries. NaN is not equal to itself, so the test of
    inequality with itself catches float, NumPy, and Decimal NaNs
    and pandas NaT at every width; a comparison that returns a
    missing marker that is not a boolean (pandas NA) counts as
    missing too. Ordinary labels, strings included, are equal to
    themselves and never missing.
    """
    if label is None:
        return True
    if isinstance(label, float) and math.isnan(label):
        return True
    try:
        unequal = label != label
    except Exception:
        return False
    if isinstance(unequal, bool):
        return unequal
    try:
        return bool(unequal)
    except Exception:
        return True


def _validate_rating_pair(
    ratings_a: Sequence[Any], ratings_b: Sequence[Any]
) -> Tuple[List[Any], List[Any]]:
    """Materialize a pair of rating sequences as lists, or raise.

    Pairing is positional, so both inputs must be ordered sequences of
    the same length, and that length must not be zero. Sets and
    frozensets have no pairing order, a mapping's keys are not a
    rating sequence, and a bare string is a single label rather than
    a sequence of them, so those are refused rather than silently
    mispaired. Other ordered iterables (tuples, NumPy arrays, pandas
    Series, generators) are materialized as lists. Labels must be
    hashable so they can be counted, and missing labels are refused:
    a missing rating (None, or a value that is not a number, such as
    NaN in any spelling its container carries) is not a category, so
    counting one would corrupt the counts without any sign of it,
    and two missing ratings on the same item would even count as an
    agreement.
    """
    materialized: List[List[Any]] = []
    for name, ratings in (
        ("ratings_a", ratings_a),
        ("ratings_b", ratings_b),
    ):
        if isinstance(ratings, (str, bytes, set, frozenset, dict)):
            raise TypeError(
                f"{name} must be a sequence of ratings (e.g. a list or "
                f"tuple); got {type(ratings).__name__}."
            )
        try:
            materialized.append(list(ratings))
        except TypeError:
            raise TypeError(
                f"{name} must be a sequence of ratings (e.g. a list or "
                f"tuple); got {type(ratings).__name__}."
            ) from None
    first, second = materialized
    if len(first) != len(second):
        raise ValueError(
            "ratings_a and ratings_b must have the same length; got "
            f"{len(first)} and {len(second)}."
        )
    if not first:
        raise ValueError("ratings_a and ratings_b must not be empty.")
    for ratings in (first, second):
        for label in ratings:
            try:
                hash(label)
            except TypeError:
                raise TypeError(
                    f"Ratings must be hashable; got {label!r}."
                ) from None
            if _is_missing_rating(label):
                raise ValueError(
                    "Ratings must not be missing; a missing rating "
                    "(None or a not-a-number value) is not a "
                    "category, so missing ratings cannot be counted."
                )
    return first, second


def judge_agreement(
    ratings_a: Sequence[Any],
    ratings_b: Sequence[Any],
) -> Tuple[float, Dict[str, Any]]:
    """Cohen's kappa between two paired categorical rating sequences.

    Measures how much two judges or graders agree on the same items,
    beyond the agreement expected by chance from their marginal label
    distributions. This is the standard check on whether an LLM judge's
    categorical verdicts can stand in for a second judge's (or a human
    grader's): a judge whose kappa against a reference rater is near
    chance is not measuring what the reference measures, whatever its
    raw agreement rate says. No LLM calls are made; the statistic is
    computed directly from the label counts.

    The returned score is Cohen's kappa rescaled into [0.0, 1.0] as
    (kappa + 1.0) / 2.0, so it sits in the range feedback scores use:
    1.0 is perfect agreement, 0.5 is agreement at the level expected
    by chance, and 0.0 is perfect disagreement. The rescale keeps the
    worst possible agreement from colliding with UNPARSABLE_SCORE, the
    sentinel TruLens stores when a judge produces nothing parseable:
    a record of perfect disagreement used to return exactly -1.0 and
    was read as a judge failure everywhere downstream. The raw kappa
    stays in the returned meta under cohens_kappa, so a caller that
    needs the standard [-1.0, 1.0] value, or the scikit-learn check,
    reads it there.
    When both sequences are constant on the
    same single category, the agreement expected by chance is 1.0
    and kappa is formally undefined (scikit-learn returns NaN there);
    this function returns 1.0, since the raters did agree on every
    item. That convention applies only to that case.

    Float labels are categories, not scores: values are compared
    exactly, with no thresholding, as scikit-learn's
    cohen_kappa_score does. A caller with continuous scores should
    threshold them into categories before calling.

    Example:
        ```python
        from trulens.feedback.deterministic import judge_agreement

        score, meta = judge_agreement(
            ["pass", "fail", "pass", "fail"],
            ["pass", "fail", "fail", "fail"],
        )
        # score == 0.75, meta["cohens_kappa"] == 0.5,
        # meta["observed_agreement"] == 0.75
        ```

    The function can also be wrapped in a `Metric`, with selectors
    supplying the two rating lists:

        ```python
        from trulens.core import Metric
        from trulens.core import Selector
        from trulens.feedback.deterministic import judge_agreement
        from trulens.otel.semconv.trace import SpanAttributes

        feedback = Metric(implementation=judge_agreement).on({
            "ratings_a": Selector(
                span_type=SpanAttributes.SpanType.GENERATION,
                span_attribute="judge_a.verdict",
                collect_list=True,
            ),
            "ratings_b": Selector(
                span_type=SpanAttributes.SpanType.GENERATION,
                span_attribute="judge_b.verdict",
                collect_list=True,
            ),
        })
        ```

    The selectors gather one list per span, so the example needs a
    single span holding each judge's whole verdict list. Verdicts
    spread one per span are not gathered into one list: each span
    hands the function a bare string, which it refuses with a
    TypeError.

    Args:
        ratings_a: The first rater's categorical labels, one per item,
            in item order. Labels may be any hashable values (strings,
            ints, enums, ...). A label may not be missing: None and
            values that are not a number (NaN in any spelling its
            container carries, pandas NA, pandas NaT) raise instead
            of counting as a category.
        ratings_b: The second rater's labels for the same items, in
            the same order.

    Returns:
        Tuple[float, Dict[str, Any]]: the rescaled score
            (kappa + 1.0) / 2.0 in [0.0, 1.0], and a meta dict with
            `cohens_kappa` (the raw Cohen's kappa), `observed_agreement`
            and `expected_agreement` (the two proportions kappa is
            computed from), `num_ratings`, `num_agreements`,
            `num_disagreements`, `categories` (every label either rater
            used, in order of first appearance), and `confusion`, the full
            count matrix as `{a_label: {b_label: count}}` including
            zero counts.

    Raises:
        TypeError: If either input is not a sequence of ratings, or a
            rating is unhashable.
        ValueError: If the sequences differ in length, are empty, or
            contain a missing rating.
    """
    first, second = _validate_rating_pair(ratings_a, ratings_b)
    n = len(first)

    categories: List[Any] = []
    counts_a: Dict[Any, int] = {}
    counts_b: Dict[Any, int] = {}
    for label in first + second:
        if label not in counts_a:
            categories.append(label)
            counts_a[label] = 0
            counts_b[label] = 0
    confusion: Dict[Any, Dict[Any, int]] = {
        a_label: {b_label: 0 for b_label in categories}
        for a_label in categories
    }

    agreements = 0
    for a_label, b_label in zip(first, second):
        counts_a[a_label] += 1
        counts_b[b_label] += 1
        confusion[a_label][b_label] += 1
        if a_label == b_label:
            agreements += 1

    observed = agreements / n
    expected = sum(counts_a[c] * counts_b[c] for c in categories) / (n * n)
    if expected == 1.0:
        # Both raters constant on one shared category: kappa's
        # denominator is 0, and the raters agreed on every item.
        kappa = 1.0
    else:
        kappa = (observed - expected) / (1.0 - expected)

    meta: Dict[str, Any] = {
        "cohens_kappa": kappa,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "num_ratings": n,
        "num_agreements": agreements,
        "num_disagreements": n - agreements,
        "categories": categories,
        "confusion": confusion,
    }
    # Rescale into the [0.0, 1.0] range feedback scores use. The raw
    # kappa of exactly -1.0 is the UNPARSABLE_SCORE sentinel, so
    # returning it made perfect disagreement read as a judge failure.
    return ((kappa + 1.0) / 2.0, meta)

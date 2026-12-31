import asyncio
from contextlib import contextmanager
import inspect
import logging
import math
from typing import Optional

from opentelemetry import trace as otel_trace
from trulens.core.metric import metric as core_metric
from trulens.core.utils import constants as constants_utils
from trulens.core.utils import threading as threading_utils
from trulens.experimental.otel_tracing.core.session import TRULENS_SERVICE_NAME
from trulens.experimental.otel_tracing.core.span import (
    set_general_span_attributes,
)
from trulens.otel.semconv.trace import SpanAttributes

logger = logging.getLogger(__name__)


def _validate_feedback_score(score: float) -> None:
    """Reject failed evaluations before applying a guardrail threshold."""
    if not math.isfinite(score) or score == constants_utils.UNPARSABLE_SCORE:
        raise ValueError(
            "Guardrail feedback must return a finite score, not an "
            f"unparsable-score sentinel ({constants_utils.UNPARSABLE_SCORE}); "
            f"got {score!r}."
        )


@contextmanager
def _guardrail_span(name: str, threshold: float):
    """Context manager that emits a GUARDRAIL span with standard attributes.

    Yields the span so callers can set SCORE and PASSED after computing them,
    ensuring the span duration covers the actual feedback evaluation work.
    """
    tracer = otel_trace.get_tracer_provider().get_tracer(TRULENS_SERVICE_NAME)
    with tracer.start_as_current_span(name) as span:
        set_general_span_attributes(span, SpanAttributes.SpanType.GUARDRAIL)
        span.set_attribute(SpanAttributes.GUARDRAIL.NAME, name)
        span.set_attribute(SpanAttributes.GUARDRAIL.THRESHOLD, threshold)
        yield span


class context_filter:
    """Provides a decorator to filter contexts based on a given feedback and threshold.

    A non-finite or unparsable (-1.0) feedback score excludes only the affected
    context and logs a warning. Other contexts are evaluated normally.

    Contexts are evaluated in parallel, but the kept contexts are returned in
    the order the decorated function produced them, and one GUARDRAIL span
    per context is emitted in that same order.

    Args:
        feedback: The feedback object to use for filtering.

        threshold: A context's score must be strictly above this value when
            `higher_is_better` is True, or strictly below it otherwise.
            Scores equal to the threshold are excluded.

        keyword_for_prompt: Keyword argument to decorator to use for prompt.

    Example:
        ```python
        from trulens.core.guardrails.base import context_filter

        feedback = Feedback(provider.context_relevance, name="Context Relevance")

        class RAG_from_scratch:
            ...
            @context_filter(feedback, 0.5, "query")
            def retrieve(self, *, query: str) -> list:
                results = vector_store.query(
                    query_texts=query,
                    n_results=3
                )
                return [doc for sublist in results['documents'] for doc in sublist]
            ...
        ```
    """

    def __init__(
        self,
        feedback: core_metric.Metric,
        threshold: float,
        keyword_for_prompt: Optional[str] = None,
    ):
        self.feedback = feedback
        self.threshold = threshold
        self.keyword_for_prompt = keyword_for_prompt

    def __call__(self, func):
        sig = inspect.signature(func)

        if self.keyword_for_prompt is not None:
            if self.keyword_for_prompt not in sig.parameters:
                raise TypeError(
                    f"Keyword argument '{self.keyword_for_prompt}' not found in `{func.__name__}` signature."
                )
        else:
            # For backwards compatibility, allow inference of keyword_for_prompt:
            first_arg = list(k for k in sig.parameters.keys() if k != "self")[0]
            self.keyword_for_prompt = first_arg
            logger.warning(
                f"Assuming `{self.keyword_for_prompt}` is the `{func.__name__}` arg to filter. "
                "Specify `keyword_for_prompt` to avoid this warning."
            )

        def _score_result(result) -> tuple:
            """Validate one feedback score and decide `passed`; returns (result, passed)."""
            if not isinstance(result, float):
                raise ValueError(
                    "`context_filter` can only be used with feedback functions that return a float."
                )
            try:
                _validate_feedback_score(result)
            except ValueError:
                logger.warning(
                    "Excluding context with invalid guardrail score %r.",
                    result,
                )
                return result, False
            passed = (
                self.feedback.higher_is_better and result > self.threshold
            ) or (
                not self.feedback.higher_is_better and result < self.threshold
            )
            return result, passed

        if inspect.iscoroutinefunction(func):

            async def wrapper(*args, **kwargs):
                bindings = sig.bind(*args, **kwargs)
                contexts = await func(*args, **kwargs)
                # Materialize once: `contexts` may be a one-shot iterator (a generator
                # or `map` object), and consuming it below would leave nothing to zip.
                contexts = list(contexts)
                guardrail_name = getattr(self.feedback, "name", func.__name__)
                prompt_value = bindings.arguments[self.keyword_for_prompt]

                # Score contexts in parallel without blocking the event loop:
                # each synchronous judge call runs in a worker thread. Results
                # are read back in input order so the kept contexts (and their
                # GUARDRAIL spans) keep the retriever's ranking.
                async def _evaluate_context(context):
                    result = await asyncio.to_thread(
                        self.feedback, prompt_value, context
                    )
                    return _score_result(result)

                results = await asyncio.gather(*[
                    _evaluate_context(context) for context in contexts
                ])

                filtered = []
                for context, (result, passed) in zip(contexts, results):
                    with _guardrail_span(
                        guardrail_name, self.threshold
                    ) as span:
                        span.set_attribute(
                            SpanAttributes.GUARDRAIL.SCORE, result
                        )
                        span.set_attribute(
                            SpanAttributes.GUARDRAIL.PASSED, passed
                        )
                    if passed:
                        filtered.append(context)
                return filtered

        else:

            def wrapper(*args, **kwargs):
                bindings = sig.bind(*args, **kwargs)
                contexts = func(*args, **kwargs)
                guardrail_name = getattr(self.feedback, "name", func.__name__)

                def _evaluate_context(context) -> tuple:
                    """Evaluate feedback for one context; returns (result, passed)."""
                    result = self.feedback(
                        bindings.arguments[self.keyword_for_prompt], context
                    )
                    return _score_result(result)

                # Contexts are scored in parallel, but results are read back in
                # input order so the kept contexts (and their GUARDRAIL spans)
                # keep the retriever's ranking instead of judge completion order.
                with threading_utils.ThreadPoolExecutor(
                    max_workers=max(1, len(contexts))
                ) as ex:
                    futures = [
                        ex.submit(_evaluate_context, context)
                        for context in contexts
                    ]
                    filtered = []
                    for context, future in zip(contexts, futures):
                        result, passed = future.result()
                        with _guardrail_span(
                            guardrail_name, self.threshold
                        ) as span:
                            span.set_attribute(
                                SpanAttributes.GUARDRAIL.SCORE, result
                            )
                            span.set_attribute(
                                SpanAttributes.GUARDRAIL.PASSED, passed
                            )
                        if passed:
                            filtered.append(context)
                    return filtered

        # note: the following information is manually written to the wrapper because @functools.wraps(func) causes breaking of the method.
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper.__signature__ = sig
        return wrapper


class block_input:
    """Provides a decorator to block input based on a given feedback and threshold.

    A non-finite or unparsable (-1.0) feedback score raises `ValueError`
    before the decorated function is called.

    Args:
        feedback: The feedback object to use for blocking.
        threshold: The minimum feedback value required for a context to be included.
        keyword_for_prompt: Keyword argument to decorator to use for prompt.
        return_value: The value to return if the input is blocked. Defaults to None.

    Example:
        ```python
        from trulens.core.guardrails.base import block_input

        feedback = Feedback(provider.criminality, higher_is_better = False)

        class safe_input_chat_app:
            @instrument()
            @block_input(feedback=feedback,
                threshold=0.9,
                keyword_for_prompt="question",
                return_value="I couldn't find an answer to your question.")
            def generate_completion(self, question: str) -> str:
                completion = (
                    oai_client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        messages=[
                            {
                                "role": "user",
                                "content": f"{question}",
                            }
                        ],
                    )
                    .choices[0]
                    .message.content
                )
                return completion
        ```
    """

    def __init__(
        self,
        feedback: core_metric.Metric,
        threshold: float,
        keyword_for_prompt: Optional[str] = None,
        return_value: Optional[str] = None,
    ):
        self.feedback = feedback
        self.threshold = threshold
        self.keyword_for_prompt = keyword_for_prompt
        self.return_value = return_value

    def __call__(self, func):
        sig = inspect.signature(func)

        if self.keyword_for_prompt is not None:
            if self.keyword_for_prompt not in sig.parameters:
                raise TypeError(
                    f"Keyword argument '{self.keyword_for_prompt}' not found in `{func.__name__}` signature."
                )
        else:
            # For backwards compatibility, allow inference of keyword_for_prompt:
            first_arg = list(k for k in sig.parameters.keys() if k != "self")[0]
            self.keyword_for_prompt = first_arg
            logger.warning(
                f"Assuming `{self.keyword_for_prompt}` is the `{func.__name__}` arg to block on. "
                "Specify `keyword_for_prompt` to avoid this warning."
            )

        def _score(keyword_value):
            """Run the feedback on the input; returns (result, blocked)."""
            result = self.feedback(keyword_value)
            if not isinstance(result, float):
                raise ValueError(
                    "`block_input` can only be used with feedback functions that return a float."
                )
            _validate_feedback_score(result)
            blocked = (
                self.feedback.higher_is_better and result < self.threshold
            ) or (
                not self.feedback.higher_is_better and result > self.threshold
            )
            return result, blocked

        if inspect.iscoroutinefunction(func):

            async def wrapper(*args, **kwargs):
                bindings = sig.bind(*args, **kwargs)
                keyword_value = bindings.arguments[self.keyword_for_prompt]
                guardrail_name = getattr(self.feedback, "name", func.__name__)

                with _guardrail_span(guardrail_name, self.threshold) as span:
                    result, blocked = await asyncio.to_thread(
                        _score, keyword_value
                    )
                    span.set_attribute(SpanAttributes.GUARDRAIL.SCORE, result)
                    span.set_attribute(
                        SpanAttributes.GUARDRAIL.PASSED, not blocked
                    )

                if blocked:
                    return self.return_value

                return await func(*args, **kwargs)

        else:

            def wrapper(*args, **kwargs):
                bindings = sig.bind(*args, **kwargs)
                keyword_value = bindings.arguments[self.keyword_for_prompt]
                guardrail_name = getattr(self.feedback, "name", func.__name__)

                with _guardrail_span(guardrail_name, self.threshold) as span:
                    result, blocked = _score(keyword_value)
                    span.set_attribute(SpanAttributes.GUARDRAIL.SCORE, result)
                    span.set_attribute(
                        SpanAttributes.GUARDRAIL.PASSED, not blocked
                    )

                if blocked:
                    return self.return_value

                return func(*args, **kwargs)

        # note: the following information is manually written to the wrapper because @functools.wraps(func) causes breaking of the method.
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper.__signature__ = sig
        return wrapper


class block_output:
    """Provides a decorator to block output based on a given feedback and threshold.

    A non-finite or unparsable (-1.0) feedback score raises `ValueError`
    instead of returning the decorated function's output.

    Args:
        feedback: The feedback object to use for blocking. It must only take a single argument.
        threshold: The minimum feedback value required for a context to be included.
        return_value: The value to return if the input is blocked. Defaults to None.

    Example:
        ```python
        from trulens.core.guardrails.base import block_output

        feedback = Feedback(provider.criminality, higher_is_better = False)

        class safe_output_chat_app:
            @instrument()
            @block_output(feedback = feedback,
                threshold = 0.5,
                return_value = "Sorry, I couldn't find an answer to your question.")
            def chat(self, question: str) -> str:
                completion = (
                    oai_client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        messages=[
                            {
                                "role": "user",
                                "content": f"{question}",
                            }
                        ],
                    )
                    .choices[0]
                    .message.content
                )
                return completion
        ```
    """

    def __init__(
        self,
        feedback: core_metric.Metric,
        threshold: float,
        return_value: Optional[str] = None,
    ):
        self.feedback = feedback
        self.threshold = threshold
        self.return_value = return_value

    def __call__(self, func):
        sig = inspect.signature(func)

        def _score(output):
            """Run the feedback on output; returns (result, blocked)."""
            result = self.feedback(output)
            if not isinstance(result, float):
                raise ValueError(
                    "`block_output` can only be used with feedback functions that return a float."
                )
            _validate_feedback_score(result)
            blocked = (
                self.feedback.higher_is_better and result < self.threshold
            ) or (
                not self.feedback.higher_is_better and result > self.threshold
            )
            return result, blocked

        if inspect.iscoroutinefunction(func):

            async def wrapper(*args, **kwargs):
                guardrail_name = getattr(self.feedback, "name", func.__name__)

                # Run the decorated function first; the guardrail span wraps only
                # the feedback evaluation so its duration reflects the check, not
                # the application logic. The synchronous judge runs in a worker
                # thread so a slow one does not block the event loop.
                output = await func(*args, **kwargs)
                with _guardrail_span(guardrail_name, self.threshold) as span:
                    result, blocked = await asyncio.to_thread(_score, output)
                    span.set_attribute(SpanAttributes.GUARDRAIL.SCORE, result)
                    span.set_attribute(
                        SpanAttributes.GUARDRAIL.PASSED, not blocked
                    )

                if blocked:
                    return self.return_value
                return output

        else:

            def wrapper(*args, **kwargs):
                guardrail_name = getattr(self.feedback, "name", func.__name__)

                # Run the decorated function first; the guardrail span wraps only
                # the feedback evaluation so its duration reflects the check, not
                # the application logic.
                output = func(*args, **kwargs)
                with _guardrail_span(guardrail_name, self.threshold) as span:
                    result, blocked = _score(output)
                    span.set_attribute(SpanAttributes.GUARDRAIL.SCORE, result)
                    span.set_attribute(
                        SpanAttributes.GUARDRAIL.PASSED, not blocked
                    )

                if blocked:
                    return self.return_value
                else:
                    return output

        # note: the following information is manually written to the wrapper because @functools.wraps(func) causes breaking of the method.
        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper.__signature__ = sig
        return wrapper

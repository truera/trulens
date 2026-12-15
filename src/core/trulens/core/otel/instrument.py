from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from collections.abc import Callable
from collections.abc import Sequence
import contextlib
import contextvars
from contextvars import ContextVar
import inspect
import logging
import time
import types
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
)

from opentelemetry import trace
from opentelemetry.baggage import get_baggage
from opentelemetry.baggage import remove_baggage
from opentelemetry.baggage import set_baggage
import opentelemetry.context as context_api
from opentelemetry.trace import Link
from opentelemetry.trace import SpanContext
from opentelemetry.trace import TraceFlags
from opentelemetry.trace.span import Span
from trulens.core.otel.function_call_context_manager import (
    NESTED_RECORD_PARENT_APP_ID_BAGGAGE_KEY,
)
from trulens.core.otel.function_call_context_manager import (
    NESTED_RECORD_PARENT_RECORD_ID_BAGGAGE_KEY,
)
from trulens.core.otel.function_call_context_manager import (
    NESTED_RECORD_PARENT_SPAN_ID_BAGGAGE_KEY,
)
from trulens.core.otel.function_call_context_manager import (
    NESTED_RECORD_UNJOINABLE_PARENT_RECORD_ID_BAGGAGE_KEY,
)
from trulens.core.otel.function_call_context_manager import (
    create_function_call_context_manager,
)
from trulens.core.otel.recording import Recording
from trulens.core.schema.app import AppDefinition
from trulens.experimental.otel_tracing.core.session import TRULENS_SERVICE_NAME
from trulens.experimental.otel_tracing.core.span import Attributes
from trulens.experimental.otel_tracing.core.span import (
    add_genai_inference_event,
)
from trulens.experimental.otel_tracing.core.span import (
    add_genai_retrieval_events,
)
from trulens.experimental.otel_tracing.core.span import (
    set_function_call_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_genai_generation_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_genai_retrieval_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_genai_tool_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_general_span_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_record_root_span_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_span_attribute_safely,
)
from trulens.experimental.otel_tracing.core.span import (
    set_user_defined_attributes,
)
from trulens.otel.semconv.constants import (
    TRULENS_APP_SPECIFIC_INSTRUMENT_WRAPPER_FLAG,
)
from trulens.otel.semconv.constants import TRULENS_INSTRUMENT_WRAPPER_FLAG
from trulens.otel.semconv.constants import (
    TRULENS_RECORD_ROOT_INSTRUMENT_WRAPPER_FLAG,
)
from trulens.otel.semconv.constants import TRULENS_SPAN_END_CALLBACKS
from trulens.otel.semconv.trace import ResourceAttributes
from trulens.otel.semconv.trace import SpanAttributes
import wrapt

if TYPE_CHECKING:
    from trulens.core.app import App
    from trulens.core.schema import prompt as prompt_schema


logger = logging.getLogger(__name__)

# ContextVar holding the current span-group stack as a tuple of strings.
# Using a tuple (immutable) so that each ContextVar token captures a
# snapshot — no shared-mutable-state bugs across concurrent contexts.
_current_span_groups: ContextVar[tuple[str, ...]] = ContextVar(
    "_current_span_groups", default=()
)


class span_group:
    """Context manager that tags every span created inside the block with
    a group label via ``SpanAttributes.SPAN_GROUPS``.

    Uses a ``contextvars.ContextVar`` — no OTEL baggage, no cross-process
    propagation.  Span groups are an in-process concept.

    Example::

        with span_group("hop1"):
            ctx1 = retrieve("query 1")   # span gets SPAN_GROUPS=["hop1"]
        with span_group("hop2"):
            ctx2 = retrieve("query 2")   # span gets SPAN_GROUPS=["hop2"]

    Nesting merges groups::

        with span_group("hop1"):
            with span_group("retry"):
                retrieve("q")            # SPAN_GROUPS=["hop1", "retry"]
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._token = None

    def __enter__(self):
        existing = _current_span_groups.get()
        self._token = _current_span_groups.set(existing + (self.name,))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._token is not None:
            _current_span_groups.reset(self._token)
            self._token = None


def set_prompt_lineage_attributes(
    span: Span,
    rendered: "prompt_schema.RenderedPrompt",
) -> None:
    """Attach prompt lineage to a span the caller owns.

    Only identifiers and a hash of the rendered content are written, so this
    works with GenAI content capture off and never copies a prompt body into
    the span.

    Args:
        span: The span to write to. Ignored when it is not recording.
        rendered: The result of rendering one exact prompt version.
    """

    if span is None or not span.is_recording():
        return

    set_span_attribute_safely(
        span, SpanAttributes.PROMPT.ID, rendered.prompt_id
    )
    set_span_attribute_safely(span, SpanAttributes.PROMPT.SLUG, rendered.slug)
    set_span_attribute_safely(
        span, SpanAttributes.PROMPT.VERSION_ID, rendered.version_id
    )
    set_span_attribute_safely(span, SpanAttributes.PROMPT.LABEL, rendered.label)
    set_span_attribute_safely(
        span,
        SpanAttributes.PROMPT.RENDERED_CONTENT_HASH,
        rendered.rendered_content_hash,
    )


class prompt_lineage:
    """Context manager that tags the current span with prompt lineage.

    The span belongs to the caller. This writes the prompt id, slug, exact
    version id, requested label, and rendered-content hash onto it, and calls
    no model.

    Example::

        resolved = session.get_prompt("support-assistant", label="production")
        request = resolved.render(question=question)

        with prompt_lineage(request):
            answer = my_generation_call(request.messages)
    """

    def __init__(self, rendered: "prompt_schema.RenderedPrompt") -> None:
        self.rendered = rendered

    def __enter__(self) -> "prompt_schema.RenderedPrompt":
        set_prompt_lineage_attributes(trace.get_current_span(), self.rendered)
        return self.rendered

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def get_func_name(func: Callable) -> str:
    if (
        hasattr(func, "__module__")
        and func.__module__
        and hasattr(func, "__qualname__")
        and func.__qualname__
    ):
        return f"{func.__module__}.{func.__qualname__}"
    elif hasattr(func, "__qualname__") and func.__qualname__:
        return func.__qualname__
    else:
        return func.__name__


def _resolve_attributes(
    attributes: Attributes,
    ret: Any | None,
    exception: Exception | None,
    args: Sequence[Any],
    all_kwargs: dict[str, Any],
) -> dict[str, Any]:
    if attributes is None:
        return {}
    if callable(attributes):
        return attributes(ret, exception, *args, **all_kwargs)
    if isinstance(attributes, dict):
        resolved = {}
        value_string_to_value = all_kwargs.copy()
        value_string_to_value["return"] = ret
        for k, v in attributes.items():
            if v not in value_string_to_value:
                logger.warning(
                    "Skipping span attribute %r: %r is not an argument of "
                    "the instrumented function or 'return'.",
                    k,
                    v,
                )
                continue
            resolved[k] = value_string_to_value[v]
        return resolved
    return attributes.copy()


def _set_span_attributes(
    span: Span,
    span_type: SpanAttributes.SpanType,
    func_name: str,
    func: Callable,
    func_exception: Exception | None,
    attributes: Attributes,
    instance: Any,
    args: tuple[Any],
    kwargs: dict[str, Any],
    ret: Any,
    only_set_user_defined_attributes: bool = False,
):
    if (
        hasattr(span, "attributes")
        and span.attributes is not None
        and SpanAttributes.SPAN_TYPE in span.attributes
        and span.attributes[SpanAttributes.SPAN_TYPE]
        not in [None, "", SpanAttributes.SpanType.UNKNOWN]
    ):
        # If the span already has a span type, we override what we were given.
        span_type = span.attributes[SpanAttributes.SPAN_TYPE]
    # Determine args/kwargs to pass to the attributes
    # callable.
    sig = inspect.signature(func)
    bound_args = sig.bind_partial(*args, **kwargs).arguments
    # Fill in parameters the caller left at their defaults so attributes
    # mapped to them resolve. Unlike `BoundArguments.apply_defaults`, this
    # does not add empty `*args`/`**kwargs` placeholders.
    for name, param in sig.parameters.items():
        if name not in bound_args and param.default is not param.empty:
            bound_args[name] = param.default
    all_kwargs = {**kwargs, **bound_args}
    if not only_set_user_defined_attributes:
        # Set general span attributes.
        set_general_span_attributes(span, span_type)
        # Set record root span attributes if necessary.
        if span_type in (
            SpanAttributes.SpanType.RECORD_ROOT,
            SpanAttributes.SpanType.NESTED_RECORD_ROOT,
        ):
            set_record_root_span_attributes(
                span,
                func,
                args,
                kwargs,
                ret,
                func_exception,
            )
        # Set function call attributes.
        set_function_call_attributes(
            span, ret, func_name, func_exception, all_kwargs
        )
    # Resolve the attributes.
    if instance is not None:
        args_with_self_possibly = (instance,) + args
    else:
        args_with_self_possibly = args
    resolved_attributes = _resolve_attributes(
        attributes,
        ret,
        func_exception,
        args_with_self_possibly,
        all_kwargs,
    )
    if resolved_attributes:
        # Set the user-provided attributes.
        set_user_defined_attributes(span, attributes=resolved_attributes)
    # Emit GenAI semantic convention attributes alongside TruLens-specific
    # ones so that OTEL-native collectors can consume spans without
    # needing TruLens-specific attribute knowledge.
    if span_type == SpanAttributes.SpanType.GENERATION:
        set_genai_generation_attributes(
            span,
            model=resolved_attributes.get(SpanAttributes.COST.MODEL),
            input_tokens=resolved_attributes.get(
                SpanAttributes.COST.NUM_PROMPT_TOKENS
            ),
            output_tokens=resolved_attributes.get(
                SpanAttributes.COST.NUM_COMPLETION_TOKENS
            ),
            temperature=resolved_attributes.get("temperature"),
            provider_name=resolved_attributes.get("provider_name"),
            operation_name=resolved_attributes.get("operation_name"),
        )
        add_genai_inference_event(
            span,
            input_messages=resolved_attributes.get("prompt")
            or resolved_attributes.get("input")
            or resolved_attributes.get("messages"),
            output_messages=resolved_attributes.get("completion")
            or resolved_attributes.get("output")
            or (ret if isinstance(ret, str) else None),
        )
    elif span_type == SpanAttributes.SpanType.RETRIEVAL:
        set_genai_retrieval_attributes(
            span,
            query_text=resolved_attributes.get(
                SpanAttributes.RETRIEVAL.QUERY_TEXT
            ),
            documents=resolved_attributes.get(
                SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS
            ),
        )
        add_genai_retrieval_events(
            span,
            query_text=resolved_attributes.get(
                SpanAttributes.RETRIEVAL.QUERY_TEXT
            ),
            documents=resolved_attributes.get(
                SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS
            ),
        )
    elif span_type in (
        SpanAttributes.SpanType.TOOL,
        SpanAttributes.SpanType.MCP,
    ):
        set_genai_tool_attributes(
            span,
            # func_name is the instrumented function / tool name.
            tool_name=func_name,
            call_arguments=resolved_attributes.get("call_arguments"),
            call_result=resolved_attributes.get("call_result"),
        )


def _set_streaming_attributes(
    span: Span,
    started: float,
    first_yield: float | None,
    chunks_received: int,
) -> None:
    """Record streaming timing for a generator that TruLens iterated itself.

    This covers anything that streams without going through a provider we
    instrument directly: LangChain's `stream`/`astream`, or a plain async
    generator. Token counts are unknowable from here, so throughput is left
    unset rather than guessed at.

    Skipped when a provider has already reported a stream on this span. One
    that tracks its own sees chunks as they leave the network and knows how many
    tokens they held, so its measurements are the better ones and must not be
    overwritten by this coarser view. A provider reporting a *non*-streaming
    call does not block us: the generator around it may still be streaming
    something of its own.
    """
    if span is None or not span.is_recording():
        return

    existing = getattr(span, "attributes", None) or {}
    if existing.get(SpanAttributes.GENERATION.IS_STREAMING):
        return

    span.set_attribute(SpanAttributes.GENERATION.IS_STREAMING, True)
    span.set_attribute(
        SpanAttributes.GENERATION.CHUNKS_RECEIVED, chunks_received
    )

    if first_yield is not None:
        span.set_attribute(
            SpanAttributes.GENERATION.TIME_TO_FIRST_TOKEN_MS,
            (first_yield - started) * 1000.0,
        )


def _finalize_span(
    span: Span,
    span_type: SpanAttributes.SpanType,
    func_name: str,
    func: Callable,
    func_exception: Exception | None,
    attributes: Attributes,
    instance: Any,
    args: tuple[Any],
    kwargs: dict[str, Any],
    ret: Any,
    only_set_user_defined_attributes: bool = False,
    span_end_callbacks: list[Callable[[Span], None]] = [],
):
    attributes_exception: Exception | None = None
    try:
        _set_span_attributes(
            span,
            span_type,
            func_name,
            func,
            func_exception,
            attributes,
            instance,
            args,
            kwargs,
            ret,
            only_set_user_defined_attributes=only_set_user_defined_attributes,
        )
    except Exception as e:
        logger.error(f"Error setting attributes: {e}")
        attributes_exception = e
    for span_end_callback in span_end_callbacks:
        span_end_callback(span)
    # Raise any exceptions that occurred.
    exception = func_exception or attributes_exception
    if exception:
        raise exception


def _wraps_coroutine_function(func: Callable) -> bool:
    """Whether a sync `func` is a decorator wrapper around an `async def`.

    `inspect.iscoroutinefunction` does not follow `__wrapped__`, so an
    `async def` behind a plain `functools.wraps` decorator (OpenAI's
    `AsyncCompletions.create` is one) looks like a sync function.
    """
    try:
        unwrapped = inspect.unwrap(func)
    except ValueError:
        return False
    return unwrapped is not func and inspect.iscoroutinefunction(unwrapped)


def _wraps_async_generator_function(func: Callable) -> bool:
    """Whether a sync `func` is a decorator wrapper around an async generator.

    The streaming counterpart of `_wraps_coroutine_function`:
    `inspect.isasyncgenfunction` does not follow `__wrapped__` either.
    """
    try:
        unwrapped = inspect.unwrap(func)
    except ValueError:
        return False
    return unwrapped is not func and inspect.isasyncgenfunction(unwrapped)


async def _stream_in_call(
    start: Callable[
        [], tuple[AsyncGenerator, _DetachedFunctionCall | None, Callable | None]
    ],
) -> AsyncGenerator:
    """Re-yield an async generator inside a detached function call span.

    `start` runs when the caller first advances the stream and returns the
    async generator to re-yield, the call holding its span, and the `finish`
    that ends the span. With no call, the stream is passed through untraced.

    Each step of the generator runs with the span current, so spans it
    creates are children of it. Values passed to `asend`, exceptions passed
    to `athrow`, and `aclose` are forwarded to it, so the stream behaves like
    the generator itself. When the stream ends, raises, or is abandoned by
    the consumer, `finish` is called with the consumed chunks, the exception
    (if any), and the time of the first yield, and ends the span.
    """
    result, call, finish = start()
    step = call.step if call is not None else contextlib.nullcontext
    chunks = []
    first_yield: float | None = None
    func_exception: Exception | None = None
    try:
        with step():
            try:
                curr = await result.__anext__()
            except StopAsyncIteration:
                return
        while True:
            if first_yield is None:
                first_yield = time.perf_counter()
            chunks.append(curr)
            try:
                sent = yield curr
            except GeneratorExit:
                with step():
                    await result.aclose()
                raise
            except BaseException as e:
                with step():
                    try:
                        curr = await result.athrow(e)
                    except StopAsyncIteration:
                        return
                continue
            with step():
                try:
                    if sent is None:
                        curr = await result.__anext__()
                    else:
                        curr = await result.asend(sent)
                except StopAsyncIteration:
                    return
    except Exception as e:
        if finish is None:
            raise
        func_exception = e
    finally:
        # Also runs when the consumer abandons the stream, so a partially
        # consumed stream is still measured.
        if finish is not None:
            finish(chunks, func_exception, first_yield=first_yield)


class _DetachedFunctionCall:
    """Holds a function call span open without leaving it current in the caller.

    A generator's span lives as long as its stream, but the caller holds the
    stream between chunks and may stop reading at any point. So the span and
    the record baggage are set up in a private context, and only attached
    around each step that runs user code (see `step`). Between chunks, and
    after the caller walks away, nothing of the stream is attached in the
    caller's context.
    """

    def __init__(self, function_call_context_manager) -> None:
        self._function_call_context_manager = function_call_context_manager
        self._private_context = contextvars.copy_context()
        self._otel_context = None

    def __enter__(self) -> Span:
        span = self._private_context.run(
            self._function_call_context_manager.__enter__
        )
        self._otel_context = self._private_context.run(context_api.get_current)
        return span

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._private_context.run(
            self._function_call_context_manager.__exit__,
            exc_type,
            exc_val,
            exc_tb,
        )

    @contextlib.contextmanager
    def step(self):
        """Make the span and its baggage current for one step of user code."""
        token = context_api.attach(self._otel_context)
        try:
            yield
        finally:
            context_api.detach(token)


class instrument:
    enabled: bool = True

    def __init__(
        self,
        *,
        name: str | None = None,
        span_type: SpanAttributes.SpanType = SpanAttributes.SpanType.UNKNOWN,
        attributes: Attributes = None,
        **kwargs,
    ) -> None:
        """
        Decorator for marking functions to be instrumented with OpenTelemetry
        tracing.

        name: Optional custom span name. If not provided, derives from function's
            __module__.__qualname__. Use this for clean span names without
            module prefixes (e.g., name="call_llm" instead of "__main__.call_llm").
        span_type: Span type to be used for the span.
        attributes:
            A dictionary or a callable that returns a dictionary of attributes
            (i.e. a `typing.Dict[str, typing.Any]`) to be set on the span.
        """
        self.name = name
        self.user_specified_span_type = span_type
        self.span_type = span_type
        if span_type == SpanAttributes.SpanType.RECORD_ROOT:
            logger.warning(
                "Cannot explicitly set 'record_root' span type, setting to 'unknown'."
            )
            self.span_type = SpanAttributes.SpanType.UNKNOWN
        if attributes is None:
            attributes = {}
        self.attributes = attributes
        self.is_app_specific_instrumentation = kwargs.get(
            "is_app_specific_instrumentation", False
        )
        self.create_new_span = kwargs.get("create_new_span", True)
        self.only_set_user_defined_attributes = kwargs.get(
            "only_set_user_defined_attributes", False
        )
        self.must_be_first_wrapper = kwargs.get("must_be_first_wrapper", False)

    def __call__(self, func: Callable) -> Callable:
        func_name = self.name if self.name else get_func_name(func)
        custom_name_provided = self.name is not None

        def _func_name_for_instance(instance) -> str:
            # If a custom name was explicitly provided, always use it
            if custom_name_provided:
                return func_name
            target = None
            if instance is None:
                target = None
            elif inspect.isclass(instance):
                target = instance
            else:
                target = instance.__class__
            if target is None:
                return func_name
            module = getattr(target, "__module__", "")
            qualname = getattr(
                target, "__qualname__", getattr(target, "__name__", "")
            )
            base = ".".join([p for p in [module, qualname] if p])
            if not base:
                return func_name
            return f"{base}.{func.__name__}"

        @wrapt.decorator
        def sync_wrapper(func, instance, args, kwargs):
            if not self.enabled or get_baggage("__trulens_recording__") is None:
                return func(*args, **kwargs)
            ret = convert_to_generator(func, instance, args, kwargs)
            if next(ret) == "is_not_generator":
                res = next(ret)
                # Check that there are no more entries in the generator.
                valid = False
                try:
                    next(ret)
                except StopIteration:
                    valid = True
                if not valid:
                    raise ValueError("The generator is not empty!")
                ret = res
            return ret

        def convert_to_generator(func, instance, args, kwargs):
            span_end_callbacks = kwargs.pop(TRULENS_SPAN_END_CALLBACKS, [])
            func_name_for_call = _func_name_for_instance(instance)
            call = _DetachedFunctionCall(
                create_function_call_context_manager(
                    self.create_new_span,
                    func_name_for_call,
                    span_type=self.span_type,
                )
            )
            with call as span:
                ret = None
                func_exception: Exception | None = None
                started = time.perf_counter()
                first_yield: float | None = None
                streamed = False
                # Run function.
                try:
                    with call.step():
                        result = func(*args, **kwargs)
                    if isinstance(result, types.GeneratorType):
                        streamed = True
                        yield "is_generator"
                        ret = []
                        # Forward `send`, `throw` and `close` to the inner
                        # generator, so the stream behaves like the
                        # generator itself.
                        sent = None
                        thrown: BaseException | None = None
                        while True:
                            with call.step():
                                try:
                                    if thrown is not None:
                                        curr = result.throw(thrown)
                                    elif sent is None:
                                        curr = next(result)
                                    else:
                                        curr = result.send(sent)
                                except StopIteration:
                                    break
                            if first_yield is None:
                                first_yield = time.perf_counter()
                            ret.append(curr)
                            try:
                                sent = yield curr
                            except GeneratorExit:
                                with call.step():
                                    result.close()
                                raise
                            except BaseException as e:
                                thrown = e
                            else:
                                thrown = None
                    else:
                        yield "is_not_generator"
                        ret = result
                        yield ret
                except Exception as e:
                    # We want to get into the next clause to allow the users
                    # to still add attributes. It's on the user to deal with
                    # None as a return value.
                    func_exception = e
                finally:
                    with call.step():
                        if streamed:
                            # Also runs when the consumer abandons the
                            # generator, so a partially consumed stream is
                            # still measured.
                            _set_streaming_attributes(
                                span,
                                started,
                                first_yield,
                                len(ret) if ret else 0,
                            )
                        _finalize_span(
                            span,
                            self.span_type,
                            func_name_for_call,
                            func,
                            func_exception,
                            self.attributes,
                            instance,
                            args,
                            kwargs,
                            ret,
                            self.only_set_user_defined_attributes,
                            span_end_callbacks,
                        )
                    return ret

        @wrapt.decorator
        async def async_wrapper(func, instance, args, kwargs):
            if not self.enabled or get_baggage("__trulens_recording__") is None:
                return await func(*args, **kwargs)
            span_end_callbacks = kwargs.pop(TRULENS_SPAN_END_CALLBACKS, [])
            func_name_for_call = _func_name_for_instance(instance)
            call = _DetachedFunctionCall(
                create_function_call_context_manager(
                    self.create_new_span,
                    func_name_for_call,
                    span_type=self.span_type,
                )
            )
            span = call.__enter__()
            started = time.perf_counter()

            def finish(ret, func_exception, cancelled=None, **stream):
                # Set the span attributes, then end the span. Like the other
                # wrappers, this raises `func_exception` (or `cancelled`)
                # once the span has ended. `_stream_in_call` passes
                # `first_yield`, which marks `ret` as the consumed chunks.
                exc = cancelled
                try:
                    with call.step():
                        if stream:
                            _set_streaming_attributes(
                                span,
                                started,
                                stream["first_yield"],
                                len(ret) if ret else 0,
                            )
                        _finalize_span(
                            span,
                            self.span_type,
                            func_name_for_call,
                            func,
                            func_exception,
                            self.attributes,
                            instance,
                            args,
                            kwargs,
                            ret,
                            self.only_set_user_defined_attributes,
                            span_end_callbacks,
                        )
                except BaseException as e:
                    if exc is None:
                        exc = e
                    else:
                        logger.exception(
                            "Error finalizing span during cancellation."
                        )
                if exc is None:
                    call.__exit__(None, None, None)
                    return ret
                call.__exit__(type(exc), exc, exc.__traceback__)
                raise exc

            # Run function.
            try:
                with call.step():
                    ret = await func(*args, **kwargs)
            except asyncio.CancelledError as e:
                return finish(None, None, cancelled=e)
            except Exception as e:
                # We want to get into the next clause to allow the users
                # to still add attributes. It's on the user to deal with
                # None as a return value.
                return finish(None, e)

            if not inspect.isasyncgen(ret):
                return finish(ret, None)

            # An async function can hand back an async generator instead of
            # yielding itself, just as a sync function can return a
            # generator. Keep this span open until the caller is done with
            # the stream, and record what they actually consumed.
            return _stream_in_call(lambda: (ret, call, finish))

        @wrapt.decorator
        def coroutine_returning_wrapper(func, instance, args, kwargs):
            # A sync callable around an `async def`, such as a plain
            # `functools.wraps` decorator. It runs at call time and usually
            # returns a coroutine, so the span stays open until the caller
            # awaits that coroutine. Around an async generator function it
            # returns an async generator instead, and the span stays open
            # until the caller is done with the stream. If it returns anything
            # else (it ran the coroutine itself), it is treated like any sync
            # function.
            if not self.enabled or get_baggage("__trulens_recording__") is None:
                return func(*args, **kwargs)
            span_end_callbacks = kwargs.pop(TRULENS_SPAN_END_CALLBACKS, [])
            func_name_for_call = _func_name_for_instance(instance)
            call = _DetachedFunctionCall(
                create_function_call_context_manager(
                    self.create_new_span,
                    func_name_for_call,
                    span_type=self.span_type,
                )
            )
            span = call.__enter__()
            started = time.perf_counter()

            def finish(ret, func_exception, cancelled=None, **stream):
                # Set the span attributes, then end the span. Like the other
                # wrappers, this raises `func_exception` (or `cancelled`)
                # once the span has ended. `_stream_in_call` passes
                # `first_yield`, which marks `ret` as the consumed chunks.
                exc = cancelled
                try:
                    with call.step():
                        if stream:
                            _set_streaming_attributes(
                                span,
                                started,
                                stream["first_yield"],
                                len(ret) if ret else 0,
                            )
                        _finalize_span(
                            span,
                            self.span_type,
                            func_name_for_call,
                            func,
                            func_exception,
                            self.attributes,
                            instance,
                            args,
                            kwargs,
                            ret,
                            self.only_set_user_defined_attributes,
                            span_end_callbacks,
                        )
                except BaseException as e:
                    if exc is None:
                        exc = e
                    else:
                        logger.exception(
                            "Error finalizing span during cancellation."
                        )
                if exc is None:
                    call.__exit__(None, None, None)
                    return ret
                call.__exit__(type(exc), exc, exc.__traceback__)
                raise exc

            try:
                with call.step():
                    result = func(*args, **kwargs)
            except Exception as e:
                return finish(None, e)
            if inspect.isasyncgen(result):
                return _stream_in_call(lambda: (result, call, finish))
            if not inspect.iscoroutine(result):
                return finish(result, None)

            async def await_in_span():
                try:
                    with call.step():
                        ret = await result
                except asyncio.CancelledError as e:
                    return finish(None, None, cancelled=e)
                except Exception as e:
                    return finish(None, e)
                return finish(ret, None)

            return await_in_span()

        @wrapt.decorator
        def async_generator_wrapper(func, instance, args, kwargs):
            # Like the async generator function it wraps, calling this runs
            # nothing: the span opens when the caller first advances the
            # stream, in the caller's context at that point.
            def start():
                if (
                    not self.enabled
                    or get_baggage("__trulens_recording__") is None
                ):
                    return func(*args, **kwargs), None, None
                span_end_callbacks = kwargs.pop(TRULENS_SPAN_END_CALLBACKS, [])
                func_name_for_call = _func_name_for_instance(instance)
                call = _DetachedFunctionCall(
                    create_function_call_context_manager(
                        self.create_new_span,
                        func_name_for_call,
                        span_type=self.span_type,
                    )
                )
                span = call.__enter__()
                started = time.perf_counter()

                def finish(ret, func_exception, first_yield=None):
                    # Set the span attributes, then end the span, raising
                    # `func_exception` once it has ended.
                    try:
                        with call.step():
                            _set_streaming_attributes(
                                span,
                                started,
                                first_yield,
                                len(ret) if ret else 0,
                            )
                            _finalize_span(
                                span,
                                self.span_type,
                                func_name_for_call,
                                func,
                                func_exception,
                                self.attributes,
                                instance,
                                args,
                                kwargs,
                                ret,
                                self.only_set_user_defined_attributes,
                                span_end_callbacks,
                            )
                    except BaseException as e:
                        call.__exit__(type(e), e, e.__traceback__)
                        raise
                    call.__exit__(None, None, None)

                try:
                    with call.step():
                        result = func(*args, **kwargs)
                except Exception as e:
                    finish(None, e)
                return result, call, finish

            return _stream_in_call(start)

        # Check if already wrapped if not allowing multiple wrappers.
        if self.must_be_first_wrapper:
            if hasattr(func, TRULENS_INSTRUMENT_WRAPPER_FLAG):
                return func
            curr = func
            while hasattr(curr, "__wrapped__"):
                curr = curr.__wrapped__
                if hasattr(curr, TRULENS_INSTRUMENT_WRAPPER_FLAG):
                    return func

        # Wrap.
        ret = None
        if inspect.isasyncgenfunction(func):
            ret = async_generator_wrapper(func)
        elif inspect.iscoroutinefunction(func):
            ret = async_wrapper(func)
        elif _wraps_coroutine_function(func) or (
            _wraps_async_generator_function(func)
        ):
            ret = coroutine_returning_wrapper(func)
        else:
            ret = sync_wrapper(func)
        ret.__dict__[TRULENS_INSTRUMENT_WRAPPER_FLAG] = True
        if self.user_specified_span_type == SpanAttributes.SpanType.RECORD_ROOT:
            ret.__dict__[TRULENS_RECORD_ROOT_INSTRUMENT_WRAPPER_FLAG] = True
        if self.is_app_specific_instrumentation:
            ret.__dict__[TRULENS_APP_SPECIFIC_INSTRUMENT_WRAPPER_FLAG] = True
        return ret

    @classmethod
    def enable_all_instrumentation(cls) -> None:
        cls.enabled = True

    @classmethod
    def disable_all_instrumentation(cls) -> None:
        cls.enabled = False


def instrument_method(
    cls: type,
    method_name: str,
    span_type: SpanAttributes.SpanType = SpanAttributes.SpanType.UNKNOWN,
    attributes: Attributes = None,
    must_be_first_wrapper: bool = False,
) -> None:
    method = getattr(cls, method_name)
    if hasattr(method, TRULENS_INSTRUMENT_WRAPPER_FLAG):
        return

    wrapper = instrument(
        span_type=span_type,
        attributes=attributes,
        must_be_first_wrapper=must_be_first_wrapper,
    )
    setattr(cls, method_name, wrapper(method))


def instrument_cost_computer(
    cls: type,
    method_name: str,
    attributes: Attributes,
) -> None:
    wrapper = instrument(
        attributes=attributes,
        create_new_span=False,
        only_set_user_defined_attributes=True,
    )
    setattr(cls, method_name, wrapper(getattr(cls, method_name)))


class OtelBaseRecordingContext:
    run_name: str
    """
    The name of the run that the recording context is currently processing.
    """

    input_id: str
    """
    The ID of the input that the recording context is currently processing.
    """

    tokens: list[object] = []
    """
    OTEL context tokens for the current context manager. These tokens are how the OTEL
    context api keeps track of what is changed in the context, and used to undo the changes.
    """

    context_keys_added: list[str] = []
    """
    Keys added to the OTEL context.
    """

    def __init__(
        self,
        *,
        app_name: str,
        app_version: str,
        app_id: str,
        run_name: str,
        input_id: str,
    ):
        self.app_name = app_name
        self.app_version = app_version
        self.app_id = app_id
        self.run_name = run_name
        self.input_id = input_id
        self.tokens = []
        self.context_keys_added = []
        self.span_context = None

    # Calling set_baggage does not actually add the baggage to the current context, but returns a new one
    # To avoid issues with remembering to add/remove the baggage, we attach it to the runtime context.
    def attach_to_context(
        self, key: str, value: object, *, override: bool = False
    ):
        # Skip unset values; only overwrite existing baggage when `override=True`
        # (used by nested TruApp calls to attach parent-linkage keys onto a
        # context that may already carry an outer app's baggage).
        if value is None:
            return
        if get_baggage(key) and not override:
            return

        self.tokens.append(context_api.attach(set_baggage(key, value)))
        self.context_keys_added.append(key)

    async def __aenter__(self):
        return self.__enter__()

    def __exit__(self, exc_type, exc_value, exc_tb):
        # Exiting the span context before updating the context to ensure nothing
        # carries over unintentionally
        if self.span_context:
            # TODO[SNOW-1854360]: Add in feature function spans.
            self.span_context.__exit__(exc_type, exc_value, exc_tb)

        logger.debug("Exiting the OTEL app context.")

        # Clearing the context / baggage added.
        while self.context_keys_added:
            remove_baggage(self.context_keys_added.pop())

        while self.tokens:
            # Clearing the context once we're done with this root span.
            # See https://github.com/open-telemetry/opentelemetry-python/issues/2432#issuecomment-1593458684
            context_api.detach(self.tokens.pop())

    async def __aexit__(
        self,
        exc_type: BaseException | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return self.__exit__(exc_type, exc_val, exc_tb)


class OtelRecordingContext(OtelBaseRecordingContext):
    def __init__(
        self,
        *,
        tru_app: App,
        app_name: str,
        app_version: str,
        run_name: str,
        input_id: str,
        input_records_count: int | None = None,
        ground_truth_output: str | None = None,
        input_selector: Callable[[tuple[Any, ...], dict[str, Any]], Any]
        | None = None,
        conversation_id: str | None = None,
    ) -> None:
        app_id = AppDefinition._compute_app_id(app_name, app_version)
        super().__init__(
            app_name=app_name,
            app_version=app_version,
            app_id=app_id,
            run_name=run_name,
            input_id=input_id,
        )
        self.tru_app = tru_app
        self.input_records_count = input_records_count
        self.ground_truth_output = ground_truth_output
        self.input_selector = input_selector
        self.conversation_id = conversation_id
        self.recording: Recording | None = None

    @property
    def record_ids(self) -> list[str]:
        """Record IDs created inside this recording context."""
        if self.recording is None:
            return []
        return [record.record_id for record in self.recording.records]

    # For use as a context manager.
    def __enter__(self) -> Recording:
        parent_record_id = get_baggage(SpanAttributes.RECORD_ID)
        parent_app_id = get_baggage(ResourceAttributes.APP_ID)
        parent_otel_ctx = get_baggage("__trulens_otel_ctx__")
        parent_recording = get_baggage("__trulens_recording__")

        if (
            parent_record_id is not None
            and parent_app_id is not None
            and parent_otel_ctx is not None
            and parent_recording is not None
        ):
            current_span = trace.get_current_span()
            current_span_context = current_span.get_span_context()
            if (
                current_span_context is not None
                and current_span_context.is_valid
            ):
                self.attach_to_context(
                    NESTED_RECORD_PARENT_RECORD_ID_BAGGAGE_KEY,
                    parent_record_id,
                    override=True,
                )
                self.attach_to_context(
                    NESTED_RECORD_PARENT_SPAN_ID_BAGGAGE_KEY,
                    str(current_span_context.span_id),
                    override=True,
                )
                self.attach_to_context(
                    NESTED_RECORD_PARENT_APP_ID_BAGGAGE_KEY,
                    parent_app_id,
                    override=True,
                )
            else:
                self.attach_to_context(
                    NESTED_RECORD_UNJOINABLE_PARENT_RECORD_ID_BAGGAGE_KEY,
                    parent_record_id,
                    override=True,
                )

        self.attach_to_context("__trulens_app__", self.tru_app, override=True)
        self.attach_to_context(
            ResourceAttributes.APP_NAME, self.app_name, override=True
        )
        self.attach_to_context(
            ResourceAttributes.APP_VERSION, self.app_version, override=True
        )
        self.attach_to_context(
            ResourceAttributes.APP_ID, self.app_id, override=True
        )
        # Attach self so child spans can register baggage tokens for cleanup at app exit.
        self.attach_to_context("__trulens_otel_ctx__", self, override=True)
        self.attach_to_context(SpanAttributes.RUN_NAME, self.run_name)
        self.attach_to_context(SpanAttributes.INPUT_ID, self.input_id)

        self.attach_to_context(
            SpanAttributes.INPUT_RECORDS_COUNT,
            self.input_records_count,
        )
        self.attach_to_context(
            SpanAttributes.RECORD_ROOT.GROUND_TRUTH_OUTPUT,
            self.ground_truth_output,
        )
        self.attach_to_context(
            "__trulens_input_selector__", self.input_selector
        )
        if self.conversation_id is not None:
            self.attach_to_context(
                SpanAttributes.CONVERSATION_ID, self.conversation_id
            )

        self.recording = Recording(self.tru_app)
        self.attach_to_context(
            "__trulens_recording__", self.recording, override=True
        )
        return self.recording


class OtelFeedbackComputationRecordingContext(OtelBaseRecordingContext):
    def __init__(self, *args, **kwargs):
        self.target_record_id = kwargs.pop("target_record_id")
        self.feedback_name = kwargs.pop("feedback_name")
        self.conversation_id = kwargs.pop("conversation_id", None)
        self.source_span_contexts = kwargs.pop("source_span_contexts", None)
        super().__init__(*args, **kwargs)

    # For use as a context manager.
    def __enter__(self) -> Span:
        tracer = trace.get_tracer_provider().get_tracer(TRULENS_SERVICE_NAME)

        self.attach_to_context(
            SpanAttributes.RECORD_ID, self.target_record_id
        )  # TODO(otel): Should we include this? It's automatically getting added to the span.
        self.attach_to_context(ResourceAttributes.APP_NAME, self.app_name)
        self.attach_to_context(ResourceAttributes.APP_VERSION, self.app_version)
        self.attach_to_context(ResourceAttributes.APP_ID, self.app_id)

        self.attach_to_context(SpanAttributes.RUN_NAME, self.run_name)
        self.attach_to_context(
            SpanAttributes.EVAL.TARGET_RECORD_ID, self.target_record_id
        )
        self.attach_to_context(SpanAttributes.INPUT_ID, self.input_id)
        if self.conversation_id is not None:
            self.attach_to_context(
                SpanAttributes.CONVERSATION_ID, self.conversation_id
            )
        self.attach_to_context(
            SpanAttributes.EVAL.METRIC_NAME, self.feedback_name
        )

        # Use start_as_current_span as a context manager
        links = []
        for trace_id, span_id in self.source_span_contexts or []:
            try:
                span_context = SpanContext(
                    trace_id=int(trace_id),
                    span_id=int(span_id),
                    is_remote=True,
                    trace_flags=TraceFlags.SAMPLED,
                )
            except (TypeError, ValueError):
                continue
            if span_context.is_valid:
                links.append(Link(span_context))
        self.span_context = tracer.start_as_current_span(
            "eval_root", links=links
        )
        root_span = self.span_context.__enter__()
        root_span_id = str(root_span.get_span_context().span_id)

        self.attach_to_context(
            SpanAttributes.EVAL.EVAL_ROOT_ID,
            root_span_id,
        )

        # Set general span attributes
        set_general_span_attributes(
            root_span, SpanAttributes.SpanType.EVAL_ROOT
        )
        root_span.set_attribute(
            SpanAttributes.EVAL_ROOT.METRIC_NAME, self.feedback_name
        )

        self.attach_to_context("__trulens_recording__", True)

        return root_span


# === Trace Beautification Utilities ===


def extract_input_content(messages: Sequence[Any]) -> str:
    """Extract the text content from the input messages.

    Looks for the last HumanMessage's content, or falls back to the first
    message's content if no HumanMessage is found.

    Args:
        messages: List of message objects (e.g., LangChain messages)

    Returns:
        The extracted text content as a string
    """
    if not messages:
        return ""

    # Try to find the last human message
    for msg in reversed(messages):
        # Check for LangChain HumanMessage
        if hasattr(msg, "content"):
            msg_type = type(msg).__name__
            if msg_type == "HumanMessage":
                return msg.content

    # Fall back to first message content
    if hasattr(messages[0], "content"):
        return messages[0].content

    return str(messages[0])


def extract_output_content(ret: Any) -> str:
    """Extract the text content from an LLM response.

    Args:
        ret: The LLM response object

    Returns:
        The extracted text content as a string
    """
    if ret is None:
        return ""
    if hasattr(ret, "content"):
        return ret.content
    return str(ret)


def extract_tool_calls(ret: Any) -> str | None:
    """Extract and format tool calls from an LLM response.

    Formats tool calls as: "tool_name(arg1=val1, arg2=val2), other_tool(...)"

    Args:
        ret: The LLM response object

    Returns:
        Formatted string of tool calls, or None if no tool calls
    """
    if ret is None:
        return None
    if not hasattr(ret, "tool_calls") or not ret.tool_calls:
        return None

    formatted = []
    for tc in ret.tool_calls:
        name = (
            tc.get("name", "unknown")
            if isinstance(tc, dict)
            else getattr(tc, "name", "unknown")
        )
        args = (
            tc.get("args", {})
            if isinstance(tc, dict)
            else getattr(tc, "args", {})
        )

        if isinstance(args, dict):
            args_str = ", ".join(f"{k}={v}" for k, v in args.items())
        else:
            args_str = str(args)

        formatted.append(f"{name}({args_str})")

    return ", ".join(formatted)


def generation_attributes() -> Callable:
    """Create an attributes lambda for GENERATION spans.

    Extracts input_content, output_content, and tool_calls from the function
    call and return value.

    Returns:
        A callable suitable for the @instrument(attributes=...) parameter

    Example:
        @instrument(
            name="call_llm",
            span_type=SpanAttributes.SpanType.GENERATION,
            attributes=generation_attributes()
        )
        def call_llm(messages):
            return model.invoke(messages)
    """

    def _extract(ret, exception, *args, **kwargs) -> dict[str, Any]:
        result = {}

        # Extract input content from first positional arg (usually messages)
        if args:
            input_content = extract_input_content(args[0])
            if input_content:
                result["input_content"] = input_content

        # Extract output content and tool calls from return value
        if ret is not None:
            output_content = extract_output_content(ret)
            if output_content:
                result["output_content"] = output_content

            tool_calls = extract_tool_calls(ret)
            if tool_calls:
                result["tool_calls"] = tool_calls

        return result

    return _extract


def instrument_tools(
    tools_by_name: dict[str, Any],
    *,
    invoke_method: str = "invoke",
) -> None:
    """Instrument a tools dictionary in place for clean tool span names.

    Replaces each tool in the dictionary with a wrapper that produces spans
    named after the tool (e.g., "add", "multiply") when `invoke_method` is
    called. Other methods are passed through to the tool untraced.

    This is the least invasive way to get clean tool spans - no changes
    to app code required beyond this one setup call.

    Args:
        tools_by_name: Dictionary mapping tool names to tool objects
        invoke_method: Name of the method to wrap (default: "invoke")

    Example:
        tools_by_name = {"add": add_tool, "multiply": multiply_tool}

        # One line setup - wraps tools in place
        instrument_tools(tools_by_name)

        # App code unchanged - just call tool.invoke() as normal
        def call_tool(tool_call):
            tool = tools_by_name[tool_call["name"]]
            result = tool.invoke(tool_call["args"])  # Now creates "add" span
            return ToolMessage(content=result, ...)
    """
    for name, tool in list(tools_by_name.items()):
        original_invoke = getattr(tool, invoke_method)

        # Create instrumented invoke with clean span name
        instrumented_invoke = instrument(
            name=name,
            span_type=SpanAttributes.SpanType.TOOL,
        )(original_invoke)

        # Create a wrapper that delegates to the original tool but uses the
        # instrumented method under the name it was taken from, so
        # `invoke_method="ainvoke"` traces `ainvoke` and leaves `invoke` alone.
        class ToolWrapper:
            def __init__(
                self, original_tool, invoke_method, instrumented_invoke
            ):
                self._tool = original_tool
                self._instrumented_invoke = instrumented_invoke
                setattr(self, invoke_method, instrumented_invoke)

            def __getattr__(self, name):
                return getattr(self._tool, name)

        tools_by_name[name] = ToolWrapper(
            tool, invoke_method, instrumented_invoke
        )

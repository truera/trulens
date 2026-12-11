import contextvars
import functools
import inspect
import logging
from typing import Any, Callable, Dict, Optional, Tuple, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.llms import BaseLLM
from langchain_core.messages import AIMessage
from trulens.core.feedback import endpoint as core_endpoint

logger = logging.getLogger(__name__)

_USAGE_BEFORE_INVOKE: contextvars.ContextVar[Optional[Tuple[int, int]]] = (
    contextvars.ContextVar("langchain_usage_before_invoke", default=None)
)
"""Requests and tokens already recorded when the current `invoke` started."""


def _recorded_usage() -> Tuple[int, int]:
    """Requests and tokens recorded so far by the callbacks tracking the
    current call, across all endpoints."""

    n_requests = 0
    n_tokens = 0
    for pairs in core_endpoint.Endpoint._context_endpoints.get().values():
        for _, callback in pairs:
            n_requests += callback.cost.n_requests
            n_tokens += callback.cost.n_tokens

    return n_requests, n_tokens


def _price_per_token(model_name: str) -> Optional[Tuple[float, float]]:
    """Input and output price per token from the LiteLLM pricing table.

    Returns None when LiteLLM is not installed or does not list the model, in
    which case the call's tokens are recorded without a cost.
    """

    if not model_name:
        return None

    try:
        import litellm
    except Exception as e:
        # Not installed, or failed to load: record the tokens without a cost
        # rather than failing the call.
        logger.debug("Could not load LiteLLM pricing data: %s", e)
        return None

    pricing = litellm.model_cost.get(model_name)
    if pricing is None:
        logger.debug("Model %s not found in LiteLLM pricing data", model_name)
        return None

    return (
        pricing.get("input_cost_per_token") or 0.0,
        pricing.get("output_cost_per_token") or 0.0,
    )


def _token_usage(message: AIMessage) -> Optional[Dict[str, Any]]:
    """Usage a chat model reported for a reply, in `usage_metadata` form.

    Returns None when the reply carries no usage.
    """

    if message.usage_metadata:
        return dict(message.usage_metadata)

    # Older integrations report OpenAI-style counts in `response_metadata`.
    token_usage = (message.response_metadata or {}).get("token_usage")
    if not isinstance(token_usage, dict) or not token_usage:
        return None

    n_prompt_tokens = token_usage.get("prompt_tokens") or 0
    n_completion_tokens = token_usage.get("completion_tokens") or 0
    return {
        "input_tokens": n_prompt_tokens,
        "output_tokens": n_completion_tokens,
        "total_tokens": token_usage.get("total_tokens")
        or n_prompt_tokens + n_completion_tokens,
    }


class LangchainCallback(core_endpoint.EndpointCallback):
    def handle_classification(self, response: Dict) -> None:
        super().handle_classification(response)

    def handle_generation(self, response: Any) -> None:
        super().handle_generation(response)

        usage = _token_usage(response) or {}
        n_prompt_tokens = usage.get("input_tokens", 0)
        n_completion_tokens = usage.get("output_tokens", 0)
        output_details = usage.get("output_token_details") or {}

        self.cost.n_successful_requests += 1
        self.cost.n_tokens += usage.get(
            "total_tokens", n_prompt_tokens + n_completion_tokens
        )
        self.cost.n_prompt_tokens += n_prompt_tokens
        self.cost.n_completion_tokens += n_completion_tokens
        self.cost.n_reasoning_tokens += output_details.get("reasoning", 0)

        metadata = response.response_metadata or {}
        model_name = metadata.get("model_name") or metadata.get("model") or ""
        prices = _price_per_token(model_name)
        if prices is not None:
            input_price, output_price = prices
            self.cost.cost += (
                n_prompt_tokens * input_price
                + n_completion_tokens * output_price
            )


class LangchainEndpoint(core_endpoint.Endpoint):
    """
    LangChain endpoint.

    Records the usage chat models report on their `AIMessage` replies. A call
    that another endpoint already recorded, such as the OpenAI SDK request
    `ChatOpenAI` makes, is not recorded again. Text completion models
    (`BaseLLM`) return a plain string with no usage, so their calls are not
    recorded.
    """

    # Cannot validate BaseLLM / BaseChatModel as they are pydantic v1 and there
    # is some bug involving their use within pydantic v2.
    # https://github.com/langchain-ai/langchain/issues/10112
    chain: Any  # Union[BaseLLM, BaseChatModel]

    def handle_wrapped_call(
        self,
        func: Callable,
        bindings: inspect.BoundArguments,
        response: Any,
        callback: Optional[core_endpoint.EndpointCallback],
    ) -> Any:
        usage_before = _USAGE_BEFORE_INVOKE.get()
        if usage_before is not None and _recorded_usage() != usage_before:
            # Another endpoint recorded this call while it ran, e.g. the OpenAI
            # endpoint wraps the SDK request `ChatOpenAI` makes. Recording it
            # here too would count it twice.
            return response

        if not isinstance(response, AIMessage) or not _token_usage(response):
            # The cost is unknown. Recording a request with zero tokens would
            # make it look free.
            return response

        self.global_callback.handle_generation(response=response)
        if callback is not None:
            callback.handle_generation(response=response)

        return response

    def wrap_function(self, func):
        wrapped = super().wrap_function(func)
        if wrapped is func:
            # Already instrumented.
            return func

        # Note what was recorded before the call, so `handle_wrapped_call` can
        # tell whether another endpoint recorded it.
        @functools.wraps(wrapped)
        def wrapper(*args, **kwargs):
            token = _USAGE_BEFORE_INVOKE.set(_recorded_usage())
            try:
                return wrapped(*args, **kwargs)
            finally:
                _USAGE_BEFORE_INVOKE.reset(token)

        return wrapper

    def __init__(self, chain: Union[BaseLLM, BaseChatModel], *args, **kwargs):
        if chain is None:
            raise ValueError("`chain` must be specified.")

        if not (isinstance(chain, BaseLLM) or isinstance(chain, BaseChatModel)):
            raise ValueError(
                f"`chain` must be of type {BaseLLM.__name__} or {BaseChatModel.__name__}. "
                f"If you are using DEFERRED mode, this may be due to our inability to serialize `chain`."
            )

        kwargs["chain"] = chain
        kwargs["callback_class"] = LangchainCallback

        super().__init__(*args, **kwargs)

        if isinstance(chain, BaseChatModel):
            # Wrap `invoke` on the class that defines it for this chain:
            # usually `BaseChatModel`, but TruChain sets its own `invoke` on
            # the classes of an app's models. Setting it on a subclass that
            # only inherits it would hide wrappers added to the base later.
            owner = next(
                cls for cls in type(chain).__mro__ if "invoke" in vars(cls)
            )
            self._instrument_class(owner, "invoke")

import inspect
import json
import logging
import pprint
from typing import Any, Callable, Iterable, Iterator, List, Optional

import boto3
from botocore import client as botocore_client
import pydantic
from trulens.core.feedback import endpoint as core_endpoint
from trulens.core.utils import python as python_utils

logger = logging.getLogger(__name__)

pp = pprint.PrettyPrinter()


class _BedrockStreamWrapper:
    """Passthrough wrapper for Bedrock EventStream responses.

    Forwards each chunk to registered TruLens callbacks as the caller iterates
    over the stream, instead of exhausting the stream inside
    ``handle_wrapped_call``.
    """

    def __init__(
        self,
        stream: Iterable[Any],
        callbacks: List[core_endpoint.EndpointCallback],
    ) -> None:
        self._stream = stream
        self._callbacks = callbacks

    def add_callback(self, callback: core_endpoint.EndpointCallback) -> None:
        if not any(cb is callback for cb in self._callbacks):
            self._callbacks.append(callback)

    def __iter__(self) -> Iterator[Any]:
        for chunk in self._stream:
            for cb in self._callbacks:
                cb.handle_generation_chunk(response=chunk)
            yield chunk

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class BedrockCallback(core_endpoint.EndpointCallback):
    def handle_generation_chunk(self, response: Any) -> None:
        super().handle_generation_chunk(response)

        # Example chunk:
        """
        {'chunk': {
            'bytes': b'''{"outputText":"\\nHello! I am a computer program designed to assist you. How can I help you today?",
                 "index":0,
                 "totalOutputTextTokenCount":21,
                 "completionReason":"FINISH",
                 "inputTextTokenCount":3,
                 "amazon-bedrock-invocationMetrics":{
                     "inputTokenCount":3,
                     "outputTokenCount":21,
                     "invocationLatency":1574,
                     "firstByteLatency":1574
                }}'''}}
        """

        if not isinstance(response, dict):
            return

        chunk = response.get("chunk")
        if chunk is None:
            return

        data = chunk.get("bytes")
        if data is None:
            return

        data = json.loads(data.decode())
        if not isinstance(data, dict):
            return

        metrics = data.get("amazon-bedrock-invocationMetrics")
        metadata = data.get("metadata")
        metadata_usage = (
            metadata.get("usage") if isinstance(metadata, dict) else None
        )

        if not isinstance(metrics, dict) and not isinstance(
            metadata_usage, dict
        ):
            return

        input_tokens = (
            metrics.get("inputTokenCount")
            if isinstance(metrics, dict)
            else None
        )
        output_tokens = (
            metrics.get("outputTokenCount")
            if isinstance(metrics, dict)
            else None
        )

        # Amazon Nova streams report 0/0 in amazon-bedrock-invocationMetrics
        # and carry actual token counts in metadata.usage.
        if isinstance(metadata_usage, dict):
            meta_in = metadata_usage.get("inputTokens")
            meta_out = metadata_usage.get("outputTokens")
            if meta_in is not None and (
                input_tokens is None or int(input_tokens) == 0
            ):
                input_tokens = meta_in
            if meta_out is not None and (
                output_tokens is None or int(output_tokens) == 0
            ):
                output_tokens = meta_out

        if output_tokens is not None:
            self.cost.n_completion_tokens += int(output_tokens)
            self.cost.n_tokens += int(output_tokens)

        if input_tokens is not None:
            self.cost.n_prompt_tokens += int(input_tokens)
            self.cost.n_tokens += int(input_tokens)

    def handle_generation(self, response: Any) -> None:
        super().handle_generation(response)

        # Example response for completion:
        """
{'ResponseMetadata': {'HTTPHeaders': {'connection': 'keep-alive',
                                      'content-length': '181',
                                      'content-type': 'application/json',
                                      'date': 'Mon, 04 Dec 2023 23:25:27 GMT',
                                      'x-amzn-bedrock-input-token-count': '3',
                                      'x-amzn-bedrock-invocation-latency': '984',
                                      'x-amzn-bedrock-output-token-count': '20',
                      'HTTPStatusCode': 200,
                      'RetryAttempts': 0},
 'body': <botocore.response.StreamingBody object at 0x2bb6ae250>,
 'contentType': 'application/json'}
 """

        # NOTE(piotrm) LangChain does not currently support cost tracking for
        # Bedrock. We can at least count successes and tokens visible in the
        # example output above.

        was_success = False

        if response is not None:
            metadata = response.get("ResponseMetadata")
            if metadata is not None:
                status = metadata.get("HTTPStatusCode")
                if status is not None and status == 200:
                    was_success = True

                    headers = metadata.get("HTTPHeaders")
                    if headers is not None:
                        output_tokens = headers.get(
                            "x-amzn-bedrock-output-token-count"
                        )
                        if output_tokens is not None:
                            self.cost.n_completion_tokens += int(output_tokens)
                            self.cost.n_tokens += int(output_tokens)

                        input_tokens = headers.get(
                            "x-amzn-bedrock-input-token-count"
                        )
                        if input_tokens is not None:
                            self.cost.n_prompt_tokens += int(input_tokens)
                            self.cost.n_tokens += int(input_tokens)

        if was_success:
            self.cost.n_successful_requests += 1

        else:
            logger.warning(
                f"Could not parse bedrock response outcome to track usage.\n"
                f"{pp.pformat(response)}"
            )


class BedrockEndpoint(core_endpoint.Endpoint):
    """Bedrock endpoint.

    Instruments `invoke_model` and `invoke_model_with_response_stream` methods
    created by `boto3.ClientCreator._create_api_method`.

    Args:
        region_name (str, optional): The specific AWS region name.
            Defaults to "us-east-1"

    """

    region_name: str

    # class not statically known
    client: Any = pydantic.Field(None, exclude=True)

    def __str__(self) -> str:
        return f"BedrockEndpoint(region_name={self.region_name})"

    def __repr__(self) -> str:
        return f"BedrockEndpoint(region_name={self.region_name})"

    def __init__(
        self,
        *args,
        region_name: str = "us-east-1",
        **kwargs,
    ):
        # For constructing BedrockClient below:
        client_kwargs = {k: v for k, v in kwargs.items()}  # copy
        client_kwargs["region_name"] = region_name

        kwargs["region_name"] = region_name

        # for Endpoint
        kwargs["callback_class"] = BedrockCallback

        super().__init__(*args, **kwargs)

        # Note here was are instrumenting a method that outputs a function which
        # we also want to instrument:
        if not python_utils.safe_hasattr(
            botocore_client.ClientCreator._create_api_method,
            core_endpoint.INSTRUMENT,
        ):
            self._instrument_class_wrapper(
                botocore_client.ClientCreator,
                wrapper_method_name="_create_api_method",
                wrapped_method_filter=lambda f: (
                    f.__name__
                    in ["invoke_model", "invoke_model_with_response_stream"]
                ),
            )

        if "client" in kwargs:
            # `self.client` should be already set by super().__init__.

            if not python_utils.safe_hasattr(
                self.client.invoke_model, core_endpoint.INSTRUMENT
            ):
                # If they user instantiated the client before creating our
                # endpoint, the above instrumentation will not have attached our
                # instruments. Do it here instead:
                self._instrument_class(type(self.client), "invoke_model")
                self._instrument_class(
                    type(self.client), "invoke_model_with_response_stream"
                )

        else:
            # This one will be instrumented by our hacks onto _create_api_method
            # above:

            self.client = boto3.client(
                service_name="bedrock-runtime", **client_kwargs
            )

    def handle_wrapped_call(
        self,
        func: Callable,
        bindings: inspect.BoundArguments,
        response: Any,
        callback: Optional[core_endpoint.EndpointCallback],
    ) -> None:
        # TODELETE(otel_tracing). Delete once otel_tracing is no longer
        # experimental.

        if func.__name__ == "invoke_model":
            self.global_callback.handle_generation(response=response)
            if callback is not None:
                callback.handle_generation(response=response)

        elif func.__name__ == "invoke_model_with_response_stream":
            self.global_callback.handle_generation(response=response)
            if callback is not None:
                callback.handle_generation(response=response)

            body = response.get("body")
            if body is not None and isinstance(body, Iterable):
                callbacks: List[core_endpoint.EndpointCallback] = [
                    self.global_callback
                ]
                if (
                    callback is not None
                    and callback is not self.global_callback
                ):
                    callbacks.append(callback)

                if isinstance(body, _BedrockStreamWrapper):
                    for cb in callbacks:
                        body.add_callback(cb)
                else:
                    response["body"] = _BedrockStreamWrapper(body, callbacks)

            else:
                logger.warning(
                    "No iterable body found in `invoke_model_with_response_stream` response."
                )

        else:
            logger.warning("Unhandled wrapped call to %s.", func.__name__)

        return response

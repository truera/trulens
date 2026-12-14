import json
import logging
import re
from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple, Type, Union

import pydantic
from trulens.feedback import llm_provider
from trulens.providers.bedrock import endpoint as bedrock_endpoint

logger = logging.getLogger(__name__)

# Claude models that reject `temperature` with a 400 ("`temperature` is
# deprecated for this model."), matched after the region prefix is stripped.
_CLAUDE_NO_TEMPERATURE_PREFIXES = (
    "anthropic.claude-opus-4-7",
    "anthropic.claude-opus-4-8",
    "anthropic.claude-opus-5",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-haiku-5",
    "anthropic.claude-fable-5",
)

# Mistral models that still use the legacy text-completion schema (`prompt` in,
# `outputs[0].text` out). Every other `mistral.*` model (Mistral Large 3,
# Ministral 3, Magistral, ...) uses the chat schema (`messages` in,
# `choices[0].message.content` out).
_MISTRAL_LEGACY_PREFIXES = (
    "mistral.mistral-7b",
    "mistral.mixtral",
    "mistral.mistral-large-2402",
    "mistral.mistral-small-2402",
)

# Model families that take the OpenAI Chat Completions body (`messages` in,
# `choices[0].message.content` out), matched after the region prefix is
# stripped. DeepSeek-R1 uses a text-completion body instead, so only the
# DeepSeek V3 models are listed.
_CHAT_COMPLETIONS_PREFIXES = ("openai", "deepseek.v3", "qwen")


class Bedrock(llm_provider.LLMProvider):
    """A set of AWS Feedback Functions.

    Args:
        model_id: The specific model id. Defaults to
            "amazon.nova-lite-v1:0".

        *args: args passed to BedrockEndpoint and subsequently to boto3 client
            constructor.

        **kwargs: kwargs passed to BedrockEndpoint and subsequently to boto3
            client constructor.
    """

    DEFAULT_MODEL_ID: ClassVar[str] = "amazon.nova-lite-v1:0"

    # LLMProvider requirement which we do not use:
    model_engine: str = "Bedrock"

    model_id: str
    endpoint: bedrock_endpoint.BedrockEndpoint

    def __init__(
        self,
        *args: Any,
        model_id: Optional[str] = None,
        **kwargs: Any,
    ):
        if model_id is None:
            model_id = self.DEFAULT_MODEL_ID

        # Pass kwargs to Endpoint. Self has additional ones.
        self_kwargs = dict()
        self_kwargs.update(**kwargs)

        self_kwargs["model_id"] = model_id

        self_kwargs["endpoint"] = bedrock_endpoint.BedrockEndpoint(
            *args, **kwargs
        )

        super().__init__(
            **self_kwargs
        )  # need to include pydantic.BaseModel.__init__

    # LLMProvider requirement
    def _create_chat_completion(
        self,
        prompt: Optional[str] = None,
        messages: Optional[Sequence[Dict]] = None,
        response_format: Optional[Type[pydantic.BaseModel]] = None,
        **kwargs,
    ) -> str:
        assert self.endpoint is not None

        # Bedrock's raw InvokeModel request/response shapes below are
        # hand-rolled per model family (Nova, Titan, Anthropic, Cohere, AI21,
        # Mistral, Meta) and none of them wire up a JSON-schema mechanism, so
        # response_format can't be honored here. Disclose this the same way
        # the LangChain provider does for the same "can't support structured
        # outputs" situation, rather than silently dropping it.
        if response_format is not None:
            logger.debug(
                "Ignoring response_format in Bedrock provider; not supported "
                "by the InvokeModel request bodies used here."
            )

        if messages:
            messages_str = " ".join([
                f"{message['role']}: {message['content']}"
                for message in messages
            ])
        elif prompt:
            messages_str = prompt
        else:
            raise ValueError("Either 'messages' or 'prompt' must be supplied.")

        # Cross-region inference profile ids are the provider id prefixed with a
        # region (e.g. "us.amazon.nova-lite-v1:0"). Strip the prefix so the
        # family routing below matches the same way it does for on-demand ids.
        base_model_id = self.model_id
        for region_prefix in (
            "us.",
            "eu.",
            "apac.",
            "jp.",
            "au.",
            "us-gov.",
            "global.",
        ):
            if base_model_id.startswith(region_prefix):
                base_model_id = base_model_id[len(region_prefix) :]
                break

        if "nova" in base_model_id:
            # Amazon Nova uses the Messages API schema, not the legacy Titan
            # text-generation schema used by other amazon.* models.
            # https://docs.aws.amazon.com/nova/latest/userguide/using-invoke-api.html
            body = json.dumps({
                "schemaVersion": "messages-v1",
                "messages": [
                    {"role": "user", "content": [{"text": messages_str}]}
                ],
                "inferenceConfig": {
                    "maxTokens": 4095,
                    "temperature": 0,
                    "topP": 1,
                },
            })
        elif base_model_id.startswith("amazon"):
            body = json.dumps({
                "inputText": messages_str,
                "textGenerationConfig": {
                    "maxTokenCount": 4095,
                    "stopSequences": [],
                    "temperature": 0,
                    "topP": 1,
                },
            })
        elif base_model_id.startswith("anthropic"):
            if not messages:
                raise ValueError(
                    "`messages` argument must be supplied for Anthropic Bedrock models."
                )
            anthropic_body = {
                "messages": messages,
                "max_tokens": 4095,
                "anthropic_version": "bedrock-2023-05-31",
            }
            if messages[0]["role"] == "system":
                anthropic_body["system"] = messages[0]["content"]
                anthropic_body["messages"] = messages[1:]
            # Claude 4.5+ rejects `temperature` together with `top_p`, so only
            # `temperature` is sent, and not to the models that reject it.
            if not base_model_id.startswith(_CLAUDE_NO_TEMPERATURE_PREFIXES):
                anthropic_body["temperature"] = 0
            body = json.dumps(anthropic_body)
        elif base_model_id.startswith("cohere"):
            body = json.dumps({
                "prompt": messages_str,
                "temperature": 0,
                "p": 1,
                "max_tokens": 4095,
            })
        elif base_model_id.startswith("ai21"):
            body = json.dumps({
                "prompt": messages_str,
                "temperature": 0,
                "topP": 1,
                "maxTokens": 8191,
            })

        elif base_model_id.startswith("mistral") and not (
            base_model_id.startswith(_MISTRAL_LEGACY_PREFIXES)
        ):
            body = json.dumps({
                "messages": messages
                or [{"role": "user", "content": messages_str}],
                "temperature": 0,
                "top_p": 1,
                "max_tokens": 4095,
            })

        elif base_model_id.startswith("mistral"):
            body = json.dumps({
                "prompt": messages_str,
                "temperature": 0,
                "top_p": 1,
                "max_tokens": 4095,
            })

        elif base_model_id.startswith("meta"):
            if (
                base_model_id.startswith(("meta.llama3-", "meta.llama4-"))
                and "-instruct" in base_model_id
                and (
                    messages
                    or not messages_str.lstrip().startswith("<|begin_of_text|>")
                )
            ):
                # Bedrock's Llama Instruct template ends with an open assistant turn.
                chat = messages or [{"role": "user", "content": messages_str}]
                turns = "".join(
                    f"<|start_header_id|>{message['role']}<|end_header_id|>\n\n"
                    f"{message['content']}<|eot_id|>"
                    for message in chat
                )
                messages_str = (
                    f"<|begin_of_text|>{turns}"
                    "<|start_header_id|>assistant<|end_header_id|>\n\n"
                )
            body = json.dumps({
                "prompt": messages_str,
                "temperature": 0,
                "top_p": 1,
                "max_gen_len": 2047,
            })

        elif base_model_id.startswith(_CHAT_COMPLETIONS_PREFIXES):
            # OpenAI models take the Chat Completions body. GPT-5.6 and GPT-6
            # reject `max_tokens` and any `temperature` other than the default.
            body = json.dumps({
                "messages": messages
                or [{"role": "user", "content": messages_str}],
                "max_completion_tokens": 4095,
            })
        else:
            raise NotImplementedError(
                f"The Bedrock model selected, `{self.model_id}`, is not yet implemented as a feedback provider"
            )

        # TODO: make textGenerationConfig available for user

        modelId = self.model_id

        accept = "application/json"
        content_type = "application/json"

        response = self.endpoint.client.invoke_model(
            body=body, modelId=modelId, accept=accept, contentType=content_type
        )

        if "nova" in base_model_id:
            # Nova returns the Messages API response shape.
            # https://docs.aws.amazon.com/nova/latest/userguide/using-invoke-api.html
            response_body = json.loads(response.get("body").read())["output"][
                "message"
            ]["content"][0]["text"]

        elif base_model_id.startswith("amazon"):
            response_body = json.loads(response.get("body").read()).get(
                "results"
            )[0]["outputText"]

        elif base_model_id.startswith("anthropic"):
            # Claude can return a `thinking` block before the `text` block.
            response_body = next(
                block["text"]
                for block in json.loads(response.get("body").read())["content"]
                if "text" in block
            )

        elif base_model_id.startswith("cohere"):
            response_body = json.loads(response.get("body").read()).get(
                "generations"
            )[0]["text"]

        elif base_model_id.startswith("mistral") and not (
            base_model_id.startswith(_MISTRAL_LEGACY_PREFIXES)
        ):
            response_body = json.loads(response.get("body").read())["choices"][
                0
            ]["message"]["content"]
        elif base_model_id.startswith("mistral"):
            response_body = json.loads(response.get("body").read()).get(
                "outputs"
            )[0]["text"]
        elif base_model_id.startswith("meta"):
            response_body = json.loads(response.get("body").read()).get(
                "generation"
            )
        elif base_model_id.startswith("ai21"):
            response_body = (
                json
                .loads(response.get("body").read())
                .get("completions")[0]
                .get("data")
                .get("text")
            )
        elif base_model_id.startswith(_CHAT_COMPLETIONS_PREFIXES):
            response_body = json.loads(response.get("body").read())["choices"][
                0
            ]["message"]["content"]
            # gpt-oss puts its reasoning inline; drop it so the score parser
            # only sees the answer.
            response_body = re.sub(
                r"<reasoning>[\s\S]*?</reasoning>\s*", "", response_body
            )

        return response_body

    def generate_score(
        self,
        system_prompt: str,
        user_prompt: Optional[str] = None,
        min_score_val: int = 0,
        max_score_val: int = 3,
        temperature: float = 0.0,
    ) -> float:
        """
        Base method to generate a score only, used for evaluation.

        Args:
            system_prompt: A pre-formatted system prompt.
            user_prompt: An optional user prompt.
            min_score_val: The minimum score value. Default is 0.
            max_score_val: The maximum score value. Default is 3.
            temperature: The temperature value for LLM score generation. Default is 0.0.

        Returns:
            The score on a 0-1 scale.
        """
        if temperature != 0.0:
            logger.warning(
                "The `temperature` argument is ignored for Bedrock provider."
            )
        return super().generate_score(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            min_score_val=min_score_val,
            max_score_val=max_score_val,
            temperature=temperature,
        )

    def generate_score_and_reasons(
        self,
        system_prompt: str,
        user_prompt: Optional[str] = None,
        min_score_val: int = 0,
        max_score_val: int = 3,
        temperature: float = 0.0,
    ) -> Union[float, Tuple[float, Dict]]:
        if temperature != 0.0:
            logger.warning(
                "The `temperature` argument is ignored for Bedrock provider."
            )
        return super().generate_score_and_reasons(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            min_score_val=min_score_val,
            max_score_val=max_score_val,
            temperature=temperature,
        )

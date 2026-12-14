import logging
import os
from typing import ClassVar, Optional

from trulens.providers.openai import provider as openai_provider

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://api.nodecode.ai/v1"


class Nodecode(openai_provider.OpenAI):
    """Out of the box feedback functions calling models through the
    [Nodecode](https://nodecode.ai/docs/cyber) OpenAI-compatible API.

    Nodecode is a paid self-serve inference API operated by Foresight Labs
    (based in the EU) with memory-only zero data retention. This provider
    preconfigures the default endpoint (`https://api.nodecode.ai/v1`), API key
    lookup (`NODECODE_API_KEY`), and default model (`nodecode-cyber-v1`) so
    feedback functions can target Nodecode without manual `base_url` plumbing.

    Because Nodecode is API-compatible with OpenAI (Chat Completions and the
    Responses API), the OpenAI implementation is reused as-is: capability
    probing, structured outputs, and the Responses API work without changes.

    !!! warning
        _Nodecode_ does not expose the _OpenAI_ moderation endpoint (e.g.
        `text-moderation-stable`), so the `moderation_*` feedback functions
        will not work through this provider.

    Create a Nodecode Provider with out of the box feedback functions.

    Example:
        ```python
        from trulens.providers.nodecode import Nodecode

        # Uses NODECODE_API_KEY and the default model nodecode-cyber-v1.
        provider = Nodecode()
        ```

        Override the model or endpoint explicitly:

        ```python
        provider = Nodecode(
            model_engine="nodecode-cyber-v1",
            base_url="https://api.nodecode.ai/v1",
        )
        ```

    Args:
        model_engine: The Nodecode model ID to use, e.g. `nodecode-cyber-v1`.
            Defaults to `nodecode-cyber-v1`.

        base_url: The Nodecode OpenAI-compatible base URL. Defaults to the
            `NODECODE_BASE_URL` environment variable if set, otherwise
            `https://api.nodecode.ai/v1`.

        api_key: The Nodecode API key (prefixed `sk-nc-`). Defaults to the
            `NODECODE_API_KEY` environment variable. Must be set either here
            or in the environment.

        **kwargs: Additional arguments to pass to the
            [OpenAIEndpoint][trulens.providers.openai.endpoint.OpenAIEndpoint]
            which are then passed to
            [OpenAIClient][trulens.providers.openai.endpoint.OpenAIClient]
            and finally to the OpenAI client (for example `api_key`,
            `base_url`).
    """

    DEFAULT_MODEL_ENGINE: ClassVar[str] = "nodecode-cyber-v1"

    def __init__(
        self,
        *args,
        model_engine: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        **kwargs: dict,
    ):
        if model_engine is None:
            model_engine = self.DEFAULT_MODEL_ENGINE

        if base_url is None:
            base_url = os.environ.get("NODECODE_BASE_URL") or _DEFAULT_BASE_URL

        if api_key is None:
            api_key = os.environ.get("NODECODE_API_KEY")
        if not api_key:
            raise ValueError(
                "NODECODE_API_KEY must be set in the environment or "
                "passed as `api_key` to the Nodecode provider."
            )

        super().__init__(
            *args,
            model_engine=model_engine,
            base_url=base_url,
            api_key=api_key,
            **kwargs,
        )

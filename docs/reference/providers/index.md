# Providers

Providers derive from [Provider][trulens.core.feedback.provider.Provider] and
some derive from [LLMProvider][trulens.feedback.llm_provider.LLMProvider].

## 📦 Optional Providers

- [Cortex][trulens.providers.cortex.provider.Cortex] in package
  `trulens-providers-cortex`.

    ```bash
    pip install trulens-providers-cortex
    ```

- [Langchain][trulens.providers.langchain.provider.Langchain] in package
  `trulens-providers-langchain`.

    ```bash
    pip install trulens-providers-langchain
    ```

- [Bedrock][trulens.providers.bedrock.provider.Bedrock] in package
  `trulens-providers-bedrock`.

    ```bash
    pip install trulens-providers-bedrock
    ```

- [Google][trulens.providers.google.provider.Google] in package
  `trulens-providers-google`. Requires Python > 3.9.

    ```bash
    pip install trulens-providers-google
    ```

- [HuggingFace][trulens.providers.huggingface.provider.Huggingface],
  [HuggingFaceLocal][trulens.providers.huggingface.provider.HuggingfaceLocal] in
  package `trulens-providers-huggingface`.

    ```bash
    pip install trulens-providers-huggingface
    ```

- [LiteLLM][trulens.providers.litellm.provider.LiteLLM] in package
  `trulens-providers-litellm`.

    ```bash
    pip install trulens-providers-litellm
    ```

- [OpenAI][trulens.providers.openai.provider.OpenAI],
  [AzureOpenAI][trulens.providers.openai.provider.AzureOpenAI] in package
  `trulens-providers-openai`.

    ```bash
    pip install trulens-providers-openai
    ```

- [Ollama][trulens.providers.ollama.provider.Ollama] in package
  `trulens-providers-ollama`. Runs feedback functions against a local (or
  remote) [Ollama](https://ollama.com/) server without an API key.

    ```bash
    pip install trulens-providers-ollama
    ```

- [Nodecode][trulens.providers.nodecode.provider.Nodecode] in package
  `trulens-providers-nodecode`. Runs feedback functions against the
  [Nodecode](https://nodecode.ai/docs/cyber) OpenAI-compatible API.

    ```bash
    pip install trulens-providers-nodecode
    ```

"""The docstring examples of `trulens.feedback.embeddings.Embeddings` run."""

import inspect
import re
import textwrap

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("sklearn")

from llama_index.core.embeddings import MockEmbedding  # noqa: E402
from trulens.feedback import embeddings as feedback_embeddings  # noqa: E402

_METHODS = [
    feedback_embeddings.Embeddings.__init__,
    feedback_embeddings.Embeddings.cosine_distance,
    feedback_embeddings.Embeddings.manhattan_distance,
    feedback_embeddings.Embeddings.euclidean_distance,
]


def _example(method) -> str:
    doc = inspect.getdoc(method)
    match = re.search(r"```python\n(.*?)```", doc, re.DOTALL)
    assert match is not None, f"{method.__qualname__} has no example"
    code = textwrap.dedent(match.group(1))
    # Swap the paid embedder for one that needs no key or network.
    code = code.replace(
        "from llama_index.embeddings.openai import OpenAIEmbedding",
        "from llama_index.core.embeddings import MockEmbedding"
        " as OpenAIEmbedding",
    )
    return code.replace("OpenAIEmbedding()", "OpenAIEmbedding(embed_dim=4)")


@pytest.mark.optional
@pytest.mark.parametrize("method", _METHODS, ids=lambda m: m.__qualname__)
def test_docstring_example_runs(method):
    exec(_example(method), {})


@pytest.mark.optional
def test_distances_are_zero_for_equal_embeddings():
    embeddings = feedback_embeddings.Embeddings(
        embed_model=MockEmbedding(embed_dim=4)
    )
    assert embeddings.cosine_distance("query", "document") == pytest.approx(0)

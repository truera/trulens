"""Integration context filters apply to async calls as well as sync ones."""

import asyncio
import threading

import pytest
from trulens.core.feedback import feedback as core_feedback

pytestmark = pytest.mark.optional

TEXTS = ["relevant one", "irrelevant", "relevant two"]


@pytest.fixture(params=["langchain", "llamaindex"])
def filters(request):
    """Each integration's real sync and async entry points over `TEXTS`."""
    if request.param == "langchain":
        embeddings = pytest.importorskip("langchain_core.embeddings")
        vectorstores = pytest.importorskip("langchain_core.vectorstores")
        guardrails = pytest.importorskip("trulens.apps.langchain.guardrails")

        store = vectorstores.InMemoryVectorStore.from_texts(
            TEXTS, embedding=embeddings.DeterministicFakeEmbedding(size=4)
        )

        def build(feedback):
            retriever = guardrails.WithFeedbackFilterDocuments.of_retriever(
                store.as_retriever(), feedback=feedback, threshold=0.5
            )

            async def run_async():
                docs = await retriever.ainvoke("query")
                return [doc.page_content for doc in docs]

            return (
                lambda: [doc.page_content for doc in retriever.invoke("query")],
                run_async,
            )

    else:
        core = pytest.importorskip("llama_index.core")
        llms = pytest.importorskip("llama_index.core.llms")
        schema = pytest.importorskip("llama_index.core.schema")
        guardrails = pytest.importorskip("trulens.apps.llamaindex.guardrails")

        index = core.VectorStoreIndex(
            [schema.TextNode(text=text) for text in TEXTS],
            embed_model=core.MockEmbedding(embed_dim=4),
        )

        def build(feedback):
            engine = guardrails.WithFeedbackFilterNodes(
                index.as_query_engine(
                    llm=llms.MockLLM(), similarity_top_k=len(TEXTS)
                ),
                feedback=feedback,
                threshold=0.5,
            )

            def texts(response):
                return [n.node.get_text() for n in response.source_nodes]

            async def run_async():
                return texts(await engine.aquery("query"))

            return lambda: texts(engine.query("query")), run_async

    return build


def test_async_call_keeps_the_same_contexts_as_sync(filters):
    def judge(query, text):
        return 0.1 if text == "irrelevant" else 0.9

    run_sync, run_async = filters(core_feedback.Feedback(judge))

    kept = asyncio.run(run_async())

    assert sorted(kept) == ["relevant one", "relevant two"]
    assert kept == run_sync()


def test_async_call_leaves_the_event_loop_free_while_judging(filters):
    judging = threading.Event()
    loop_ran = threading.Event()

    def judge(query, text):
        judging.set()
        # Only the event loop sets this, so a blocked loop rejects every context.
        return 1.0 if loop_ran.wait(timeout=5) else 0.0

    _, run_async = filters(core_feedback.Feedback(judge))

    async def main():
        task = asyncio.create_task(run_async())
        while not task.done():
            await asyncio.sleep(0.01)
            if judging.is_set():
                loop_ran.set()
        return await task

    assert sorted(asyncio.run(main())) == sorted(TEXTS)

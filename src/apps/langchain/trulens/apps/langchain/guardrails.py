import asyncio
import logging
from typing import Any, List

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from trulens.core.feedback import feedback as core_feedback
from trulens.core.guardrails import base as guardrails_base
from trulens.core.utils import serial as serial_utils
from trulens.core.utils import threading as threading_utils

logger = logging.getLogger(__name__)


class WithFeedbackFilterDocuments(VectorStoreRetriever):
    """A VectorStoreRetriever that filters documents using a minimum threshold
    on a feedback function before returning them.

    Unparsable or non-finite feedback scores exclude the affected document
    and log a warning, matching the core context filter.

    Args:
        feedback: use this feedback function to score each document.

        threshold: and keep documents only if their feedback value is at least
            this threshold.

    Example: "Using TruLens guardrail context filters with Langchain"

        ```python
        from trulens.apps.langchain import WithFeedbackFilterDocuments

        # note: feedback function used for guardrail must only return a score, not also reasons
        feedback = Feedback(provider.context_relevance).on_input().on(context)

        filtered_retriever = WithFeedbackFilterDocuments.of_retriever(
            retriever=retriever,
            feedback=feedback,
            threshold=0.5
        )

        rag_chain = {"context": filtered_retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

        tru_recorder = TruChain(rag_chain,
            app_name='ChatApplication',
            app_version='filtered_retriever',
        )

        with tru_recorder as recording:
            llm_response = rag_chain.invoke("What is Task Decomposition?")
        ```
    """

    feedback: core_feedback.Feedback
    threshold: float

    def __init__(
        self,
        feedback: core_feedback.Feedback,
        threshold: float,
        *args,
        **kwargs,
    ):
        super().__init__(
            *args, feedback=feedback, threshold=threshold, **kwargs
        )

    # Signature must match
    # langchain.schema.retriever.BaseRetriever._get_relevant_documents .
    def _get_relevant_documents(
        self, query: str, *, run_manager
    ) -> List[Document]:
        """
        An internal method to accomplish three tasks:

        1. Get relevant documents.
        2. Evaluate documents with a specified feedback function.
        3. Filter out documents that do not meet the minimum threshold.

        Args:
            query: str - the query string to search for relevant documents.

            run_manager: RunManager - the run manager to handle document retrieval.

        Returns:
        - List[Document]: a list of filtered, relevant documents.
        """
        # Get relevant docs using super class:
        docs = super()._get_relevant_documents(query, run_manager=run_manager)
        return self._filter_documents(query, docs)

    # Signature must match
    # langchain.schema.retriever.BaseRetriever._aget_relevant_documents .
    async def _aget_relevant_documents(
        self, query: str, *, run_manager
    ) -> List[Document]:
        """
        The async counterpart of `_get_relevant_documents`, used by `ainvoke`.

        Args:
            query: str - the query string to search for relevant documents.

            run_manager: AsyncRunManager - the run manager to handle document retrieval.

        Returns:
        - List[Document]: a list of filtered, relevant documents.
        """
        docs = await super()._aget_relevant_documents(
            query, run_manager=run_manager
        )
        # Feedback functions are synchronous, so wait for them off the event loop.
        return await asyncio.to_thread(self._filter_documents, query, docs)

    def _filter_documents(
        self, query: str, docs: List[Document]
    ) -> List[Document]:
        """
        Keep the documents that meet the minimum threshold.

        Args:
            query: str - the query string the documents were retrieved for.

            docs: List[Document] - the retrieved documents.

        Returns:
        - List[Document]: a list of filtered, relevant documents.
        """
        # Evaluate the filter on each, in parallel. Results are read back in
        # retrieval order so the kept documents keep the retriever's ranking.
        with threading_utils.ThreadPoolExecutor(
            max_workers=max(1, len(docs))
        ) as ex:
            futures = [
                ex.submit(
                    lambda doc=doc: self.feedback(query, doc.page_content)
                )
                for doc in docs
            ]
            filtered = []
            for doc, future in zip(docs, futures):
                result = future.result()
                if not isinstance(result, float):
                    raise TypeError(
                        "Guardrails can only be used with feedback functions that return a float."
                    )
                try:
                    guardrails_base._validate_feedback_score(result)
                except ValueError:
                    logger.warning(
                        "Excluding document with invalid guardrail score %r.",
                        result,
                    )
                    continue
                if (
                    self.feedback.higher_is_better and result > self.threshold
                ) or (
                    not self.feedback.higher_is_better
                    and result < self.threshold
                ):
                    filtered.append(doc)

        # Return only the filtered ones.
        return filtered

    @staticmethod
    def of_retriever(retriever: VectorStoreRetriever, **kwargs: Any):
        """
        Create a new instance of WithFeedbackFilterDocuments based on an existing retriever.

        The new instance will:

        1. Get relevant documents (like the existing retriever its based on).
        2. Evaluate documents with a specified feedback function.
        3. Filter out documents that do not meet the minimum threshold.

        Args:
            retriever: VectorStoreRetriever - the base retriever to use.

            **kwargs: additional keyword arguments.

        Returns:
        - WithFeedbackFilterDocuments: a new instance of WithFeedbackFilterDocuments.
        """
        return WithFeedbackFilterDocuments(
            **kwargs, **(serial_utils.model_dump(retriever))
        )

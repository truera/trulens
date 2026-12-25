import asyncio
import logging
from typing import Any, List

from llama_index.core.indices.query.schema import QueryBundle
from llama_index.core.query_engine.retriever_query_engine import (
    RetrieverQueryEngine,
)
from llama_index.core.schema import NodeWithScore
from trulens.core.feedback import feedback as core_feedback
from trulens.core.guardrails import base as guardrails_base
from trulens.core.utils.threading import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class WithFeedbackFilterNodes(RetrieverQueryEngine):
    """
    A BaseQueryEngine that filters documents using a minimum threshold
    on a feedback function before returning them.

    Unparsable or non-finite feedback scores exclude the affected node and
    log a warning, matching the core context filter.

    Args:
        feedback: use this feedback function to score each document.

        threshold: and keep documents only if their feedback value is at least this threshold.

    Example: "Using TruLens guardrail context filters with LlamaIndex"
        ```python
        from trulens.apps.llamaindex.guardrails import WithFeedbackFilterNodes

        # note: feedback function used for guardrail must only return a score, not also reasons
        feedback = (
            Feedback(provider.context_relevance)
            .on_input()
            .on(context)
        )

        filtered_query_engine = WithFeedbackFilterNodes(query_engine, feedback=feedback, threshold=0.5)

        tru_recorder = TruLlama(filtered_query_engine,
            app_name="LlamaIndex_App",
            app_version="v1_filtered"
        )

        with tru_recorder as recording:
            llm_response = filtered_query_engine.query("What did the author do growing up?")
        ```
    """

    feedback: core_feedback.Feedback
    threshold: float

    def __init__(
        self,
        query_engine: RetrieverQueryEngine,
        feedback: core_feedback.Feedback,
        threshold: float,
        *args,
        **kwargs,
    ):
        super().__init__(
            retriever=query_engine.retriever,
            response_synthesizer=query_engine._response_synthesizer,
            node_postprocessors=query_engine._node_postprocessors,
            callback_manager=query_engine.callback_manager,
        )
        self.query_engine = query_engine
        self.feedback = feedback
        self.threshold = threshold

    def query(self, query: QueryBundle, **kwargs: Any) -> List[NodeWithScore]:
        """
        An extended query method that will:

        1. Query the engine with the given query bundle (like before).
        2. Evaluate nodes with a specified feedback function.
        3. Filter out nodes that do not meet the minimum threshold.
        4. Synthesize with only the filtered nodes.

        Args:
            query (QueryBundle): The query bundle to search for relevant nodes.
            **kwargs: additional keyword arguments.

        Returns:
            List[NodeWithScore]: a list of filtered, relevant nodes.
        """
        # Get relevant docs using super class:
        nodes = self.query_engine.retrieve(query_bundle=query)
        return self.query_engine.synthesize(
            query_bundle=query, nodes=self._filter_nodes(query, nodes), **kwargs
        )

    async def aquery(
        self, query: QueryBundle, **kwargs: Any
    ) -> List[NodeWithScore]:
        """
        The async counterpart of `query`.

        Args:
            query (QueryBundle): The query bundle to search for relevant nodes.
            **kwargs: additional keyword arguments.

        Returns:
            List[NodeWithScore]: a list of filtered, relevant nodes.
        """
        nodes = await self.query_engine.aretrieve(query_bundle=query)
        # Feedback functions are synchronous, so wait for them off the event loop.
        filtered_nodes = await asyncio.to_thread(
            self._filter_nodes, query, nodes
        )
        return await self.query_engine.asynthesize(
            query_bundle=query, nodes=filtered_nodes, **kwargs
        )

    def _filter_nodes(
        self, query: QueryBundle, nodes: List[NodeWithScore]
    ) -> List[NodeWithScore]:
        """
        Keep the nodes that meet the minimum threshold.

        Args:
            query (QueryBundle): The query bundle the nodes were retrieved for.
            nodes (List[NodeWithScore]): The retrieved nodes.

        Returns:
            List[NodeWithScore]: a list of filtered, relevant nodes.
        """
        # Evaluate the filter on each node in parallel. Results are read back
        # in retrieval order so the kept nodes keep the retriever's ranking.
        with ThreadPoolExecutor(max_workers=max(1, len(nodes))) as ex:
            futures = [
                ex.submit(
                    lambda node=node: self.feedback(query, node.node.get_text())
                )
                for node in nodes
            ]
            filtered = []
            for node, future in zip(nodes, futures):
                result = future.result()
                if not isinstance(result, float):
                    raise ValueError(
                        "Guardrails can only be used with feedback functions that return a float."
                    )
                try:
                    guardrails_base._validate_feedback_score(result)
                except ValueError:
                    logger.warning(
                        "Excluding node with invalid guardrail score %r.",
                        result,
                    )
                    continue
                if (
                    self.feedback.higher_is_better and result > self.threshold
                ) or (
                    not self.feedback.higher_is_better
                    and result < self.threshold
                ):
                    filtered.append(node)

        return filtered

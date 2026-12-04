from collections.abc import Callable
from collections.abc import Sequence
import logging
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Optional,
)
import warnings

import numpy as np
import pandas as pd
import pydantic
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import roc_auc_score
from sklearn.utils.multiclass import type_of_target
from trulens.core.utils import imports as import_utils
from trulens.core.utils import pyschema as pyschema_utils
from trulens.core.utils import serial as serial_utils
from trulens.core.utils import stats as stats_utils
from trulens.feedback import generated as feedback_generated
from trulens.feedback import llm_provider

# NOTE: bert-score is imported lazily, inside the one method that uses it.
# `bert_score` imports torch and transformers at module scope, and this module is
# re-exported by `trulens.feedback.__init__`, so importing it eagerly made every
# importer of `trulens.feedback` pay for torch. torch's import also dlopens
# bundled CUDA libraries, which has segfaulted Python 3.13 CI workers mid-test.
_BERT_SCORE_MESSAGES = import_utils.format_import_errors(
    "bert-score", purpose="measuring BERT Score"
)

if TYPE_CHECKING:
    from bert_score import BERTScorer

with import_utils.OptionalImports(
    messages=import_utils.format_import_errors(
        "evaluate", purpose="using certain metrics"
    )
):
    import evaluate

logger = logging.getLogger(__name__)


# Canonical implementation lives in trulens-core; re-export for back-compat.
paired_permutation_pvalue = stats_utils.paired_permutation_pvalue


def _dcg(scores: list[float]) -> float:
    """Discounted cumulative gain: ``sum(score_i / log2(i + 2))`` (0-based)."""
    return sum(score / np.log2(i + 2) for i, score in enumerate(scores))


def _relevant_golden_chunks(
    golden_chunks_and_scores: list[tuple[str, float]],
) -> set[str]:
    """Golden chunks whose relevance score is above 0.

    A chunk annotated with a score of 0 was judged not relevant, so it must not
    count as a hit, the same as in ``ndcg_at_k``, where it adds no gain. A chunk
    annotated more than once keeps its first score, as in ``ndcg_at_k``.
    """
    first_scores: dict[str, float] = {}
    for chunk, score in golden_chunks_and_scores:
        first_scores.setdefault(chunk, score)
    return {chunk for chunk, score in first_scores.items() if score > 0}


def _validate_relevance_scores(
    retrieved_context_chunks: list[str],
    relevance_scores: Sequence[float] | None,
) -> None:
    """Require one score per retrieved chunk when scores are supplied."""
    if relevance_scores is not None and len(relevance_scores) != len(
        retrieved_context_chunks
    ):
        raise ValueError(
            "relevance_scores must have the same length as "
            "retrieved_context_chunks; "
            f"got {len(retrieved_context_chunks)} chunks and "
            f"{len(relevance_scores)} scores."
        )


def _validate_k(k: int | None) -> None:
    """Require a positive `k` when one is supplied.

    `None` means "use every retrieved chunk". A `k` below 1 used to be
    treated the same way (`0`) or sliced from the end (negative), so a
    metric asked about the top 0 chunks reported the score of all of them.
    """
    if k is not None and k < 1:
        raise ValueError(f"k must be a positive integer; got {k}.")


def _has_scores(relevance_scores: Sequence[float] | None) -> bool:
    """Whether relevance scores were supplied (a NumPy array is allowed)."""
    return relevance_scores is not None and len(relevance_scores) > 0


# TODEP
class GroundTruthAgreement(
    pyschema_utils.WithClassInfo, serial_utils.SerialModel
):
    """Measures Agreement against a Ground Truth."""

    ground_truth: (
        list[dict] | Callable | pd.DataFrame | pyschema_utils.FunctionOrMethod
    )
    provider: llm_provider.LLMProvider

    # Note: the bert scorer object isn't serializable
    # It's a class member because creating it is expensive
    bert_scorer: object

    ground_truth_imp: Callable | None = pydantic.Field(None, exclude=True)

    conversation_id: str | None = None
    """Optional default conversation ID for memory recall and IR metrics."""

    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(
        arbitrary_types_allowed=True
    )

    def __init__(
        self,
        ground_truth: list[dict]
        | Callable
        | pd.DataFrame
        | pyschema_utils.FunctionOrMethod,
        provider: llm_provider.LLMProvider | None = None,
        bert_scorer: Optional["BERTScorer"] = None,
        conversation_id: str | None = None,
        **kwargs,
    ):
        """Measures Agreement against a Ground Truth.

        Usage 1:
            ```python
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.openai import OpenAI
            golden_set = [
                {"query": "who invented the lightbulb?", "expected_response": "Thomas Edison"},
                {"query": "¿quien invento la bombilla?", "expected_response": "Thomas Edison"}
            ]
            ground_truth_collection = GroundTruthAgreement(golden_set, provider=OpenAI())
            ```

        Usage 2:
            ```python
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.openai import OpenAI
            from trulens.core.session import TruSession

            session = TruSession()
            ground_truth_dataset = session.get_ground_truths_by_dataset("hotpotqa") # assuming a dataset "hotpotqa" has been created and persisted in the DB

            ground_truth_collection = GroundTruthAgreement(ground_truth_dataset, provider=OpenAI())
            ```

        Usage 3:
            ```python
            from snowflake.snowpark import Session
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.cortex import Cortex
            ground_truth_imp = llm_app
            response = llm_app(prompt)

            snowflake_connection_parameters = {
                "account": os.environ["SNOWFLAKE_ACCOUNT"],
                "user": os.environ["SNOWFLAKE_USER"],
                "password": os.environ["SNOWFLAKE_USER_PASSWORD"],
                "database": os.environ["SNOWFLAKE_DATABASE"],
                "schema": os.environ["SNOWFLAKE_SCHEMA"],
                "warehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
            }

            snowpark_session = Session.builder.configs(snowflake_connection_parameters).create()

            ground_truth_collection = GroundTruthAgreement(
                ground_truth_imp,
                provider=Cortex(
                    snowpark_session=snowpark_session,
                    model_engine="mistral-7b",
                ),
            )
            ```

        Args:
            ground_truth: A list of query/response pairs or a function, or a
                dataframe containing ground truth dataset, or callable that
                returns a ground truth string given a prompt string.

            provider: The provider to use for
                agreement measures.

            bert_scorer: Internal Usage for
                DB serialization.

            conversation_id: Optional conversation ID to scope ground truth
                lookups. IR metrics use this as a default when no ID is passed
                to the metric; a per-call ID takes precedence. Memory recall
                uses this ID to select the matching ground truth entry.
                Ground truth persisted with add_ground_truth_to_dataset does
                not retain conversation_id, so conversation-scoped metrics
                require an in-memory list or callable with conversation IDs.

        """
        if provider is None:
            warnings.warn(
                "Default provider is being deprecated. Defaulting to OpenAI.",
                DeprecationWarning,
                stacklevel=2,
            )
            if not import_utils.is_package_installed(
                "trulens-providers-openai"
            ):
                raise ImportError(
                    "`trulens-providers-openai` package is required for the default OpenAI provider."
                )
            else:
                from trulens.providers.openai import OpenAI

                provider = OpenAI()

        if isinstance(ground_truth, list):
            ground_truth_imp = None
        elif isinstance(ground_truth, pyschema_utils.FunctionOrMethod):
            ground_truth_imp = ground_truth.load()
        elif isinstance(ground_truth, Callable):
            ground_truth_imp = ground_truth
            ground_truth = pyschema_utils.FunctionOrMethod.of_callable(
                ground_truth
            )
        elif isinstance(ground_truth, pd.DataFrame):
            ground_truth_df = ground_truth
            ground_truth = []
            for _, row in ground_truth_df.iterrows():
                entry = row.to_dict()
                ground_truth.append(entry)
            ground_truth_imp = None
        elif isinstance(ground_truth, dict):
            # Serialized pyschema_utils.FunctionOrMethod?
            ground_truth = pyschema_utils.FunctionOrMethod.model_validate(
                ground_truth
            )
            ground_truth_imp = ground_truth.load()
        else:
            raise TypeError(
                f"Unhandled ground_truth type: {type(ground_truth)}."
            )

        super().__init__(
            ground_truth=ground_truth,
            ground_truth_imp=ground_truth_imp,
            provider=provider,
            bert_scorer=bert_scorer,
            conversation_id=conversation_id,
            **kwargs,
        )

    def _find_response(self, prompt: str) -> str | None:
        if self.ground_truth_imp is not None:
            return self.ground_truth_imp(prompt)

        responses = [
            qr["expected_response"]
            for qr in self.ground_truth
            if qr["query"] == prompt
        ]
        if responses:
            return responses[0]
        else:
            return None

    def _find_golden_context_chunks_and_scores(
        self, prompt: str, conversation_id: str | None = None
    ) -> list[tuple[str, float]] | None:
        """Look up golden chunks, optionally scoped to one conversation.

        A per-call ID takes precedence over the instance's default ID.
        A callable ground truth receives ``conversation_id`` as a keyword when
        supplied; existing one-argument callables keep their original call.
        """
        if conversation_id is None:
            conversation_id = self.conversation_id

        if self.ground_truth_imp is not None:
            if conversation_id is None:
                return self.ground_truth_imp(prompt)
            return self.ground_truth_imp(
                prompt, conversation_id=conversation_id
            )

        golden_context_chunks = [
            (
                chunk["text"],
                chunk.get("expect_score", 1),
            )
            for qr in self.ground_truth
            if qr["query"] == prompt
            and (
                conversation_id is None
                or qr.get("conversation_id") == conversation_id
            )
            for chunk in qr["expected_chunks"]
        ]
        if golden_context_chunks:
            return golden_context_chunks
        else:
            return None

    def _find_score(self, prompt: str, response: str) -> float | None:
        if self.ground_truth_imp is not None:
            return self.ground_truth_imp(prompt)

        responses = [
            qr["expected_score"]
            for qr in self.ground_truth
            if qr["query"] == prompt and qr["expected_response"] == response
        ]
        if responses:
            return responses[0]
        else:
            return None

    # TODEP
    def agreement_measure(
        self,
        prompt: str,
        response: str,
    ) -> float | tuple[float, dict[str, str]]:
        """
        Uses OpenAI's Chat GPT Model. A function that measures
        similarity to ground truth. A second template is given to Chat GPT
        with a prompt that the original response is correct, and measures
        whether previous Chat GPT's response is similar.

        Example:
            ```python
            from trulens.core import Metric, Selector
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.openai import OpenAI

            golden_set = [
                {"query": "who invented the lightbulb?", "expected_response": "Thomas Edison"},
                {"query": "¿quien invento la bombilla?", "expected_response": "Thomas Edison"}
            ]
            ground_truth_collection = GroundTruthAgreement(golden_set, provider=OpenAI())

            feedback = Metric(
                implementation=ground_truth_collection.agreement_measure,
                name="Agreement Measure",
                selectors={
                    "prompt": Selector.select_record_input(),
                    "response": Selector.select_record_output(),
                },
            )
            ```

        Args:
            prompt (str): A text prompt to an agent.
            response (str): The agent's response to the prompt.

        Returns:
            float: A value between 0 and 1. 0 being "not in agreement" and 1
                being "in agreement".
            dict: with key 'ground_truth_response'
        """
        ground_truth_response = self._find_response(prompt)
        if ground_truth_response:
            agreement_txt = self.provider._get_answer_agreement(
                prompt, response, ground_truth_response
            )
            ret = (
                feedback_generated.re_0_10_rating(agreement_txt) / 10,
                {"ground_truth_response": ground_truth_response},
            )
        else:
            ret = np.nan

        return ret

    def ndcg_at_k(
        self,
        query: str,
        retrieved_context_chunks: list[str],
        relevance_scores: Sequence[float] | None = None,
        k: int | None = None,
        conversation_id: str | None = None,
    ) -> float:
        """
        Compute NDCG@k for a given query and retrieved context chunks.

        Args:
            query (str): The input query string.
            retrieved_context_chunks (List[str]): List of retrieved context chunks.
            relevance_scores (Optional[List[float]]): Relevance scores for each retrieved chunk.
            k (Optional[int]): Rank position up to which to compute NDCG. If None, compute for all retrieved chunks.
            conversation_id (Optional[str]): Score only ground truth from
                this conversation. If None, use the instance
                conversation_id, or all matching rows when no ID is set.

        Returns:
            float: Computed NDCG@k score.

        Raises:
            ValueError: If supplied relevance scores and chunks differ in
                length, or if `k` is given and is below 1.
        """
        _validate_relevance_scores(retrieved_context_chunks, relevance_scores)
        _validate_k(k)
        # Step 1: Find the ground truth context chunks for the given query
        ground_truth_context_chunks_and_scores = (
            self._find_golden_context_chunks_and_scores(
                query, conversation_id=conversation_id
            )
        )
        if ground_truth_context_chunks_and_scores:
            k = k or len(
                retrieved_context_chunks
            )  # If k is None, use all retrieved chunks

            # Step 2: Extract ground truth chunks and their relevance scores
            golden_chunks = [
                chunk[0] for chunk in ground_truth_context_chunks_and_scores
            ]
            golden_scores = [
                chunk[1] for chunk in ground_truth_context_chunks_and_scores
            ]

            # Step 3: If relevance scores are provided, sort retrieved chunks by scores in descending order
            if _has_scores(relevance_scores):
                # Zip together retrieved chunks and relevance scores
                retrieved_with_scores = list(
                    zip(retrieved_context_chunks, relevance_scores)
                )
                # Sort by scores in descending order
                retrieved_with_scores.sort(key=lambda x: x[1], reverse=True)
                # Extract the sorted chunks
                retrieved_context_chunks = [
                    chunk for chunk, _ in retrieved_with_scores
                ]

            # Step 4: Create a binary relevance vector for the retrieved chunks based on golden chunks
            rel_scores = [0.0] * len(
                retrieved_context_chunks
            )  # Initialize with 0 relevance for all
            # Credit each golden chunk at most once: a retriever that returns
            # the same relevant chunk more than once must not earn its
            # relevance repeatedly, which would push DCG above the ideal DCG
            # and yield NDCG > 1.
            consumed_golden = set()
            for i, chunk in enumerate(retrieved_context_chunks[:k]):
                if chunk in golden_chunks and chunk not in consumed_golden:
                    index_in_golden = golden_chunks.index(chunk)
                    rel_scores[i] = golden_scores[
                        index_in_golden
                    ]  # Use the true relevance score
                    consumed_golden.add(chunk)

            # Step 5: Compute NDCG@k directly from the standard formula.
            # DCG discounts each retrieved chunk's golden relevance by the
            # log of its rank; IDCG is the best achievable DCG@k, i.e. the
            # golden scores in descending order. This is computed by hand
            # rather than via sklearn's ndcg_score, which requires matching
            # y_true/y_score shapes (it raises when the golden set annotates
            # fewer/more chunks than the retriever returns) and averages
            # gains across tied y_score values, distorting the score when
            # several retrieved chunks share the same (zero) relevance.
            dcg = _dcg(rel_scores[:k])
            # The ideal DCG ranks the same golden set the numerator credits above,
            # and that set counts each distinct chunk once. A chunk annotated twice
            # would otherwise sit in the denominator twice, capping a retriever that
            # ranks it first below 1.0. Keep the first annotation's score, the one
            # the numerator reads through golden_chunks.index().
            distinct_golden_scores: dict[str, float] = {}
            for chunk, score in zip(golden_chunks, golden_scores):
                distinct_golden_scores.setdefault(chunk, score)
            ideal_dcg = _dcg(
                sorted(distinct_golden_scores.values(), reverse=True)[:k]
            )
            # ideal_dcg of 0 means the golden set annotates nothing relevant,
            # so nDCG has no denominator. Undefined, not a measured zero.
            return dcg / ideal_dcg if ideal_dcg > 0 else np.nan
        else:
            return np.nan

    def precision_at_k(
        self,
        query: str,
        retrieved_context_chunks: list[str],
        relevance_scores: Sequence[float] | None = None,
        k: int | None = None,
        conversation_id: str | None = None,
    ) -> float:
        """
        Compute Precision@k for a given query and retrieved context chunks, considering tie handling.

        Args:
            query (str): The input query string.
            retrieved_context_chunks (List[str]): List of retrieved context chunks.
            relevance_scores (Optional[List[float]]): Relevance scores for each retrieved chunk.
            k (Optional[int]): Rank position up to which to compute Precision. If None, compute for all retrieved chunks.
            conversation_id (Optional[str]): Score only ground truth from
                this conversation. If None, use the instance
                conversation_id, or all matching rows when no ID is set.

        Returns:
            float: Computed Precision@k score.

        Raises:
            ValueError: If supplied relevance scores and chunks differ in
                length, or if `k` is given and is below 1.
        """
        _validate_relevance_scores(retrieved_context_chunks, relevance_scores)
        _validate_k(k)
        ground_truth_context_chunks = (
            self._find_golden_context_chunks_and_scores(
                query, conversation_id=conversation_id
            )
        )
        if ground_truth_context_chunks:
            k = k or len(retrieved_context_chunks)

            # Extract the relevant ground truth chunks
            golden_chunks = _relevant_golden_chunks(ground_truth_context_chunks)

            # Sort retrieved chunks by relevance scores if scores are provided
            if _has_scores(relevance_scores):
                # Get the top-k threshold score (with tie handling)
                sorted_scores = sorted(relevance_scores, reverse=True)
                kth_score = sorted_scores[min(k - 1, len(sorted_scores) - 1)]

                # Include all indices with scores >= kth score
                top_k_indices = [
                    i
                    for i, score in enumerate(relevance_scores)
                    if score >= kth_score
                ]
                retrieved_top_k = [
                    retrieved_context_chunks[i] for i in top_k_indices
                ]
            else:
                # If no relevance scores, use the top-k retrieved chunks as they are
                retrieved_top_k = retrieved_context_chunks[:k]

            # Calculate precision at k with tie handling
            relevant_retrieved = len([
                chunk for chunk in retrieved_top_k if chunk in golden_chunks
            ])
            return (
                relevant_retrieved / len(retrieved_top_k)
                if len(retrieved_top_k) > 0
                # Nothing retrieved, so precision has no denominator.
                else np.nan
            )
        else:
            return np.nan

    def recall_at_k(
        self,
        query: str,
        retrieved_context_chunks: list[str],
        relevance_scores: Sequence[float] | None = None,
        k: int | None = None,
        conversation_id: str | None = None,
    ) -> float:
        """
        Compute Recall@k for a given query and retrieved context chunks, considering tie handling.

        Args:
            query (str): The input query string.
            retrieved_context_chunks (List[str]): List of retrieved context chunks.
            relevance_scores (Optional[List[float]]): Relevance scores for each retrieved chunk.
            k (Optional[int]): Rank position up to which to compute Recall. If None, compute for all retrieved chunks.
            conversation_id (Optional[str]): Score only ground truth from
                this conversation. If None, use the instance
                conversation_id, or all matching rows when no ID is set.

        Returns:
            float: Computed Recall@k score.

        Raises:
            ValueError: If supplied relevance scores and chunks differ in
                length, or if `k` is given and is below 1.
        """
        _validate_relevance_scores(retrieved_context_chunks, relevance_scores)
        _validate_k(k)
        ground_truth_context_chunks = (
            self._find_golden_context_chunks_and_scores(
                query, conversation_id=conversation_id
            )
        )
        if ground_truth_context_chunks:
            k = k or len(retrieved_context_chunks)

            # Extract the relevant ground truth chunks
            golden_chunks = _relevant_golden_chunks(ground_truth_context_chunks)

            # Sort retrieved chunks by relevance scores if scores are provided
            if _has_scores(relevance_scores):
                # Get the top-k threshold score (with tie handling)
                sorted_scores = sorted(relevance_scores, reverse=True)
                kth_score = sorted_scores[min(k - 1, len(sorted_scores) - 1)]

                # Include all indices with scores >= kth score
                top_k_indices = [
                    i
                    for i, score in enumerate(relevance_scores)
                    if score >= kth_score
                ]
                retrieved_top_k = [
                    retrieved_context_chunks[i] for i in top_k_indices
                ]
            else:
                # If no relevance scores, use the top-k retrieved chunks as they are
                retrieved_top_k = retrieved_context_chunks[:k]

            # Count unique golden chunks that were retrieved. Counting
            # occurrences instead would let a retriever that returns the same
            # relevant chunk more than once exceed the number of golden
            # chunks, yielding recall > 1.
            relevant_retrieved = len(golden_chunks & set(retrieved_top_k))
            return (
                relevant_retrieved / len(golden_chunks)
                if len(golden_chunks) > 0
                # No relevant chunks exist, so recall has no denominator.
                else np.nan
            )
        else:
            return np.nan

    def mrr(
        self,
        query: str,
        retrieved_context_chunks: list[str],
        relevance_scores: Sequence[float] | None = None,
        conversation_id: str | None = None,
    ) -> float:
        """
        Compute Mean Reciprocal Rank (MRR) for a given query and retrieved context chunks.

        Args:
            query (str): The input query string.
            retrieved_context_chunks (List[str]): List of retrieved context chunks.
            relevance_scores: Optional relevance score for each retrieved chunk.
            conversation_id (Optional[str]): Score only ground truth from
                this conversation. If None, use the instance
                conversation_id, or all matching rows when no ID is set.

        Returns:
            float: Computed MRR score.

        Raises:
            ValueError: If supplied relevance scores and chunks differ in length.
        """
        _validate_relevance_scores(retrieved_context_chunks, relevance_scores)
        ground_truth_context_chunks = (
            self._find_golden_context_chunks_and_scores(
                query, conversation_id=conversation_id
            )
        )
        if ground_truth_context_chunks:
            # Extract the relevant ground truth chunks
            golden_chunks = _relevant_golden_chunks(ground_truth_context_chunks)

            # Sort the retrieved chunks by relevance scores if provided
            if _has_scores(relevance_scores):
                retrieved_with_scores = list(
                    zip(retrieved_context_chunks, relevance_scores)
                )
                # Sort in descending order of relevance score
                retrieved_with_scores.sort(key=lambda x: x[1], reverse=True)
                retrieved_context_chunks = [
                    chunk for chunk, _ in retrieved_with_scores
                ]

            # Find the rank of the first relevant item in the sorted list
            # No relevant chunks at all means there was nothing to rank, which
            # is undefined. Retrieving none of several that DO exist is a real 0.
            if not golden_chunks:
                return np.nan

            for i, chunk in enumerate(retrieved_context_chunks):
                if chunk in golden_chunks:
                    return 1 / (
                        i + 1
                    )  # MRR is the reciprocal of the rank (1-based index)

            return 0.0  # No relevant item found
        else:
            return np.nan

    def ir_hit_rate(
        self,
        query: str,
        retrieved_context_chunks: list[str],
        k: int | None = None,
        conversation_id: str | None = None,
    ) -> float:
        """
        Compute IR Hit Rate (Hit Rate@k) for a given query and retrieved context chunks.

        Args:
            query (str): The input query string.
            retrieved_context_chunks (List[str]): List of retrieved context chunks.
            k (Optional[int]): Rank position up to which to compute Hit Rate. If None, compute for all retrieved chunks.
            conversation_id (Optional[str]): Score only ground truth from
                this conversation. If None, use the instance
                conversation_id, or all matching rows when no ID is set.

        Returns:
            float: Computed Hit Rate@k score.

        Raises:
            ValueError: If `k` is given and is below 1.
        """
        _validate_k(k)
        ground_truth_context_chunks = (
            self._find_golden_context_chunks_and_scores(
                query, conversation_id=conversation_id
            )
        )
        if ground_truth_context_chunks:
            k = k or len(retrieved_context_chunks)

            # Extract the relevant ground truth chunks
            golden_chunks = _relevant_golden_chunks(ground_truth_context_chunks)

            # Calculate hit rate at k (1 if at least one relevant item is retrieved, 0 otherwise)
            # Same split as mrr: an empty golden set is undefined, a miss is 0.
            if not golden_chunks:
                return np.nan
            return (
                1.0
                if any(
                    chunk in golden_chunks
                    for chunk in retrieved_context_chunks[:k]
                )
                else 0.0
            )
        else:
            return np.nan

    def absolute_error(
        self, prompt: str, response: str, score: float
    ) -> tuple[float, dict[str, float]]:
        """
        Method to look up the numeric expected score from a golden set and take the difference.

        Primarily used for evaluation of model generated feedback against human feedback

        Example:
            ```python
            from trulens.core import Metric, Selector
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.bedrock import Bedrock

            golden_set = [
            {"query": "How many stomachs does a cow have?", "expected_response": "Cows' diet relies primarily on grazing.", "expected_score": 0.4},
            {"query": "Name some top dental floss brands", "expected_response": "I don't know", "expected_score": 0.8}
            ]

            bedrock = Bedrock(
                model_id="amazon.nova-lite-v1:0", region_name="us-east-1"
            )
            ground_truth_collection = GroundTruthAgreement(golden_set, provider=bedrock)

            f_groundtruth = Metric(
                implementation=ground_truth_collection.absolute_error,
                name="Absolute Error",
                selectors={
                    "prompt": Selector.select_record_input(),
                    "response": Selector.select_record_output(),
                },
            )
            ```

        """

        expected_score = self._find_score(prompt, response)
        if expected_score is not None:
            ret = abs(float(score) - float(expected_score))
            expected_score = f"{expected_score:.2f}".rstrip("0").rstrip(".")
        else:
            ret = np.nan
        return ret, {"expected score": expected_score}

    def bert_score(
        self, prompt: str, response: str
    ) -> float | tuple[float, dict[str, str]]:
        """
        Uses BERT Score. A function that that measures
        similarity to ground truth using bert embeddings.

        Example:
            ```python
            from trulens.core import Metric, Selector
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.openai import OpenAI
            golden_set = [
                {"query": "who invented the lightbulb?", "expected_response": "Thomas Edison"},
                {"query": "¿quien invento la bombilla?", "expected_response": "Thomas Edison"}
            ]
            ground_truth_collection = GroundTruthAgreement(golden_set, provider=OpenAI())

            feedback = Metric(
                implementation=ground_truth_collection.bert_score,
                name="BERT Score",
                selectors={
                    "prompt": Selector.select_record_input(),
                    "response": Selector.select_record_output(),
                },
            )
            ```


        Args:
            prompt (str): A text prompt to an agent.
            response (str): The agent's response to the prompt.

        Returns:
            float: A value between 0 and 1. 0 being "not in agreement" and 1
                being "in agreement".
            dict: with key 'ground_truth_response'
        """
        if self.bert_scorer is None:
            with import_utils.OptionalImports(messages=_BERT_SCORE_MESSAGES):
                from bert_score import BERTScorer

            self.bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True)
        ground_truth_response = self._find_response(prompt)
        if ground_truth_response:
            bert_score = self.bert_scorer.score(
                [response], [ground_truth_response]
            )
            ret = (
                bert_score[0].item(),
                {"ground_truth_response": ground_truth_response},
            )
        else:
            ret = np.nan

        return ret

    # TODEP
    def bleu(
        self, prompt: str, response: str
    ) -> float | tuple[float, dict[str, str]]:
        """Uses BLEU Score. A function that that measures similarity to ground
        truth using token overlap.

        Example:
            ```python
            from trulens.core import Metric, Selector
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.openai import OpenAI
            golden_set = [
                {"query": "who invented the lightbulb?", "expected_response": "Thomas Edison"},
                {"query": "¿quien invento la bombilla?", "expected_response": "Thomas Edison"}
            ]
            ground_truth_collection = GroundTruthAgreement(golden_set, provider=OpenAI())

            feedback = Metric(
                implementation=ground_truth_collection.bleu,
                name="BLEU",
                selectors={
                    "prompt": Selector.select_record_input(),
                    "response": Selector.select_record_output(),
                },
            )
            ```

        Args:
            prompt: A text prompt to an agent.

            response: The agent's response to the prompt.

        Returns:
            float: A value between 0 and 1. 0 being "not in agreement" and 1
                being "in agreement".

            dict: with key 'ground_truth_response'
        """
        bleu = evaluate.load("bleu")
        ground_truth_response = self._find_response(prompt)
        if ground_truth_response:
            bleu_score = bleu.compute(
                predictions=[response], references=[ground_truth_response]
            )
            ret = (
                bleu_score["bleu"],
                {"ground_truth_response": ground_truth_response},
            )
        else:
            ret = np.nan

        return ret

    # TODEP
    def rouge(
        self, prompt: str, response: str
    ) -> float | tuple[float, dict[str, str]]:
        """
        Uses BLEU Score. A function that that measures
        similarity to ground truth using token overlap.

        Args:
            prompt (str): A text prompt to an agent.
            response (str): The agent's response to the prompt.

        Returns:
            - float: A value between 0 and 1. 0 being "not in agreement" and 1
                being "in agreement".
            - dict: with key 'ground_truth_response'
        """
        rouge = evaluate.load("rouge")
        ground_truth_response = self._find_response(prompt)
        if ground_truth_response:
            rouge_score = rouge.compute(
                predictions=[response], references=[ground_truth_response]
            )
            ret = (
                rouge_score["rouge1"],
                {"ground_truth_response": ground_truth_response},
            )
        else:
            ret = np.nan

        return ret

    @property
    def mae(self):
        raise NotImplementedError("`mae` has moved to `GroundTruthAggregator`")

    def _find_expected_memories(self, query: str) -> list[str] | None:
        """Find expected memory texts for a given query.

        If conversation_id is set on this instance, only returns entries
        whose conversation_id matches.
        """
        if self.ground_truth_imp is not None:
            result = self.ground_truth_imp(query)
            if (
                isinstance(result, list)
                and result
                and isinstance(result[0], str)
            ):
                return result
            return None

        for qr in self.ground_truth:
            if qr.get("query") == query:
                if (
                    self.conversation_id is not None
                    and qr.get("conversation_id") != self.conversation_id
                ):
                    continue
                if "expected_memories" in qr:
                    return qr["expected_memories"]
        return None

    def memory_recall(
        self,
        query: str,
        retrieved_memories: list[str],
        similarity_threshold: float = 1.0,
    ) -> float:
        """Compute recall of expected memories against retrieved memories.

        Evaluates how well a memory system retrieves relevant memories by
        comparing retrieved memory texts against ground truth expected
        memories. Unlike context retrieval metrics (precision_at_k,
        recall_at_k) which evaluate RAG chunk retrieval, this metric
        evaluates agent memory store recall — whether the right stored
        memories surface when needed.

        Example:
            ```python
            from trulens.core import Metric, Selector
            from trulens.feedback import GroundTruthAgreement
            from trulens.providers.openai import OpenAI

            golden_set = [
                {
                    "query": "What are the user's preferences?",
                    "expected_memories": [
                        "User prefers dark mode",
                        "User likes Python",
                    ],
                    "conversation_id": "conv_123",
                }
            ]

            gta = GroundTruthAgreement(
                golden_set,
                provider=OpenAI(),
                conversation_id="conv_123",
            )

            feedback = Metric(
                implementation=gta.memory_recall,
                name="Memory Recall",
                selectors={
                    "query": Selector.select_record_input(),
                    "retrieved_memories": Selector.select_record_output(),
                },
            )
            ```

        Args:
            query: The query string used to retrieve memories.
            retrieved_memories: List of memory texts returned by the
                memory store.
            similarity_threshold: Threshold for text matching (0.0-1.0).
                Default 1.0 = exact match. Values < 1.0 enable fuzzy
                matching using SequenceMatcher ratio.

        Returns:
            float: Recall score between 0.0 and 1.0, or np.nan if no
                ground truth found for the given query.
        """
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError(
                f"similarity_threshold must be in (0.0, 1.0], "
                f"got {similarity_threshold}"
            )
        expected = self._find_expected_memories(query)
        if expected is None:
            return np.nan
        # An empty expected set means there was nothing to find, which is
        # not the same event as retrieving nothing relevant.
        if not expected:
            return np.nan
        if retrieved_memories is None:
            raise TypeError("retrieved_memories must be a list, not None")
        if not retrieved_memories:
            return 0.0

        # Deduplicate expected memories to avoid double-counting
        unique_expected = list(dict.fromkeys(expected))
        matched = 0
        for exp_mem in unique_expected:
            for ret_mem in retrieved_memories:
                if self._is_similar(exp_mem, ret_mem, similarity_threshold):
                    matched += 1
                    break

        return matched / len(unique_expected)

    def memory_mrr(
        self,
        query: str,
        retrieved_memories: list[str],
        similarity_threshold: float = 1.0,
    ) -> float:
        """Compute Mean Reciprocal Rank for memory retrieval.

        Returns the reciprocal rank of the first relevant memory found
        in the retrieved results. This is useful for evaluating ranking
        quality — whether relevant memories appear early in results.

        Args:
            query: The query string used to retrieve memories.
            retrieved_memories: List of memory texts returned by the
                memory store.
            similarity_threshold: Threshold for text matching (0.0-1.0).
                Default 1.0 = exact match.

        Returns:
            float: MRR score between 0.0 and 1.0, or np.nan if no
                ground truth found for the given query.
        """
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError(
                f"similarity_threshold must be in (0.0, 1.0], "
                f"got {similarity_threshold}"
            )
        expected = self._find_expected_memories(query)
        if expected is None:
            return np.nan
        # An empty expected set means there was nothing to find, which is
        # not the same event as retrieving nothing relevant.
        if not expected:
            return np.nan
        if retrieved_memories is None:
            raise TypeError("retrieved_memories must be a list, not None")
        if not retrieved_memories:
            return 0.0

        expected_set = set(expected)
        for i, ret_mem in enumerate(retrieved_memories):
            for exp_mem in expected_set:
                if self._is_similar(ret_mem, exp_mem, similarity_threshold):
                    return 1.0 / (i + 1)

        return 0.0

    @staticmethod
    def _is_similar(text1: str, text2: str, threshold: float = 1.0) -> bool:
        """Check if two texts are similar above a threshold.

        Args:
            text1: First text.
            text2: Second text.
            threshold: Similarity threshold (0.0-1.0).
                1.0 = exact match, lower values allow fuzzy matching.

        Returns:
            bool: True if texts are similar enough.
        """
        if threshold >= 1.0:
            return text1 == text2
        from difflib import SequenceMatcher

        return SequenceMatcher(None, text1, text2).ratio() >= threshold


class GroundTruthAggregator(
    pyschema_utils.WithClassInfo, serial_utils.SerialModel
):
    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(
        arbitrary_types_allowed=True, extra="allow"
    )
    """Aggregate benchmarking metrics for ground-truth-based evaluation on feedback functions."""

    true_labels: list[
        int | float
    ]  # ground truth labels in [0, 1, 0, ...] format
    custom_agg_funcs: dict[str, Callable] = pydantic.Field(default_factory=dict)

    k: int | None = (
        None  # top k results to consider in NDCG@k, precision@k, recall@k, etc
    )

    n_bins: int = 5  # number of bins for ECE

    def __init__(self, true_labels: list[int], k: int | None = None, **kwargs):
        # TODO: automatically load from IR / benchmarking datasets or just set the DB url for smaller serialization overhead?
        super().__init__(
            true_labels=true_labels, k=k, custom_agg_funcs={}, **kwargs
        )

    def register_custom_agg_func(
        self,
        name: str,
        func: Callable[[list[float], "GroundTruthAggregator"], float],
    ) -> None:
        """Register a custom aggregation function."""
        self.custom_agg_funcs[name] = func

        setattr(self, name, lambda scores: func(scores, self))

    def _check_length(self, scores: list) -> None:
        """Refuse a score list that does not line up with the labels.

        recall and precision walk the two lists with zip, which stops at the
        shorter one. A score list that lost a row somewhere upstream is then
        scored against the wrong labels for every row after the gap, and the
        result is an ordinary-looking number. brier_score, ece and
        cohens_kappa already refuse this; this makes the classification
        metrics do the same.
        """
        if len(scores) != len(self.true_labels):
            raise ValueError(
                "The length of true_labels and scores must be the same; "
                f"got {len(self.true_labels)} labels and {len(scores)} scores."
            )

    def auc(self, scores: list[float]) -> float:
        """
        Calculate the area under the ROC curve. Can be used for meta-evaluation.

        Args:
            scores (List[float]): scores returned by feedback function

        Returns:
            float: Area under the ROC curve
        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        return roc_auc_score(self.true_labels, scores)

    def kendall_tau(self, scores: list[float] | list[list]) -> float:
        """
        Calculate Kendall's tau. Can be used for meta-evaluation.
        Kendall’s tau is a measure of the correspondence between two rankings. Values close to 1 indicate strong agreement, values close to -1 indicate strong disagreement. This is the tau-b version of Kendall’s tau which accounts for ties.

        Args:
            scores (List[float]): scores returned by feedback function

        Returns:
            float: Kendall's tau
        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        tau = stats.kendalltau(scores, self.true_labels).statistic
        # The two-sided p-value for a hypothesis test whose null hypothesis is an absence of association, tau = 0.
        # TODO: p_value is unused here
        return tau

    def spearman_correlation(self, scores: list[float] | list[list]) -> float:
        """
        Calculate the Spearman correlation. Can be used for meta-evaluation.
        The Spearman correlation coefficient is a nonparametric measure of rank correlation (statistical dependence between the rankings of two variables).

        Args:
            scores (List[float]): scores returned by feedback function

        Returns:
            float: Spearman correlation

        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        x = np.array(scores)
        y = np.array(self.true_labels)

        return stats.spearmanr(x, y).statistic

    def pearson_correlation(self, scores: list[float] | list[list]) -> float:
        """
        Calculate the Pearson correlation. Can be used for meta-evaluation.
        The Pearson correlation coefficient is a measure of the linear relationship between two variables.

        Args:
            scores (List[float]): scores returned by feedback function

        Returns:
            float: Pearson correlation

        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        x = np.array(scores)
        y = np.array(self.true_labels)

        return stats.pearsonr(x, y)[0]

    def matthews_correlation(
        self, scores: list[float] | list[list], threshold: float = 0.5
    ) -> float:
        """
        Calculate the Matthews correlation coefficient. Can be used for meta-evaluation.
        The Matthews correlation coefficient is used in machine learning as a measure of the quality of binary and multiclass classifications.

        Args:
            scores (List[float]): scores returned by feedback function
            threshold (float): scores or labels with a non-integer value,
                which `matthews_corrcoef` rejects as continuous, are binarized
                at this threshold. Integer-valued scores and labels (binary or
                multiclass, int or float) are used as they are.

        Returns:
            float: Matthews correlation coefficient

        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        self._check_length(scores)
        # only binarize what sklearn would reject as continuous, so that
        # integer-valued (e.g. multiclass) inputs give the same result as before
        if type_of_target(scores) == "continuous":
            scores = [1 if score >= threshold else 0 for score in scores]
        # binarize into a local list so that self.true_labels is not mutated
        true_labels = self.true_labels
        if type_of_target(true_labels) == "continuous":
            true_labels = [
                1 if label >= threshold else 0 for label in true_labels
            ]
        x = np.array(scores)
        y = np.array(true_labels)

        return matthews_corrcoef(y, x)

    def cohens_kappa(
        self, scores: list[float] | list[list], threshold=0.5
    ) -> float:
        """
        Computes Cohen's Kappa score between true labels and predicted scores.

        Parameters:
        - true_labels (list): A list of true labels.
        - scores (list): A list of predicted labels or scores.

        Returns:
        - float: Cohen's Kappa score.
        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]

        if len(self.true_labels) != len(scores):
            raise ValueError(
                "The length of true_labels and scores must be the same."
            )
        #  convert to categorical if necessary
        if any(isinstance(score, float) for score in scores):
            # threshold at 0.5 for binary classification
            scores = [1 if score >= threshold else 0 for score in scores]

        # convert to categorical if necessary; binarize into a local list so
        # that self.true_labels is not mutated — mutating it here would
        # silently corrupt every other metric computed afterwards (e.g. mae,
        # brier_score) and make subsequent calls with a different threshold
        # no-ops since the labels would already be ints.
        true_labels = self.true_labels
        if any(isinstance(label, float) for label in true_labels):
            true_labels = [
                1 if label >= threshold else 0 for label in true_labels
            ]

        kappa = cohen_kappa_score(true_labels, scores)
        return kappa

    def recall(self, scores: list[float] | list[list], threshold=0.5):
        """
        Calculates recall given true labels and model-generated scores.

        Parameters:
        - scores (list of float): A list of model-generated scores (0 to 1.0).
        - threshold (float): The threshold to convert scores to binary predictions. Default is 0.5.

        Returns:
        - float: The recall score.
        """

        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        self._check_length(scores)

        # Convert scores to binary predictions based on the threshold
        predictions = [1 if score >= threshold else 0 for score in scores]

        # Calculate true positives and false negatives
        true_positives = sum(
            1
            for true, pred in zip(self.true_labels, predictions)
            if true == 1 and pred == 1
        )
        false_negatives = sum(
            1
            for true, pred in zip(self.true_labels, predictions)
            if true == 1 and pred == 0
        )

        # Handle the case where there are no actual positives to avoid division by zero
        # Undefined: the ground truth holds no positives, so there was nothing to recall.
        # Same reasoning as brier_score below: 0.0 here is indistinguishable
        # from a measured zero once these are averaged across a run.
        if true_positives + false_negatives == 0:
            return np.nan

        # Calculate recall
        recall = true_positives / (true_positives + false_negatives)
        return recall

    def precision(self, scores: list[float] | list[list], threshold=0.5):
        """
        Calculates precision given true labels and model-generated scores.

        Parameters:
        - scores (list of float): A list of model-generated scores (0 to 1.0).
        - threshold (float): The threshold to convert scores to binary predictions. Default is 0.5.

        Returns:
        - float: The precision score.
        """
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        self._check_length(scores)

        # Convert scores to binary predictions based on the threshold
        predictions = [1 if score >= threshold else 0 for score in scores]

        # Calculate true positives and false positives
        true_positives = sum(
            1
            for true, pred in zip(self.true_labels, predictions)
            if true == 1 and pred == 1
        )
        false_positives = sum(
            1
            for true, pred in zip(self.true_labels, predictions)
            if true == 0 and pred == 1
        )

        # Handle the case where there are no predicted positives to avoid division by zero
        # Undefined: nothing was predicted positive, so there is nothing to be right about.
        # Same reasoning as brier_score below: 0.0 here is indistinguishable
        # from a measured zero once these are averaged across a run.
        if true_positives + false_positives == 0:
            return np.nan

        # Calculate precision
        precision = true_positives / (true_positives + false_positives)
        return precision

    def f1_score(self, scores: list[float] | list[list], threshold=0.5):
        """
        Calculates the F1 score given true labels and model-generated scores.

        Parameters:
        - scores (list of float): A list of model-generated scores (0 to 1.0).
        - threshold (float): The threshold to convert scores to binary predictions. Default is 0.5.

        Returns:
        - float: The F1 score.
        """
        # Calculate precision and recall
        precision = self.precision(scores, threshold)
        recall = self.recall(scores, threshold)

        # Handle the case where both precision and recall are zero to avoid division by zero
        if precision + recall == 0:
            return 0.0  # or handle as needed (e.g., return None, raise an exception)

        # Calculate F1 score
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    def brier_score(self, scores: list[float] | list[list]) -> float:
        """
        assess both calibration and sharpness of the probability estimates
        Args:
            scores (List[float]): relevance scores returned by feedback function
        Returns:
            float: Brier score
        """
        # Brier score is mathematically undefined for empty inputs (division by zero).
        # Return np.nan to accurately represent this undefined state rather than 0.0
        # which would falsely suggest "perfect calibration" with no predictions.
        if not scores:
            return np.nan

        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
        assert len(scores) == len(self.true_labels)

        brier_score = 0

        for score, truth in zip(scores, self.true_labels):
            brier_score += (score - truth) ** 2

        return brier_score / len(scores)

    def ece(self, score_confidence_pairs: list[tuple[float]]) -> float:
        """
        Calculate the expected calibration error. Can be used for meta-evaluation.

        Args:
            score_confidence_pairs (List[Tuple[float]]): list of tuples of relevance scores and confidences returned by feedback function

        Returns:
            float: Expected calibration error
        """

        assert len(score_confidence_pairs) == len(self.true_labels)
        scores, confidences = zip(*score_confidence_pairs)

        # uniform binning approach with M number of bins
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        # get predictions from relevance scores
        relevance_scores = np.array(scores)
        confidences = np.array(confidences)
        true_labels = np.array(self.true_labels)
        predicted_labels = (relevance_scores >= 0.5).astype(int)

        # get a boolean list of correct/false predictions
        accuracies = predicted_labels == true_labels

        ece = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # determine if sample is in bin m (between bin lower & upper)
            in_bin = np.logical_and(
                confidences > bin_lower, confidences <= bin_upper
            )
            # calculate the empirical probability of a sample falling into bin m: (|Bm|/n)
            prob_in_bin = in_bin.mean()

            if prob_in_bin > 0:
                # get the accuracy of bin m: acc(Bm)
                accuracy_in_bin = accuracies[in_bin].mean()
                # get the average confidence of bin m: conf(Bm)
                avg_confidence_in_bin = confidences[in_bin].mean()
                # calculate |acc(Bm) - conf(Bm)| * (|Bm|/n) for bin m and add to the total ECE
                ece += (
                    np.abs(avg_confidence_in_bin - accuracy_in_bin)
                    * prob_in_bin
                )
        return round(ece, 4)

    def mae(self, scores: list[float] | list[list]) -> float:
        """
        Calculate the mean absolute error. Can be used for meta-evaluation.

        Args:
            scores (List[float]): scores returned by feedback function

        Returns:
            float: Mean absolute error
        """

        # TODO: refactor this, this is to deal with COT type of response from feedback functions
        if isinstance(scores[0], list):
            scores = [score for score, _ in scores]
            print(f"flatten scores: {scores}")

        return np.mean(np.abs(np.array(scores) - np.array(self.true_labels)))

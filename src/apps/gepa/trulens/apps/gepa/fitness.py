"""GEPA fitness function adapter for TruLens feedback functions.

GEPA (Genetic/Evolutionary Prompt Adaptation) optimizes prompts using
evolutionary algorithms. A *fitness function* is any callable that scores a
candidate prompt as a float in [0, 1].

This module provides:

- :class:`TruGEPA` — wraps any TruLens feedback callable into the GEPA
  fitness-function interface and optionally logs each evaluation as a
  TruLens record for dashboard visibility when both ``app_name`` and
  ``app_version`` are supplied.
- :func:`run_evolution` — a simple (μ+λ) evolutionary loop that uses a
  fitness function to iteratively improve a base prompt.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)


class TruGEPA:
    """Adapts a TruLens feedback callable as a GEPA-compatible fitness function.

    A GEPA fitness function is any callable ``(prompt: str, **kwargs) -> float``.
    ``TruGEPA`` forwards each call to a TruLens feedback function implementation
    and, when both *app_name* and *app_version* are supplied, logs every
    evaluation as a TruLens record so the full optimization trajectory is
    visible in the TruLens dashboard.

    Logging behaviour:

    - **Both** ``app_name`` and ``app_version`` supplied → a recorder is
      created eagerly and every evaluation is logged, with the prompt as the
      record input and the score as its output. With OTEL tracing enabled
      (the default) the recorder is a ``TruApp`` and each evaluation is traced
      as one record; with ``TRULENS_OTEL_TRACING=0`` it is a ``TruVirtual``
      recorder. A ``TruSession`` must be active at construction time.
    - **Neither** supplied → logging is disabled; evaluations run silently.
    - **Only one** supplied → raises ``ValueError`` immediately.

    Args:
        feedback_fn: A TruLens feedback function implementation — any callable
            that accepts text keyword arguments and returns a ``float`` or a
            ``(float, dict)`` tuple (the standard TruLens return format).
        optimize_key: The keyword argument name in *feedback_fn* that receives
            the evolving candidate prompt string. Defaults to ``"prompt"``.
        feedback_args: All other keyword arguments forwarded unchanged to
            *feedback_fn* on every call (e.g. ``{"context": "..."}`` for
            ``context_relevance``, or ``{"source": "..."}`` for
            ``groundedness``).
        app_name: Name of the virtual app used for TruLens logging. Must be
            supplied together with ``app_version``; omit both to disable logging.
        app_version: Version string of the virtual app. Must be supplied
            together with ``app_name``; omit both to disable logging.
    """

    def __init__(
        self,
        feedback_fn: Callable,
        *,
        optimize_key: str = "prompt",
        feedback_args: Optional[dict] = None,
        app_name: Optional[str] = None,
        app_version: Optional[str] = None,
    ) -> None:
        if (app_name is None) != (app_version is None):
            raise ValueError(
                "For logging to be enabled, you must supply both app_name and "
                "app_version; to disable logging, supply neither."
            )

        self._feedback_fn = feedback_fn
        self._optimize_key = optimize_key
        self._feedback_args = feedback_args or {}
        self._recorder: Optional[Any] = None
        self._is_otel_recorder = False

        if app_name is not None and app_version is not None:
            from trulens.core.otel import utils as otel_utils

            if otel_utils.is_otel_tracing_enabled():
                from trulens.apps import app as app_module

                target = _FitnessTarget(self._score)
                self._recorder = app_module.TruApp(
                    target,
                    app_name=app_name,
                    app_version=app_version,
                    main_method=target.evaluate,
                )
                self._is_otel_recorder = True
            else:
                from trulens.apps import virtual as virtual_app

                self._recorder = virtual_app.TruVirtual(
                    app_name=app_name, app_version=app_version
                )

    def __call__(self, prompt: str, **kwargs: Any) -> float:
        """Evaluate *prompt* and return a fitness score.

        Args:
            prompt: The prompt string to evaluate.
            **kwargs: Additional keyword arguments forwarded to the underlying
                feedback function.

        Returns:
            Float fitness score, typically in [0, 1].
        """
        if self._is_otel_recorder:
            # Each call gets its own recording context, unlike `with recorder:`,
            # so concurrent evaluations from several threads are safe.
            return self._recorder.instrumented_invoke_main_method(
                run_name="",
                input_id="",
                main_method_args=(prompt,),
                main_method_kwargs=kwargs,
            )

        score = self._score(prompt, **kwargs)

        if self._recorder is not None:
            self._log_record(prompt=prompt, score=score)

        return score

    def _score(self, prompt: str, **kwargs: Any) -> float:
        """Run the feedback function on *prompt* and return a float score."""
        call_kwargs: dict = {
            self._optimize_key: prompt,
            **self._feedback_args,
            **kwargs,
        }
        result = self._feedback_fn(**call_kwargs)

        # TruLens feedback functions may return (score, metadata) tuples.
        return float(result[0]) if isinstance(result, tuple) else float(result)

    def _log_record(self, prompt: str, score: float) -> None:
        """Log an evaluation as a TruLens virtual record."""
        try:
            from trulens.apps.virtual import VirtualRecord
            from trulens.core import Select

            call_selector = Select.RecordCalls.fitness_fn.evaluate
            record = VirtualRecord(
                main_input=prompt,
                main_output=str(score),
                calls={
                    call_selector: {
                        "args": [prompt],
                        "rets": score,
                    }
                },
            )
            self._recorder.add_record(record)
        except Exception as exc:
            logger.warning("Failed to log GEPA evaluation to TruLens: %s", exc)


class _FitnessTarget:
    """App wrapped by ``TruApp`` so each evaluation is traced as a record."""

    def __init__(self, score_fn: Callable[..., float]) -> None:
        self._score_fn = score_fn

    def evaluate(self, prompt: str, **kwargs: Any) -> float:
        """Score *prompt* with the wrapped scoring function.

        Args:
            prompt: The prompt string to evaluate.
            **kwargs: Additional keyword arguments forwarded to the scoring
                function.

        Returns:
            Float fitness score.
        """
        return self._score_fn(prompt, **kwargs)


def run_evolution(
    base_prompt: str,
    fitness_fn: Callable[[str], float],
    mutate_fn: Callable[[str], str],
    *,
    n_generations: int = 10,
    population_size: int = 5,
    top_k: int = 2,
    seed: Optional[int] = None,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """Run a (μ+λ) evolutionary loop to optimize a prompt.

    At each generation:

    1. Score all candidates with *fitness_fn*.
    2. Keep the top-``top_k`` candidates (elitist selection).
    3. Fill the next population by mutating survivors at random.

    When *fitness_fn* is a :class:`TruGEPA`, every prompt evaluation is logged
    as a TruLens record, giving a generation-by-generation audit trail
    in the dashboard.

    Args:
        base_prompt: The starting prompt for the evolutionary search.
        fitness_fn: Any callable ``(prompt: str) -> float`` that scores a
            prompt. Use :class:`TruGEPA` to wrap a TruLens feedback function.
        mutate_fn: Callable that takes a prompt string and returns a mutated
            variant (e.g. rephrasing, adding instructions, changing tone).
        n_generations: Number of evolutionary generations to run.
        population_size: Number of candidate prompts evaluated per generation.
        top_k: Number of top-scoring candidates carried over to the next
            generation (elitist survivors).
        seed: Optional random seed for reproducibility.

    Returns:
        A three-tuple ``(best_prompt, best_score, history)`` where *history*
        is a list of ``(best_prompt_in_generation, best_score_in_generation)``
        pairs, one entry per generation.
    """
    if top_k >= population_size:
        raise ValueError(
            f"top_k ({top_k}) must be less than population_size ({population_size})"
        )

    if seed is not None:
        random.seed(seed)

    population: List[str] = [base_prompt] + [
        mutate_fn(base_prompt) for _ in range(population_size - 1)
    ]

    history: List[Tuple[str, float]] = []

    for generation in range(n_generations):
        scored: List[Tuple[str, float]] = [
            (prompt, fitness_fn(prompt)) for prompt in population
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        best_prompt, best_score = scored[0]
        history.append((best_prompt, best_score))
        logger.info(
            "Generation %d/%d — best score: %.4f",
            generation + 1,
            n_generations,
            best_score,
        )

        survivors = [p for p, _ in scored[:top_k]]
        population = list(survivors)
        while len(population) < population_size:
            parent = random.choice(survivors)
            population.append(mutate_fn(parent))

    best_prompt, best_score = max(history, key=lambda x: x[1])
    return best_prompt, best_score, history

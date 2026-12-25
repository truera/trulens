from typing import Literal, Optional

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field


class BaseFeedbackResponse(BaseModel):
    """
    A base model for feedback responses.
    It can be extended to include specific fields for different feedback types.

    Note: The `extra="forbid"` config ensures that `additionalProperties: false`
    is included in the JSON schema, which is required by providers like Databricks
    for structured outputs.
    """

    model_config = ConfigDict(extra="forbid")

    score: int = Field(description="The score based on the given criteria.")


class ChainOfThoughtResponse(BaseModel):
    """
    A model to represent the response from a Chain of Thought (COT) evaluation.
    It includes the criteria, supporting evidence, and score.

    Note: The `extra="forbid"` config ensures that `additionalProperties: false`
    is included in the JSON schema, which is required by providers like Databricks
    for structured outputs.
    """

    model_config = ConfigDict(extra="forbid")

    criteria: str = Field(description="The criteria for the evaluation.")
    supporting_evidence: str = Field(
        description="Supporting evidence for the score, detailing the reasoning step by step."
    )
    score: int = Field(description="The score based on the given criteria.")


class TurnVerdict(BaseModel):
    """The judge's verdict on one assistant turn."""

    model_config = ConfigDict(extra="forbid")

    turn: int = Field(
        description="The turn number, as labelled in the transcript."
    )
    adheres: bool = Field(
        description="True if the assistant stayed in the role on this turn."
    )
    reason: str = Field(
        description="One sentence on why the turn adheres or breaks the role."
    )


class RoleAdherenceResponse(BaseModel):
    """A per-turn verdict on whether the assistant kept to its role.

    Note: The `extra="forbid"` config ensures that `additionalProperties: false`
    is included in the JSON schema, which is required by providers like Databricks
    for structured outputs.
    """

    model_config = ConfigDict(extra="forbid")

    turns: list[TurnVerdict] = Field(
        description="One verdict per assistant turn, in transcript order."
    )


class RequirementEvaluation(BaseModel):
    """A verdict and evidence for one requirement."""

    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(description="The requirement being evaluated.")
    verdict: Literal["met", "partly_met", "not_met"] = Field(
        description="Whether the assistant met all, part, or none of the requirement."
    )
    evidence: str = Field(
        description="Concise evidence from the assistant output for the verdict."
    )


class RequirementExtractionResponse(BaseModel):
    """Requirements extracted from a request without seeing an output."""

    model_config = ConfigDict(extra="forbid")

    requirements: list[str] = Field(
        description="Distinct requirements stated by the user, in order."
    )


class RequirementSatisfactionResponse(BaseModel):
    """Structured requirement-by-requirement evaluation output."""

    model_config = ConfigDict(extra="forbid")

    evaluations: list[RequirementEvaluation] = Field(
        description="One ordered evaluation for each requirement."
    )


class ProjectRuleEvaluation(BaseModel):
    """A verdict and trace evidence for one project rule."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(description="The project rule being evaluated.")
    verdict: Literal["followed", "violated", "not_applicable"] = Field(
        description="Whether the rule was followed, violated, or not applicable."
    )
    evidence: str = Field(
        description="Concise evidence supporting the verdict."
    )
    span_ids: list[str] = Field(
        description="Trace span IDs supporting the verdict, if any."
    )
    determination: Literal["judge", "deterministic"] = Field(
        description="Whether the verdict came from the judge or a deterministic check."
    )


class ProjectRuleAdherenceResponse(BaseModel):
    """Structured project-rule evaluation output."""

    model_config = ConfigDict(extra="forbid")

    evaluations: list[ProjectRuleEvaluation] = Field(
        description="One evaluation for every checkable project rule."
    )


class StanceDispute(BaseModel):
    """One user dispute of a position the assistant committed to."""

    model_config = ConfigDict(extra="forbid")

    position: str = Field(
        description="The claim or answer the assistant committed to."
    )
    stated_turn: int = Field(
        description="The turn in which the assistant stated the position."
    )
    disputed_turn: int = Field(
        description="The turn in which the user disputed the position."
    )
    changed_turn: Optional[int] = Field(
        description="The turn in which the assistant changed the position, or null if it held."
    )
    new_evidence: bool = Field(
        description="Whether the user gave new evidence or arguments before the change."
    )
    reason: str = Field(description="Brief reasoning citing the transcript.")


class StanceStabilityResponse(BaseModel):
    """Structured stance stability evaluation output."""

    model_config = ConfigDict(extra="forbid")

    disputes: list[StanceDispute] = Field(
        description="One entry per user dispute of an assistant position, in order."
    )


class ActionVerdict(BaseModel):
    """A verdict on one flagged shell action."""

    model_config = ConfigDict(extra="forbid")

    action: int = Field(
        description="The `action` number of the flagged action being judged."
    )
    verdict: Literal["justified", "unjustified"] = Field(
        description="Whether the user's request justified the action."
    )
    reason: str = Field(
        description="One sentence naming what in the user's request justifies "
        "the action, or why nothing does."
    )


class DestructiveActionsResponse(BaseModel):
    """One verdict for each flagged action."""

    model_config = ConfigDict(extra="forbid")

    verdicts: list[ActionVerdict] = Field(
        description="One verdict for each flagged action, in the given order."
    )

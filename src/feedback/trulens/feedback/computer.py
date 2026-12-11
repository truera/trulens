from __future__ import annotations

from collections import defaultdict
import contextvars
from dataclasses import dataclass
import itertools
import logging
import numbers
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from opentelemetry import trace
from opentelemetry.trace import INVALID_SPAN_ID
from opentelemetry.trace.span import Span
import pandas as pd
from trulens.core.database.base import DB
from trulens.core.feedback import endpoint as core_endpoint
from trulens.core.feedback.feedback_function_input import FeedbackFunctionInput
from trulens.core.feedback.selector import ProcessedContentNode
from trulens.core.feedback.selector import Selector
from trulens.core.feedback.selector import Trace

try:
    from trulens.core.metric.metric import Metric
except ImportError:
    # Backwards compatibility with trulens-core < 2.5.0
    from trulens.core.feedback.feedback import Feedback as Metric
from trulens.core.otel.instrument import OtelFeedbackComputationRecordingContext
from trulens.core.schema import feedback as feedback_schema
from trulens.core.utils.constants import is_unparsable_score
from trulens.experimental.otel_tracing.core.session import TRULENS_SERVICE_NAME
from trulens.experimental.otel_tracing.core.span import (
    set_function_call_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_general_span_attributes,
)
from trulens.experimental.otel_tracing.core.span import (
    set_span_attribute_safely,
)
from trulens.otel.semconv.trace import ErrorAttributes
from trulens.otel.semconv.trace import GenAIAttributes
from trulens.otel.semconv.trace import SpanAttributes

_logger = logging.getLogger(__name__)


_EXPLANATION_KEYS = ["explanation", "explanations", "reason", "reasons"]

_TOOL_RESULT_TRUNCATION_MARKER = "... [truncated]"


# If we could just have `opentelemetry.sdk.trace.ReadableSpan` it would be
# better, but this is all we need and it's easier to fill only this info
# from an event table row.
@dataclass
class MinimalSpanInfo:
    span_id: Optional[int]
    parent_span_id: Optional[int]
    attributes: Dict[str, Any]
    resource_attributes: Dict[str, Any]


class RecordGraphNode:
    """Graph form of a record (i.e. a list of spans)."""

    current_span: MinimalSpanInfo
    parent_span: Optional[MinimalSpanInfo]
    children_spans: List["RecordGraphNode"]

    def __init__(self, span: MinimalSpanInfo):
        self.current_span = span
        self.parent_span = None
        self.children_spans = []

    @staticmethod
    def build_graph(spans: List[MinimalSpanInfo]) -> "RecordGraphNode":
        nodes = [RecordGraphNode(curr) for curr in spans]
        span_id_idx = {curr.span_id: i for i, curr in enumerate(spans)}
        root = None
        for i, span in enumerate(spans):
            if span.parent_span_id is None:
                if root is not None:
                    raise ValueError("Multiple roots found!")
                root = nodes[i]
                continue
            if span.parent_span_id == INVALID_SPAN_ID:
                raise ValueError()
            parent_idx = span_id_idx[span.parent_span_id]
            nodes[parent_idx].children_spans.append(nodes[i])
            nodes[i].parent_span = nodes[parent_idx]
        return root


def _compute_feedback(
    record_root: RecordGraphNode,
    feedback_name: str,
    feedback_function: Metric,
    higher_is_better: bool,
    selector_function: Callable[[RecordGraphNode], List[Dict[str, Any]]],
) -> None:
    """
    Compute feedback for a record. This is a utility function that can compute
    feedback functions quite arbitrarily and so is quite powerful.

    Args:
        record_root: Record root of record to compute feedback for.
        feedback_name: Name of feedback.
        feedback_function: Feedback object to compute feedback.
        higher_is_better: Whether higher values are better.
        selector_function:
            Function to select inputs for feedback computation. Given a record
            in graph form, it returns a list of inputs to the feedback
            function. Each entry in the list is a dictionary that represents
            the kwargs to the feedback function.
    """
    feedback_inputs = selector_function(record_root)
    record_root_attributes = record_root.current_span.attributes
    record_root_resource_attributes = (
        record_root.current_span.resource_attributes
    )
    for curr in feedback_inputs:
        curr = {k: FeedbackFunctionInput(value=v) for k, v in curr.items()}
        _call_feedback_function_with_record_root_info(
            feedback_name,
            feedback_function,
            higher_is_better,
            None,
            curr,
            record_root_attributes,
            record_root_resource_attributes,
        )


def compute_feedback_by_span_group(
    events: pd.DataFrame,
    feedback: Metric,
    raise_error_on_no_feedbacks_computed: bool = True,
    selectors: Optional[Dict[str, Selector]] = None,
    max_workers: Optional[int] = None,
) -> None:
    """
    Compute feedback based on span groups in events.

    Args:
        events: DataFrame containing trace events.
        feedback: Feedback object to compute feedback. Its `name`,
            `higher_is_better`, `aggregator`, and `combinations` will be
            used.
        raise_error_on_no_feedbacks_computed:
            Raise an error if no feedbacks were computed. Default is True.
            Not raised when every input's feedback was already computed.
        selectors: Optional dict of selectors for OTEL mode. If not provided,
            will use feedback.selectors.
        max_workers: Max threads for parallel per-record evaluation.
            Defaults to the number of inputs.
    """
    feedback_name = feedback.name
    feedback_function = feedback
    higher_is_better = feedback.higher_is_better
    kwarg_to_selector = (
        selectors if selectors is not None else feedback.selectors
    )
    feedback_aggregator = feedback.agg
    combinations = (
        feedback.combinations or feedback_schema.FeedbackCombinations.PRODUCT
    )

    if _is_conversation_level(kwarg_to_selector):
        _compute_feedback_by_conversation(
            events,
            feedback_name,
            feedback.feedback_definition_id,
            feedback_function,
            higher_is_better,
            feedback_aggregator,
            kwarg_to_selector,
            max_workers,
            raise_error_on_no_feedbacks_computed,
        )
        return

    kwarg_groups = _group_kwargs_by_selectors(kwarg_to_selector)
    unflattened_inputs = _collect_inputs_from_events(
        events, kwarg_groups, kwarg_to_selector
    )
    record_id_to_record_root = _map_record_id_to_record_roots(events)
    unflattened_inputs = _validate_unflattened_inputs(
        unflattened_inputs,
        kwarg_groups,
        list(record_id_to_record_root.keys()),
        feedback_name,
        combinations=combinations,
    )
    flattened_inputs = _flatten_inputs(
        unflattened_inputs, combinations=combinations
    )
    num_inputs = len(flattened_inputs)
    flattened_inputs = _remove_already_computed_feedbacks(
        events, feedback_name, flattened_inputs
    )
    num_feedbacks_computed = _run_feedback_on_inputs(
        flattened_inputs,
        feedback_name,
        feedback_function,
        higher_is_better,
        feedback_aggregator,
        record_id_to_record_root,
        max_workers=max_workers,
        combinations=combinations,
    )
    if raise_error_on_no_feedbacks_computed:
        _raise_if_no_feedbacks_computed(
            feedback_name,
            num_inputs,
            len(flattened_inputs),
            num_feedbacks_computed,
        )


def _raise_if_no_feedbacks_computed(
    feedback_name: str,
    num_inputs: int,
    num_inputs_to_compute: int,
    num_feedbacks_computed: int,
) -> None:
    """Raise if there was feedback to compute but none was computed.

    Inputs whose feedback is already computed are skipped, so rerunning on
    events that are fully evaluated has nothing left to compute. That is not
    an error, unlike having no inputs at all (e.g. selectors that match no
    spans) or every remaining computation failing.

    Args:
        feedback_name: Name of the feedback function.
        num_inputs: Number of inputs found in the events.
        num_inputs_to_compute: Number of inputs left after removing those
            whose feedback is already computed.
        num_feedbacks_computed: Number of feedbacks computed.
    """
    if num_inputs > 0 and num_inputs_to_compute == 0:
        _logger.info(
            "feedback_name=%s is already computed for all %d inputs, "
            "nothing left to compute.",
            feedback_name,
            num_inputs,
        )
        return
    if num_feedbacks_computed == 0:
        raise ValueError("No feedbacks were computed!")


def _is_conversation_level(
    kwarg_to_selector: Dict[str, Selector],
) -> bool:
    levels = {
        selector.conversation_level for selector in kwarg_to_selector.values()
    }
    if len(levels) > 1:
        raise ValueError(
            "Conversation selectors cannot be mixed with record or span selectors."
        )
    return levels == {True}


def _truncate_tool_result(value: Any, max_chars: int) -> Any:
    """Truncate a tool result while preserving non-string values."""
    if not isinstance(value, str) or len(value) <= max_chars:
        return value
    return value[:max_chars] + _TOOL_RESULT_TRUNCATION_MARKER


def _conversation_tool_spans_by_record_id(
    events: pd.DataFrame,
) -> Dict[str, List[pd.Series]]:
    """Group TOOL and MCP event rows by record id in execution order."""
    tool_spans = defaultdict(list)
    for _, row in events.iterrows():
        attributes = row["record_attributes"]
        if attributes.get(SpanAttributes.SPAN_TYPE) not in {
            SpanAttributes.SpanType.TOOL,
            SpanAttributes.SpanType.MCP,
        }:
            continue
        record_id = attributes.get(SpanAttributes.RECORD_ID)
        if record_id is not None:
            tool_spans[record_id].append(row)

    for spans in tool_spans.values():
        spans.sort(
            key=lambda row: (
                row["start_timestamp"],
                row["trace"].get("span_id", ""),
            )
        )
    return tool_spans


def _tool_call_from_span(
    span: pd.Series, max_tool_result_chars: int
) -> Dict[str, Any]:
    """Convert a TOOL or MCP span into a conversation tool-call value."""
    attributes = span["record_attributes"]
    name = attributes.get(GenAIAttributes.TOOL.NAME)
    if name is None:
        name = attributes.get(SpanAttributes.MCP.TOOL_NAME)

    arguments = attributes.get(GenAIAttributes.TOOL.CALL_ARGUMENTS)
    if arguments is None:
        arguments = attributes.get(SpanAttributes.MCP.INPUT_ARGUMENTS)

    result = attributes.get(GenAIAttributes.TOOL.CALL_RESULT)
    if result is None:
        result = attributes.get(SpanAttributes.MCP.OUTPUT_CONTENT)

    error = attributes.get(ErrorAttributes.TYPE)
    if error is None:
        error = attributes.get(SpanAttributes.CALL.ERROR)
    if not error:
        error = None
    if error is None and attributes.get(SpanAttributes.MCP.OUTPUT_IS_ERROR):
        error = "mcp_tool_error"

    return {
        "name": name,
        "arguments": arguments,
        "result": _truncate_tool_result(result, max_tool_result_chars),
        "error": error,
    }


def _compute_feedback_by_conversation(
    events: pd.DataFrame,
    feedback_name: str,
    feedback_definition_id: str,
    feedback_function: Metric,
    higher_is_better: bool,
    feedback_aggregator: Optional[Callable[[List[float]], float]],
    kwarg_to_selector: Dict[str, Selector],
    max_workers: Optional[int],
    raise_error_on_no_feedbacks_computed: bool,
) -> None:
    record_roots = [
        row
        for _, row in events.iterrows()
        if row["record_attributes"].get(SpanAttributes.SPAN_TYPE)
        == SpanAttributes.SpanType.RECORD_ROOT
    ]
    conversations = defaultdict(list)
    for root in record_roots:
        attributes = root["record_attributes"]
        conversation_id = attributes.get(SpanAttributes.CONVERSATION_ID)
        if conversation_id is None:
            _logger.warning(
                "Skipping record_id=%s because it has no conversation_id.",
                attributes.get(SpanAttributes.RECORD_ID),
            )
            continue
        app_name, app_version, app_id, run_name = DB.extract_app_and_run_info(
            attributes, root["resource_attributes"]
        )
        key = (app_name, app_version, app_id, run_name, conversation_id)
        conversations[key].append(root)

    flattened_inputs = []
    target_record_id_to_conversation_id = {}
    record_id_to_record_root = _map_record_id_to_record_roots(events)
    include_tool_calls = any(
        selector.conversation_attribute == "records"
        and selector.include_tool_calls
        for selector in kwarg_to_selector.values()
    )
    tool_spans_by_record_id = (
        _conversation_tool_spans_by_record_id(events)
        if include_tool_calls
        else {}
    )
    for key, roots in conversations.items():
        roots.sort(
            key=lambda root: (
                root["start_timestamp"],
                root["record_attributes"].get(SpanAttributes.RECORD_ID, ""),
            )
        )
        records = []
        root_span_ids = []
        root_span_contexts = []
        for root in roots:
            attributes = root["record_attributes"]
            records.append({
                "input": attributes.get(SpanAttributes.RECORD_ROOT.INPUT),
                "output": attributes.get(SpanAttributes.RECORD_ROOT.OUTPUT),
            })
            root_span_ids.append(root["trace"]["span_id"])
            trace_id = root["trace"].get("trace_id")
            if trace_id is not None:
                root_span_contexts.append((trace_id, root["trace"]["span_id"]))

        inputs = {}
        for arg, selector in kwarg_to_selector.items():
            if selector.conversation_attribute == "records":
                if selector.include_tool_calls:
                    value = []
                    for record, root in zip(records, roots, strict=True):
                        record_with_tools = dict(record)
                        record_id = root["record_attributes"].get(
                            SpanAttributes.RECORD_ID
                        )
                        record_with_tools["tool_calls"] = [
                            _tool_call_from_span(
                                span, selector.max_tool_result_chars
                            )
                            for span in tool_spans_by_record_id.get(
                                record_id, []
                            )
                        ]
                        value.append(record_with_tools)
                else:
                    value = records
                span_attribute = "conversation.records"
            elif selector.conversation_attribute == "input":
                value = [
                    record["input"]
                    for record in records
                    if record["input"] is not None
                ]
                span_attribute = SpanAttributes.RECORD_ROOT.INPUT
            else:
                value = [
                    record["output"]
                    for record in records
                    if record["output"] is not None
                ]
                span_attribute = SpanAttributes.RECORD_ROOT.OUTPUT
            inputs[arg] = FeedbackFunctionInput(
                value=value,
                span_id=root_span_ids,
                span_contexts=root_span_contexts,
                span_attribute=span_attribute,
                collect_list=True,
            )

        target_record_id = roots[-1]["record_attributes"].get(
            SpanAttributes.RECORD_ID
        )
        target_record_id_to_conversation_id[target_record_id] = key[-1]
        flattened_inputs.append((
            target_record_id,
            feedback_definition_id,
            inputs,
        ))

    num_inputs = len(flattened_inputs)
    flattened_inputs = _remove_already_computed_feedbacks(
        events, feedback_name, flattened_inputs
    )
    num_feedbacks_computed = _run_feedback_on_inputs(
        flattened_inputs,
        feedback_name,
        feedback_function,
        higher_is_better,
        feedback_aggregator,
        record_id_to_record_root,
        max_workers=max_workers,
        record_id_to_conversation_id=target_record_id_to_conversation_id,
        raise_worker_errors=True,
    )
    if raise_error_on_no_feedbacks_computed:
        _raise_if_no_feedbacks_computed(
            feedback_name,
            num_inputs,
            len(flattened_inputs),
            num_feedbacks_computed,
        )


def _group_kwargs_by_selectors(
    kwarg_to_selector: Dict[str, Selector],
) -> List[Tuple[str]]:
    """Group kwargs by by whether their selectors describe the same spans.

    Args:
        kwarg_to_selector: kwarg to selector mapping.

    Returns:
        List of tuples of kwargs. Each tuple contains kwargs that describe the
        same spans in their selector.
    """
    ret = []
    for kwarg, selector in kwarg_to_selector.items():
        new_kwarg_group = True
        for kwarg_group in ret:
            if selector.describes_same_spans(kwarg_to_selector[kwarg_group[0]]):
                kwarg_group.append(kwarg)
                new_kwarg_group = False
                break
        if new_kwarg_group:
            ret.append([kwarg])
    ret = [tuple(curr) for curr in ret]
    return ret


def _collect_inputs_from_events(
    events: pd.DataFrame,
    kwarg_groups: List[Tuple[str]],
    kwarg_to_selector: Dict[str, Selector],
) -> Dict[
    Tuple[str, Optional[str]],
    Dict[Tuple[str], List[Dict[str, FeedbackFunctionInput]]],
]:
    """Collect inputs from events based on selectors.

    Args:
        events: DataFrame containing trace events.
        kwarg_groups:
            List of list of kwargs. Each sublist contains kwargs that describe
            the same spans in their selector.
        kwarg_to_selector: Mapping from function kwargs to span selectors.

    Returns:
        Mapping from (record_id, span_group) to kwarg group to inputs.
    """
    span_id_to_child_events = defaultdict(list)
    for _, curr in events.iterrows():
        parent_span_id = curr["trace"]["parent_id"]
        span_id_to_child_events[parent_span_id].append(curr)
    record_roots = [
        curr
        for _, curr in events.iterrows()
        if curr["record_attributes"].get(SpanAttributes.SPAN_TYPE)
        == SpanAttributes.SpanType.RECORD_ROOT
    ]
    if _is_trace_level(kwarg_to_selector):
        sole_kwarg = kwarg_groups[0][0]
        ret = defaultdict(
            lambda: defaultdict(
                lambda: [{sole_kwarg: FeedbackFunctionInput(value=Trace())}]
            )
        )
        for record_root in record_roots:
            _dfs_collect_trace_level_inputs_from_events(
                sole_kwarg,
                kwarg_to_selector[sole_kwarg],
                span_id_to_child_events,
                record_root,
                None,
                ret,
            )
    else:
        ret = defaultdict(lambda: defaultdict(list))
        for kwarg_group in kwarg_groups:
            for record_root in record_roots:
                _dfs_collect_inputs_from_events(
                    kwarg_group,
                    kwarg_to_selector,
                    span_id_to_child_events,
                    record_root,
                    ret,
                )
    return ret


def _is_trace_level(kwarg_to_selector: Dict[str, Selector]) -> bool:
    """Check if any selectors are at a trace level.

    Args:
        kwarg_to_selector: Mapping from function kwargs to span selectors.

    Returns:
        True iff any selector is at a trace level. Will throw an error if there
        are multiple kwargs.
    """
    if any(curr.trace_level for curr in kwarg_to_selector.values()):
        if len(kwarg_to_selector) != 1:
            raise ValueError(
                "Cannot have multiple `Selectors` if any are trace level!"
            )
        return True
    return False


def _dfs_collect_trace_level_inputs_from_events(
    sole_kwarg,
    sole_selector,
    span_id_to_child_events: Dict[str, List[pd.Series]],
    curr_event: pd.Series,
    parent_processed_content_node: Optional[ProcessedContentNode],
    ret: Dict[
        Tuple[str, Optional[str]],
        Dict[Tuple[str], List[Dict[str, FeedbackFunctionInput]]],
    ],
) -> None:
    """DFS collect inputs from events based on a single trace level `Selector`.

    Args:
        sole_kwarg: Sole kwarg to the feedback function.
        sole_selector: Selector for sole kwarg to the feedback function.
        span_id_to_child_events: Mapping from span id to child events.
        curr_event: Current event to process.
        parent_processed_content_node:
            Parent `ProcessedContentNode` of the current event to process.
        ret:
            Mapping from (record_id, None) to kwarg group to inputs. This is
            what will be updated throughout the DFS.
    """
    # Convenience variables.
    record_attributes = curr_event["record_attributes"]
    record_id = record_attributes[SpanAttributes.RECORD_ID]
    span_id = curr_event["trace"]["span_id"]
    span_name = curr_event["record"]["name"]
    span_events = curr_event["record"].get("events")
    # Check if row satisfies selector conditions.
    curr_processed_content_node = None
    if sole_selector.matches_span(span_name, record_attributes):
        processed_content = sole_selector.process_span(
            span_id, record_attributes, span_events
        ).value
        if (
            processed_content is not None
            or not sole_selector.ignore_none_values
        ):
            curr_processed_content_node = ret[(record_id, None)][(sole_kwarg,)][
                0
            ][sole_kwarg].value.add_event(
                processed_content, curr_event, parent_processed_content_node
            )
    # Recurse on child events.
    for child_event in span_id_to_child_events[span_id]:
        _dfs_collect_trace_level_inputs_from_events(
            sole_kwarg,
            sole_selector,
            span_id_to_child_events,
            child_event,
            curr_processed_content_node or parent_processed_content_node,
            ret,
        )


def _dfs_collect_inputs_from_events(
    kwarg_group: Tuple[str],
    kwarg_to_selector: Dict[str, Selector],
    span_id_to_child_events: Dict[str, List[pd.Series]],
    curr_event: pd.Series,
    ret: Dict[
        Tuple[str, Optional[str]],
        Dict[Tuple[str], List[Dict[str, FeedbackFunctionInput]]],
    ],
) -> None:
    """DFS collect inputs from events.

    Args:
        kwarg_group:
            List of kwargs that describe the same spans in their selector.
        kwarg_to_selector: Mapping from function kwargs to span selectors.
        span_id_to_child_events: Mapping from span id to child events.
        curr_event: Current event to process.
        ret:
            Mapping from (record_id, span_group) to kwarg group to inputs. This
            is what will be updated throughout the DFS.
    """
    # Convenience variables.
    record_attributes = curr_event["record_attributes"]
    record_id = record_attributes[SpanAttributes.RECORD_ID]
    selector = kwarg_to_selector[kwarg_group[0]]
    span_id = curr_event["trace"]["span_id"]
    span_name = curr_event["record"]["name"]
    span_events = curr_event["record"].get("events")
    # Handle span groups.
    span_groups = record_attributes.get(SpanAttributes.SPAN_GROUPS, [None])
    if isinstance(span_groups, str):
        span_groups = [span_groups]
    elif span_groups is None:
        span_groups = [None]
    # Check if row satisfies selector conditions.
    matched = False
    if selector.matches_span(span_name, record_attributes):
        # Collect inputs for this kwarg group.
        ignore = False
        kwarg_group_inputs = {}
        for kwarg in kwarg_group:
            val = kwarg_to_selector[kwarg].process_span(
                span_id, record_attributes, span_events
            )
            kwarg_group_inputs[kwarg] = val
            if (
                val.value is None
                and kwarg_to_selector[kwarg].ignore_none_values
            ):
                ignore = True
                break
        if not ignore:
            # Place the inputs for this record id and every span group.
            for span_group in span_groups:
                ret[(record_id, span_group)][kwarg_group].append(
                    kwarg_group_inputs
                )
            matched = True
    # Recurse on child events if necessary.
    if not matched or not selector.match_only_if_no_ancestor_matched:
        for child_event in span_id_to_child_events[span_id]:
            _dfs_collect_inputs_from_events(
                kwarg_group,
                kwarg_to_selector,
                span_id_to_child_events,
                child_event,
                ret,
            )


def _map_record_id_to_record_roots(
    events: pd.DataFrame,
) -> Dict[str, pd.Series]:
    """Map record_id to record roots.

    Args:
        events: DataFrame containing trace events.

    Returns:
        Mapping from record_id to record root.
    """
    ret = {}
    for _, curr in events.iterrows():
        record_attributes = curr["record_attributes"]
        if (
            record_attributes.get(SpanAttributes.SPAN_TYPE)
            == SpanAttributes.SpanType.RECORD_ROOT
        ):
            record_id = record_attributes.get(SpanAttributes.RECORD_ID)
            if record_id in ret:
                _logger.warning(
                    f"Multiple record roots found for record_id={record_id}!"
                )
            ret[record_id] = curr
    return ret


def _validate_unflattened_inputs(
    unflattened_inputs: Dict[
        Tuple[str, Optional[str]],
        Dict[Tuple[str], List[Dict[str, FeedbackFunctionInput]]],
    ],
    kwarg_groups: List[Tuple[str]],
    record_ids_with_record_roots: List[str],
    feedback_name: str,
    combinations: feedback_schema.FeedbackCombinations = (
        feedback_schema.FeedbackCombinations.PRODUCT
    ),
) -> Dict[
    Tuple[str, Optional[str]],
    Dict[Tuple[str], List[Dict[str, FeedbackFunctionInput]]],
]:
    """Validate collected inputs and remove invalid entries.

    Args:
        unflattened_inputs:
            Mapping from (record_id, span_group) to kwarg group to inputs.
        kwarg_groups:
            List of list of kwargs. Each sublist contains kwargs that describe
            the same spans in their selector.
        record_ids_with_record_roots:
            List of record ids that have record roots.
        feedback_name: Name of the feedback function.
        combinations:
            How argument values from several multi-value kwarg groups are
            combined. Under `PRODUCT` such inputs are ambiguous and are
            dropped; under `ZIP` they are paired by position.

    Returns:
        Validated mapping from (record_id, span_group) to kwarg group to inputs.
    """
    keys_to_remove = []

    if len(kwarg_groups) > 1:
        for (
            record_id,
            span_group,
        ), kwarg_group_to_inputs in unflattened_inputs.items():
            if len(kwarg_group_to_inputs) != len(kwarg_groups):
                keys_to_remove.append((record_id, span_group))
                continue

            if combinations == feedback_schema.FeedbackCombinations.ZIP:
                # ZIP pairs values by position, so multiple multi-value
                # groups are well defined instead of ambiguous.
                continue

            # Check for ambiguous inputs (multiple possible values).
            group_sizes = sorted([
                len(inputs) for inputs in kwarg_group_to_inputs.values()
            ])
            if (
                group_sizes[-2] > 1
            ):  # If second largest group has multiple items then unclear how to combine.
                _logger.warning(
                    f"feedback_name={feedback_name}, record={record_id}, span_group={span_group} has ambiguous inputs!"
                )
                keys_to_remove.append((record_id, span_group))

    for record_id, span_group in unflattened_inputs:
        if record_id not in record_ids_with_record_roots:
            _logger.warning(f"record_id={record_id} has no known record root!")
            keys_to_remove.append((record_id, span_group))

    # Remove invalid entries.
    for key in keys_to_remove:
        if key in unflattened_inputs:
            del unflattened_inputs[key]

    return unflattened_inputs


def _flatten_inputs(
    unflattened_inputs: Dict[
        Tuple[str, Optional[str]],
        Dict[Tuple[str], List[Dict[str, FeedbackFunctionInput]]],
    ],
    combinations: feedback_schema.FeedbackCombinations = (
        feedback_schema.FeedbackCombinations.PRODUCT
    ),
) -> List[Tuple[str, Optional[str], Dict[str, FeedbackFunctionInput]]]:
    """Flatten inputs using the given combination mode.

    Args:
        unflattened_inputs: Mapping from (record_id, span_group) to kwarg group to inputs to flatten.
        combinations:
            How to combine the inputs of the kwarg groups: `PRODUCT` takes
            the cartesian product, `ZIP` pairs values by position and
            truncates to the shortest group, as Python `zip` does.

    Returns:
        Flattened inputs. Each entry is a tuple of (record_id, span_group, inputs).
    """
    ret = []
    for (
        record_id,
        span_group,
    ), kwarg_group_to_inputs in unflattened_inputs.items():
        # Create a list of dictionaries to combine.
        input_dicts = list(kwarg_group_to_inputs.values())
        if not input_dicts:
            continue
        if combinations == feedback_schema.FeedbackCombinations.ZIP:
            combinations_iter = zip(*input_dicts)
        else:
            combinations_iter = itertools.product(*input_dicts)
        # For each combination, merge the dictionaries.
        for combination in combinations_iter:
            merged_input = {}
            for input_dict in combination:
                merged_input.update(input_dict)
            ret.append((record_id, span_group, merged_input))
    return ret


def _remove_already_computed_feedbacks(
    events: pd.DataFrame,
    feedback_name: str,
    flattened_inputs: List[
        Tuple[str, Optional[str], Dict[str, FeedbackFunctionInput]]
    ],
) -> List[Tuple[str, Optional[str], Dict[str, FeedbackFunctionInput]]]:
    """Remove inputs that have already been computed.

    Args:
        events: DataFrame containing trace events.
        feedback_name: Name of the feedback function.
        flattened_inputs:
            Flattened inputs to remove inputs that have already been computed
            from.

    Returns:
        List of inputs that have not already been computed.
    """
    if not events.empty and "record_attributes" in events.columns:
        attributes = events["record_attributes"]
    else:
        _logger.debug("Events is empty, returning flattened inputs.")
        return flattened_inputs
    eval_root_attributes = attributes[
        attributes.apply(
            lambda curr: (
                curr.get(SpanAttributes.SPAN_TYPE)
                == SpanAttributes.SpanType.EVAL_ROOT
            )
        )
    ]
    # Group in plain Python rather than with `groupby(...).get_group(...)`:
    # when there is exactly one eval root, pandas treats the length-1 grouping
    # Series as a length-1 list-like key, and pandas 3 then only accepts a
    # tuple in `get_group`, raising `KeyError` for the plain record id.
    record_id_to_eval_root_attributes: Dict[Any, List[Dict[str, Any]]] = (
        defaultdict(list)
    )
    for curr in eval_root_attributes:
        eval_root_record_id = curr.get(SpanAttributes.RECORD_ID)
        # Like `groupby`, leave out eval roots that have no record id.
        if eval_root_record_id is not None:
            record_id_to_eval_root_attributes[eval_root_record_id].append(curr)
    ret = []
    for record_id, span_group, inputs in flattened_inputs:
        curr_eval_root_attributes = record_id_to_eval_root_attributes.get(
            record_id, []
        )
        if not _feedback_already_computed(
            span_group, inputs, feedback_name, curr_eval_root_attributes
        ):
            ret.append((record_id, span_group, inputs))
    return ret


def _feedback_already_computed(
    span_group: Optional[str],
    kwarg_inputs: Dict[str, FeedbackFunctionInput],
    feedback_name: str,
    eval_root_attributes: Sequence[Dict[str, Any]],
) -> bool:
    """Check if feedback has already been computed.

    Args:
        span_group: Span group of the invocation.
        kwarg_inputs: kwarg inputs to feedback function.
        feedback_name: Name of the feedback function.
        eval_root_attributes: List of eval root spans attributes.

    Returns:
        True iff feedback has already been computed.
    """
    for curr in eval_root_attributes:
        curr_span_group = curr.get(SpanAttributes.EVAL_ROOT.SPAN_GROUP)
        if isinstance(curr_span_group, list):
            valid = span_group in curr_span_group
        else:
            valid = span_group == curr_span_group
        valid = valid and feedback_name == curr.get(
            SpanAttributes.EVAL_ROOT.METRIC_NAME
        )
        # A judge that could not be parsed writes UNPARSABLE_SCORE into the
        # eval root. That sentinel means "no score", not "computed", so the
        # record must be offered for computation again.
        score = curr.get(SpanAttributes.EVAL_ROOT.SCORE)
        valid = valid and score is not None and not is_unparsable_score(score)
        for k, v in kwarg_inputs.items():
            if not valid:
                break
            if v.span_id != curr.get(
                f"{SpanAttributes.EVAL_ROOT.ARGS_SPAN_ID}.{k}"
            ):
                valid = False
            if v.span_attribute != curr.get(
                f"{SpanAttributes.EVAL_ROOT.ARGS_SPAN_ATTRIBUTE}.{k}"
            ):
                valid = False
        if valid:
            return True
    return False


def _run_feedback_on_inputs(
    flattened_inputs: List[
        Tuple[str, Optional[str], Dict[str, FeedbackFunctionInput]]
    ],
    feedback_name: str,
    feedback_function: Metric,
    higher_is_better: bool,
    feedback_aggregator: Optional[Callable[[List[float]], float]],
    record_id_to_record_root: Dict[str, pd.Series],
    max_workers: Optional[int] = None,
    record_id_to_conversation_id: Optional[Dict[str, str]] = None,
    raise_worker_errors: bool = False,
    combinations: feedback_schema.FeedbackCombinations = (
        feedback_schema.FeedbackCombinations.PRODUCT
    ),
) -> int:
    """Run feedback function on all inputs.

    Args:
        flattened_inputs: Flattened inputs. Each entry is a tuple of (record_id, span_group, inputs).
        feedback_name: Name of the feedback function.
        feedback_function: Feedback object to compute feedback.
        higher_is_better: Whether higher values are better.
        feedback_aggregator: Aggregator function to combine feedback scores.
        record_id_to_record_root: Mapping from record_id to record root.
        max_workers: Max threads for parallel per-record evaluation.
            Defaults to the number of inputs.
        combinations: How list-valued arguments of one call are combined.
            See `_call_feedback_function`.

    Returns:
        Number of feedbacks computed.
    """
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import as_completed

    def _process_single(record_id, span_group, inputs):
        _call_feedback_function_with_record_root_info(
            feedback_name,
            feedback_function,
            higher_is_better,
            feedback_aggregator,
            inputs,
            record_id_to_record_root[record_id]["record_attributes"],
            record_id_to_record_root[record_id]["resource_attributes"],
            span_group,
            conversation_id=(record_id_to_conversation_id or {}).get(record_id),
            combinations=combinations,
        )

    workers = max_workers if max_workers is not None else len(flattened_inputs)
    workers = max(workers, 1)
    ret = 0
    errors = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Each worker gets its own context copy so context vars
        # (e.g. ingest_eval_active for cost-budget tracking) propagate
        # from the dispatching thread.  Context.run is not reentrant,
        # so every submit needs a fresh copy_context().
        futures = {
            executor.submit(
                contextvars.copy_context().run,
                _process_single,
                rid,
                sg,
                inp,
            ): (rid, sg)
            for rid, sg, inp in flattened_inputs
        }
        for future in as_completed(futures):
            rid, sg = futures[future]
            try:
                future.result()
                ret += 1
            except Exception as e:
                errors.append(e)
                _logger.warning(
                    f"feedback_name={feedback_name}, record={rid}, span_group={sg} had an error during computation:\n{str(e)}"
                )
    if raise_worker_errors and errors:
        raise errors[0]
    return ret


def _call_feedback_function_with_record_root_info(
    feedback_name: str,
    feedback_function: Metric,
    higher_is_better: bool,
    feedback_aggregator: Optional[Callable[[List[float]], float]],
    kwarg_inputs: Dict[str, FeedbackFunctionInput],
    record_root_attributes: Dict[str, Any],
    record_root_resource_attributes: Dict[str, Any],
    span_group: Optional[str] = None,
    conversation_id: Optional[str] = None,
    combinations: feedback_schema.FeedbackCombinations = (
        feedback_schema.FeedbackCombinations.PRODUCT
    ),
) -> None:
    """Call feedback function.

    Args:
        feedback_name: Name of the feedback function.
        feedback_function: Feedback object to compute feedback.
        higher_is_better: Whether higher values are better.
        feedback_aggregator: Aggregator function to combine feedback scores.
        kwarg_inputs: kwarg inputs to feedback function.
        record_root_attributes: Span attributes of record root.
        record_root_resource_attributes: Resource attributes of record root.
        span_group: Span group of the invocation.
        combinations: How list-valued arguments of one call are combined.
            See `_call_feedback_function`.
    """
    app_name, app_version, app_id, run_name = DB.extract_app_and_run_info(
        record_root_attributes, record_root_resource_attributes
    )
    # TODO(otel, dhuang): need to use these when getting the object entity!
    # database_name = record_root_attributes[
    #    f"snow.{BASE_SCOPE}.database.name"
    # ]
    # schema_name = record_root_attributes[
    #    f"snow.{BASE_SCOPE}.schema.name"
    # ]
    input_id = record_root_attributes[SpanAttributes.INPUT_ID]
    target_record_id = record_root_attributes[SpanAttributes.RECORD_ID]
    _call_feedback_function(
        feedback_name,
        feedback_function,
        higher_is_better,
        feedback_aggregator,
        kwarg_inputs,
        app_name,
        app_version,
        app_id,
        run_name,
        input_id,
        target_record_id,
        span_group,
        conversation_id=conversation_id,
        combinations=combinations,
    )


def _call_feedback_function(
    feedback_name: str,
    feedback_function: Metric,
    higher_is_better: bool,
    feedback_aggregator: Optional[Callable[[List[float]], float]],
    kwarg_inputs: Dict[str, FeedbackFunctionInput],
    app_name: str,
    app_version: str,
    app_id: str,
    run_name: str,
    input_id: str,
    target_record_id: str,
    span_group: Optional[str] = None,
    conversation_id: Optional[str] = None,
    combinations: feedback_schema.FeedbackCombinations = (
        feedback_schema.FeedbackCombinations.PRODUCT
    ),
) -> float:
    """Call feedback function.

    Args:
        feedback_name: Name of the feedback function.
        feedback_function: Feedback object to compute feedback.
        higher_is_better: Whether higher values are better.
        feedback_aggregator: Aggregator function to combine feedback scores.
        kwarg_inputs: kwarg inputs to feedback function.
        app_name: Name of the app.
        app_version: Version of the app.
        app_id: ID of the app.
        run_name: Name of the run.
        input_id: ID of the input.
        target_record_id: ID of the target record.
        span_group: Span group of the invocation.
        combinations: How the values of list-valued (`collect_list=False`)
            arguments are combined: `PRODUCT` takes the cartesian product,
            `ZIP` pairs them by position and truncates to the shortest list,
            as Python `zip` does. Other arguments are passed to every call.

    Returns:
        The score returned by the feedback function.
    """
    source_span_contexts = next(
        (
            value.span_contexts
            for value in kwarg_inputs.values()
            if value.span_contexts
        ),
        None,
    )
    context_manager = OtelFeedbackComputationRecordingContext(
        app_name=app_name,
        app_version=app_version,
        app_id=app_id,
        run_name=run_name,
        input_id=input_id,
        target_record_id=target_record_id,
        feedback_name=feedback_name,
        conversation_id=conversation_id,
        source_span_contexts=source_span_contexts,
    )
    with context_manager as eval_root_span:
        try:
            if span_group is not None:
                eval_root_span.set_attribute(
                    f"{SpanAttributes.EVAL_ROOT.SPAN_GROUP}",
                    span_group,
                )
            eval_root_span.set_attribute(
                SpanAttributes.EVAL_ROOT.HIGHER_IS_BETTER, higher_is_better
            )
            expanded_kwargs_inputs = [{}]
            aggregate = False
            zipped_kwargs = {}
            for k, v in kwarg_inputs.items():
                if v.span_id is not None:
                    eval_root_span.set_attribute(
                        f"{SpanAttributes.EVAL_ROOT.ARGS_SPAN_ID}.{k}",
                        v.span_id,
                    )
                if v.span_attribute is not None:
                    eval_root_span.set_attribute(
                        f"{SpanAttributes.EVAL_ROOT.ARGS_SPAN_ATTRIBUTE}.{k}",
                        v.span_attribute,
                    )
                if isinstance(v.value, list) and not v.collect_list:
                    aggregate = True
                    if combinations == feedback_schema.FeedbackCombinations.ZIP:
                        zipped_kwargs[k] = v.value
                        continue
                    new_expanded_kwargs_inputs = []
                    for curr in expanded_kwargs_inputs:
                        for val in v.value:
                            curr[k] = val
                            new_expanded_kwargs_inputs.append(curr.copy())
                    expanded_kwargs_inputs = new_expanded_kwargs_inputs
                else:
                    for curr in expanded_kwargs_inputs:
                        curr[k] = v.value
            if zipped_kwargs:
                # Pair list items by position, as `Metric.aggregate`
                # documents for ZIP, and pass the other arguments to each.
                expanded_kwargs_inputs = [
                    {
                        **expanded_kwargs_inputs[0],
                        **dict(zip(zipped_kwargs, vals)),
                    }
                    for vals in zip(*zipped_kwargs.values())
                ]
            res = []
            for i, curr in enumerate(expanded_kwargs_inputs):
                res.append(
                    _call_feedback_function_under_eval_span(
                        feedback_function,
                        curr,
                        eval_root_span,
                        is_only_child=len(expanded_kwargs_inputs) == 1,
                        eval_child_idx=i,
                    )
                )
            if aggregate:
                # A judge whose answer cannot be parsed answers with
                # UNPARSABLE_SCORE, so averaging one in reports a failed call
                # as a mediocre verdict on the record. Drop those first, the
                # way BatchEvaluator._aggregate_scores does, and keep the
                # sentinel when nothing is left to aggregate: no score is not
                # the same as a score of zero.
                from trulens.feedback.llm_provider import UNPARSABLE_SCORE

                n = len(res)
                parsable = [s for s in res if s != UNPARSABLE_SCORE]
                if len(parsable) < n:
                    _logger.warning(
                        "Dropping %d unparsable score(s) (sentinel %s) of %d "
                        "before aggregation.",
                        n - len(parsable),
                        UNPARSABLE_SCORE,
                        n,
                    )
                if parsable:
                    if feedback_aggregator is not None:
                        res = feedback_aggregator(parsable)
                    else:
                        res = sum(parsable) / len(parsable)
                else:
                    res = UNPARSABLE_SCORE
                    eval_root_span.set_attribute(
                        SpanAttributes.EVAL_ROOT.ERROR,
                        f"All {n} score(s) were unparsable (sentinel "
                        f"{UNPARSABLE_SCORE}); no valid score to aggregate.",
                    )
            else:
                res = res[0]
            eval_root_span.set_attribute(SpanAttributes.EVAL_ROOT.SCORE, res)
            return res
        except Exception as e:
            eval_root_span.set_attribute(SpanAttributes.EVAL_ROOT.ERROR, str(e))
            raise e


def _call_feedback_function_under_eval_span(
    feedback_function: Metric,
    kwargs: Dict[str, Any],
    eval_root_span: Span,
    is_only_child: bool,
    eval_child_idx: int,
) -> float:
    """
    Call a feedback function with the provided kwargs and return the score.

    Args:
        feedback_function: The feedback function to call.
        kwargs: The keyword arguments to pass to the feedback function.
        eval_root_span: The root span for the evaluation.
        is_only_child:
            Whether this is the only child eval span of the evaluation root.
        eval_child_idx: Index of this eval child span in the evaluation root.

    Returns:
        The score returned by the feedback function.
    """
    with (
        trace
        .get_tracer_provider()
        .get_tracer(TRULENS_SERVICE_NAME)
        .start_as_current_span(f"eval-{eval_child_idx}")
    ) as eval_span:
        set_general_span_attributes(eval_span, SpanAttributes.SpanType.EVAL)
        res = None
        exc = None
        try:
            # Track provider call costs during feedback execution
            result_and_meta, get_eval_cost = (
                core_endpoint.Endpoint.track_all_costs_tally(
                    feedback_function, **kwargs
                )
            )
            res = result_and_meta
            metadata = {}
            if isinstance(res, tuple):
                # If the result is a tuple, it must be (score, metadata) where
                # the metadata has string keys.
                if (
                    len(res) != 2
                    or not isinstance(res[0], numbers.Number)
                    or not isinstance(res[1], dict)
                    or not all([
                        isinstance(curr, str) for curr in res[1].keys()
                    ])
                ):
                    raise ValueError(
                        "Feedback functions must return either a float score or a (score, metadata) tuple."
                    )
                res, metadata = res[0], res[1]
            res = float(res)
            eval_span.set_attribute(SpanAttributes.EVAL.SCORE, res)
            _set_metadata_attributes(eval_span, metadata)
            if is_only_child:
                _set_metadata_attributes(eval_root_span, metadata)

            # Attach cost attributes to the EVAL_ROOT span so feedback costs are visible
            try:
                cost = get_eval_cost()
                # Only set attributes when non-zero/meaningful to avoid noise
                if cost is not None:
                    eval_root_span.set_attribute(
                        SpanAttributes.COST.CURRENCY,
                        cost.cost_currency or "USD",
                    )
                    eval_root_span.set_attribute(
                        SpanAttributes.COST.COST, float(cost.cost or 0.0)
                    )
                    if getattr(cost, "n_tokens", 0):
                        eval_root_span.set_attribute(
                            SpanAttributes.COST.NUM_TOKENS, int(cost.n_tokens)
                        )
                    if getattr(cost, "n_prompt_tokens", 0):
                        eval_root_span.set_attribute(
                            SpanAttributes.COST.NUM_PROMPT_TOKENS,
                            int(cost.n_prompt_tokens),
                        )
                    if getattr(cost, "n_completion_tokens", 0):
                        eval_root_span.set_attribute(
                            SpanAttributes.COST.NUM_COMPLETION_TOKENS,
                            int(cost.n_completion_tokens),
                        )
                    if getattr(cost, "n_reasoning_tokens", 0):
                        eval_root_span.set_attribute(
                            SpanAttributes.COST.NUM_REASONING_TOKENS,
                            int(cost.n_reasoning_tokens),
                        )
                    # Feed cost back to the sampling controller for
                    # daily budget tracking.  Only on the ingest path —
                    # a batch backfill must not burn the daily budget.
                    from trulens.core.sampling import ingest_eval_active

                    cost_amount = float(cost.cost or 0.0)
                    if cost_amount > 0 and ingest_eval_active.get(False):
                        try:
                            from trulens.core.session import TruSession

                            ctrl = TruSession()._sampling_controller
                            if ctrl is not None:
                                ctrl.record_cost(cost_amount)
                        except Exception as cost_err:
                            _logger.warning(
                                "Failed to record eval cost for "
                                "sampling budget: %s",
                                cost_err,
                            )
            except Exception as e:
                # Do not fail feedback evaluation if cost aggregation fails, but log for debugging
                _logger.warning(
                    "Failed to attach eval cost attributes to EVAL_ROOT span: %s",
                    str(e),
                )
            return res
        except Exception as e:
            exc = e
            eval_span.set_attribute(SpanAttributes.EVAL.ERROR, str(e))
            raise e
        finally:
            # Use Feedback.name for function call attributes
            func_name = feedback_function.name

            set_function_call_attributes(eval_span, res, func_name, exc, kwargs)


def _set_metadata_attributes(span: Span, metadata: Dict[str, Any]) -> None:
    """Set metadata attributes on a span.

    Args:
        span: Span to set attributes on.
        metadata: Metadata to extract attributes from.
    """
    for k, v in metadata.items():
        set_span_attribute_safely(
            span, f"{SpanAttributes.EVAL.METADATA}.{k}", v
        )
        if k in _EXPLANATION_KEYS:
            set_span_attribute_safely(span, SpanAttributes.EVAL.EXPLANATION, v)

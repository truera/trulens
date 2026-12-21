# pyright: reportMissingImports=false, reportMissingModuleSource=false
"""Cortex usage is tracked for every finish reason, not only `stop`."""

import json

import pytest

# trulens-providers-cortex is capped below Python 3.14 (snowflake-ml-python does
# not support 3.14 yet), so it is not installed in the 3.14 test environment.
pytest.importorskip(
    "trulens.providers.cortex",
    reason="trulens-providers-cortex is not installed",
)


def _track(finish_reason):
    """Costs of both callbacks after an event with this finish reason."""
    from snowflake.cortex import _sse_client
    from trulens.providers.cortex import endpoint as cortex_endpoint

    endpoint = cortex_endpoint.CortexEndpoint(
        name="cortex", _register_instance=False
    )
    callback = cortex_endpoint.CortexCallback(endpoint=endpoint)
    event = _sse_client.Event(
        data=json.dumps({
            "model": "llama3.1-70b",
            "choices": [{"delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        })
    )
    endpoint.handle_wrapped_call(lambda: None, None, event, callback)
    return endpoint.global_callback.cost, callback.cost


@pytest.mark.parametrize(
    "finish_reason", ["stop", "length", "tool_calls", "content_filter"]
)
def test_usage_is_tracked_for_every_finish_reason(finish_reason):
    for cost in _track(finish_reason):
        assert cost.n_successful_requests == 1
        assert cost.n_prompt_tokens == 10
        assert cost.n_completion_tokens == 20
        assert cost.n_tokens == 30
        assert cost.cost > 0


@pytest.mark.parametrize("finish_reason", [None, ""])
def test_usage_is_not_tracked_without_a_finish_reason(finish_reason):
    for cost in _track(finish_reason):
        assert cost.n_successful_requests == 0
        assert cost.n_tokens == 0

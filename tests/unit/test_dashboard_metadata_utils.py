"""Tests for `trulens.dashboard.utils.metadata_utils`."""

from trulens.dashboard.utils import metadata_utils


class TestNestedUpdate:
    def test_merges_into_an_existing_dict(self):
        metadata = {"model": {"name": "gpt-4o"}}

        metadata_utils.nested_update(
            metadata, {"model": {"temperature": "0.2"}}
        )

        assert metadata == {"model": {"name": "gpt-4o", "temperature": "0.2"}}

    def test_replaces_a_value_that_is_not_a_dict(self):
        metadata = {"model": "gpt-4o", "team": "a"}

        metadata_utils.nested_update(
            metadata, {"model": {"temperature": "0.2"}}
        )

        assert metadata == {"model": {"temperature": "0.2"}, "team": "a"}


class TestNestDict:
    def test_plain_key_then_dotted_key(self):
        # Leaderboard metadata columns can hold both forms when app versions
        # store `model` differently, for example in the Add Virtual App form.
        assert metadata_utils.nest_dict({
            "model": "gpt-4o",
            "model.temperature": "0.2",
        }) == {"model": {"temperature": "0.2"}}

"""Tests for :class:`SnowflakeEventTableDB` that need no Snowflake account."""

from collections import namedtuple
import json
import unittest
from unittest import mock

import pandas as pd
import pytest
from trulens.otel.semconv.trace import SpanAttributes

try:
    from trulens.connectors.snowflake.dao.sql_utils import execute_query
    from trulens.connectors.snowflake.snowflake_event_table_db import (
        SnowflakeEventTableDB,
    )

except Exception:
    SnowflakeEventTableDB = None
    execute_query = None

AgentRow = namedtuple("AgentRow", ["name", "kind"])
VersionRow = namedtuple("VersionRow", ["name", "version"])


class FakeSnowparkResult:
    """The result of a ``SHOW`` statement, as snowpark hands it to the DAO."""

    def __init__(self, rows=None):
        self.rows = list(rows or [])

    def collect(self):
        return self.rows

    def to_pandas(self):
        # ``SHOW AGENTS IN ACCOUNT`` is read through snowpark's ``to_pandas``
        # directly, so it keeps the quoted identifiers snowflake reports.
        return pd.DataFrame({'"name"': [row.name for row in self.rows]})


class FakeSession:
    """Answer the ``SHOW`` statements made by ``get_apps``.

    Stands in for a snowpark session on an account holding the given agents.
    """

    def __init__(self, agents=None, versions=None, cortex_agents=None):
        self.agents = agents or []
        self.versions = versions or {}
        self.cortex_agents = cortex_agents or []

    def sql(self, query, params=None):
        if query.startswith("SHOW EXTERNAL AGENTS"):
            return FakeSnowparkResult(self.agents)
        if query.startswith("SHOW VERSIONS IN EXTERNAL AGENT"):
            name = query.split('"')[1]
            return FakeSnowparkResult(self.versions.get(name, []))
        if query.startswith("SHOW AGENTS IN ACCOUNT"):
            return FakeSnowparkResult(self.cortex_agents)
        raise AssertionError(f"Unexpected query {query}")


@pytest.mark.snowflake
class TestSnowflakeEventTableDBGetApps(unittest.TestCase):
    def setUp(self):
        if SnowflakeEventTableDB is None:
            self.skipTest(
                "SnowflakeEventTableDB is not available because snowflake "
                "tests are disabled."
            )

    def test_zero_row_show_statement_yields_no_columns(self):
        """Record what an empty account looks like to its callers.

        ``execute_query`` builds its frame from the rows it got back, so a
        statement with no rows has no ``name`` column at all rather than an
        empty one.
        """
        df = execute_query(FakeSession(), "SHOW EXTERNAL AGENTS;")

        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 0)
        self.assertNotIn("name", df.columns)

    def test_get_apps_lists_agents_that_exist(self):
        session = FakeSession(
            agents=[AgentRow("AGENT_1", "EXTERNAL")],
            versions={
                "AGENT_1": [
                    VersionRow("v1", "LAST"),
                    VersionRow("v2", "DEFAULT"),
                ]
            },
        )
        db = SnowflakeEventTableDB(snowpark_session=session)

        apps = list(db.get_apps())

        self.assertEqual(
            sorted([app["app_name"] for app in apps]),
            ["AGENT_1", "AGENT_1"],
        )
        self.assertEqual(
            sorted([str(app["app_version"]) for app in apps]),
            ["v1", "v2"],
        )

    def test_get_apps_without_external_agents_yields_nothing(self):
        """See [DB.get_apps][trulens.core.database.base.DB.get_apps]."""
        db = SnowflakeEventTableDB(snowpark_session=FakeSession())

        self.assertEqual(list(db.get_apps()), [])

    def test_get_apps_skips_an_agent_that_reports_no_versions(self):
        """A versionless agent is skipped rather than ending the listing.

        ``create_agent_if_not_exist`` treats an empty version listing as a
        state it has to handle, so the app listing has to tolerate the same
        shape from ``SHOW VERSIONS``.
        """
        session = FakeSession(
            agents=[
                AgentRow("AGENT_1", "EXTERNAL"),
                AgentRow("AGENT_2", "EXTERNAL"),
            ],
            versions={"AGENT_2": [VersionRow("v1", "DEFAULT")]},
        )
        db = SnowflakeEventTableDB(snowpark_session=session)

        apps = list(db.get_apps())

        self.assertEqual([str(app["app_name"]) for app in apps], ["AGENT_2"])


def _event_row(record_id, minute):
    """A ``RECORD_ROOT`` row as ``_get_events`` hands it out: VARIANT columns
    already parsed into dicts."""
    start = pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=minute)
    return {
        "record": {"name": "root"},
        "record_attributes": {
            SpanAttributes.RECORD_ID: record_id,
            SpanAttributes.SPAN_TYPE: SpanAttributes.SpanType.RECORD_ROOT.value,
        },
        "record_type": "SPAN",
        "resource_attributes": {},
        "start_timestamp": start,
        "timestamp": start + pd.Timedelta(seconds=1),
        "trace": {"span_id": f"span_{record_id}", "trace_id": record_id},
    }


@pytest.mark.snowflake
class TestSnowflakeEventTableDBGetRecords(unittest.TestCase):
    def setUp(self):
        if SnowflakeEventTableDB is None:
            self.skipTest(
                "SnowflakeEventTableDB is not available because snowflake "
                "tests are disabled."
            )

    def _record_ids(self, as_json=False, **kwargs):
        rows = [_event_row("r1", 1), _event_row("r3", 3), _event_row("r2", 2)]
        if as_json:
            for row in rows:
                for column in ("record", "record_attributes", "trace"):
                    row[column] = json.dumps(row[column])

        def get_events(_, record_ids=None, **__):
            return pd.DataFrame([
                row
                for row in rows
                if record_ids is None or row["trace"]["trace_id"] in record_ids
            ])

        with mock.patch.object(
            SnowflakeEventTableDB, "_get_events", get_events
        ):
            df, _ = SnowflakeEventTableDB(
                FakeSession()
            ).get_records_and_feedback(app_name="app", **kwargs)
        return sorted(df["record_id"])

    def test_reads_variant_columns_parsed_or_not(self):
        self.assertEqual(self._record_ids(), ["r1", "r2", "r3"])
        self.assertEqual(self._record_ids(as_json=True), ["r1", "r2", "r3"])

    def test_offset_and_limit_page_through_newest_records_first(self):
        self.assertEqual(self._record_ids(limit=2), ["r2", "r3"])
        self.assertEqual(self._record_ids(offset=1, limit=1), ["r2"])
        self.assertEqual(self._record_ids(offset=2), ["r1"])
        self.assertEqual(self._record_ids(offset=2, limit=5), ["r1"])
        self.assertEqual(self._record_ids(offset=3, limit=1), [])

    def test_offset_and_limit_slice_requested_record_ids(self):
        self.assertEqual(
            self._record_ids(record_ids=["r1", "r2", "r3"], offset=1, limit=1),
            ["r2"],
        )

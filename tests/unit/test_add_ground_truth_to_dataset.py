"""Tests for persisting a ground truth dataframe with empty optional cells."""

import io

import pandas as pd
from trulens.core.session import TruSession

from tests.util.otel_test_case import OtelTestCase


class TestAddGroundTruthToDataset(OtelTestCase):
    def _round_trip(self, df):
        session = TruSession()
        session.reset_database()
        session.add_ground_truth_to_dataset("golden", df)
        return session.get_ground_truth("golden").set_index("query")

    def test_empty_csv_cells(self):
        stored = self._round_trip(
            pd.read_csv(
                io.StringIO(
                    "query,query_id,expected_response\n"
                    "first,q1,an answer\n"
                    "second,,\n"
                )
            )
        )

        self.assertEqual(stored.loc["first", "query_id"], "q1")
        self.assertEqual(stored.loc["first", "expected_response"], "an answer")
        self.assertTrue(pd.isna(stored.loc["second", "query_id"]))
        self.assertTrue(pd.isna(stored.loc["second", "expected_response"]))

    def test_rows_without_optional_keys(self):
        stored = self._round_trip(
            pd.DataFrame([
                {
                    "query": "first",
                    "expected_chunks": [{"text": "chunk"}],
                    "meta": {"source": "docs"},
                },
                {"query": "second"},
            ])
        )

        self.assertEqual(
            stored.loc["first", "expected_chunks"], [{"text": "chunk"}]
        )
        self.assertEqual(stored.loc["first", "meta"], {"source": "docs"})
        self.assertFalse(
            isinstance(stored.loc["second", "expected_chunks"], list)
        )

    def test_nullable_string_column(self):
        stored = self._round_trip(
            pd.DataFrame({
                "query": ["first", "second"],
                "expected_response": pd.Series(
                    ["an answer", pd.NA], dtype="string"
                ),
            })
        )

        self.assertTrue(pd.isna(stored.loc["second", "expected_response"]))

    def test_empty_string_is_kept(self):
        stored = self._round_trip(
            pd.DataFrame({"query": ["first"], "expected_response": [""]})
        )

        self.assertEqual(stored.loc["first", "expected_response"], "")


if __name__ == "__main__":
    import unittest

    unittest.main()

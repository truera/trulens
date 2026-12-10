"""Key redaction when an existing app, dataset or ground truth is written again.

`SQLAlchemyDB` serializes a new row with `redact_keys=self.redact_keys`. Writing
the same app, dataset or ground truth again takes an update branch instead, and
that branch has to redact the same way, or a value redacted on the first write
is stored in clear text on the second.
"""

import os
import tempfile
import unittest
from unittest import mock

from trulens.core.database import sqlalchemy as db_sqlalchemy
from trulens.core.schema import app as app_schema
from trulens.core.schema import dataset as dataset_schema
from trulens.core.schema import groundtruth as groundtruth_schema
from trulens.core.utils import keys as key_utils

SECRET = "sk-not-a-real-key"


class TestRedactKeysOnUpdate(unittest.TestCase):
    def setUp(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)

        db_path = os.path.join(tempdir.name, "trulens.sqlite")
        self.db = db_sqlalchemy.SQLAlchemyDB.from_db_url(
            f"sqlite:///{db_path}", redact_keys=True
        )
        self.addCleanup(self.db.engine.dispose)
        self.db.migrate_database()

        patcher = mock.patch.object(key_utils, "values_to_redact", {SECRET})
        patcher.start()
        self.addCleanup(patcher.stop)

        # Redacted by key name and by value respectively.
        self.meta = {"openai_api_key": SECRET, "note": SECRET}
        self.redacted = {
            "openai_api_key": key_utils.REDACTED_VALUE,
            "note": key_utils.REDACTED_VALUE,
        }

    def _app(self) -> app_schema.AppDefinition:
        return app_schema.AppDefinition(
            app_name="support-bot",
            app_version="v1",
            root_class={"name": "App", "module": {"module_name": "app"}},
            app={},
            metadata=self.meta,
        )

    def _ground_truth(self) -> groundtruth_schema.GroundTruth:
        return groundtruth_schema.GroundTruth(
            dataset_id="dataset_1",
            query="what is trulens?",
            meta=self.meta,
        )

    def test_insert_app(self):
        # Constructing the same app again (same name and version) updates it.
        for write in range(2):
            with self.subTest(write=write):
                app_id = self.db.insert_app(self._app())
                self.assertEqual(len(list(self.db.get_apps())), 1)
                self.assertEqual(
                    self.db.get_app(app_id)["metadata"], self.redacted
                )

    def test_insert_dataset(self):
        dataset = dataset_schema.Dataset(name="golden", meta=self.meta)

        for write in range(2):
            with self.subTest(write=write):
                self.db.insert_dataset(dataset)
                stored = self.db.get_datasets()
                self.assertEqual(len(stored), 1)
                self.assertEqual(stored["meta"].iloc[0], self.redacted)

    def test_insert_ground_truth(self):
        for write in range(2):
            with self.subTest(write=write):
                ground_truth_id = self.db.insert_ground_truth(
                    self._ground_truth()
                )
                stored = self.db.get_ground_truth(ground_truth_id)
                self.assertEqual(stored["meta"], self.redacted)

    def test_batch_insert_ground_truth(self):
        for write in range(2):
            with self.subTest(write=write):
                (ground_truth_id,) = self.db.batch_insert_ground_truth([
                    self._ground_truth()
                ])
                stored = self.db.get_ground_truth(ground_truth_id)
                self.assertEqual(stored["meta"], self.redacted)


if __name__ == "__main__":
    unittest.main()

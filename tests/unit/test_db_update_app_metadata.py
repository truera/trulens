"""`SQLAlchemyDB.update_app_metadata` merging nested metadata into an app.

The dashboard's leaderboard writes metadata through this method, with dotted
keys such as `model.temperature` nested into `{"model": {"temperature": ...}}`.
"""

import os
import tempfile
import unittest

from trulens.core.database import sqlalchemy as db_sqlalchemy
from trulens.core.schema import app as app_schema


class TestUpdateAppMetadata(unittest.TestCase):
    def setUp(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)

        db_path = os.path.join(tempdir.name, "trulens.sqlite")
        self.db = db_sqlalchemy.SQLAlchemyDB.from_db_url(f"sqlite:///{db_path}")
        self.addCleanup(self.db.engine.dispose)
        self.db.migrate_database()

    def _insert_app(self, metadata):
        return self.db.insert_app(
            app_schema.AppDefinition(
                app_name="support-bot",
                app_version="v1",
                root_class={"name": "App", "module": {"module_name": "app"}},
                app={},
                metadata=metadata,
            )
        )

    def _metadata(self, app_id):
        return self.db.get_app(app_id)["metadata"]

    def test_nested_update_merges_into_an_existing_dict(self):
        app_id = self._insert_app({"model": {"name": "gpt-4o"}, "team": "a"})

        self.db.update_app_metadata(app_id, {"model": {"temperature": "0.2"}})

        self.assertEqual(
            self._metadata(app_id),
            {"model": {"name": "gpt-4o", "temperature": "0.2"}, "team": "a"},
        )

    def test_nested_update_replaces_a_value_that_is_not_a_dict(self):
        for existing in ["gpt-4o", None, 3]:
            with self.subTest(existing=existing):
                app_id = self._insert_app({"model": existing, "team": "a"})

                self.db.update_app_metadata(
                    app_id, {"model": {"temperature": "0.2"}}
                )

                self.assertEqual(
                    self._metadata(app_id),
                    {"model": {"temperature": "0.2"}, "team": "a"},
                )

    def test_value_replaces_a_nested_dict(self):
        app_id = self._insert_app({"model": {"name": "gpt-4o"}})

        self.db.update_app_metadata(app_id, {"model": "gpt-4.1"})

        self.assertEqual(self._metadata(app_id), {"model": "gpt-4.1"})


if __name__ == "__main__":
    unittest.main()

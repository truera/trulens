from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import json
import logging
from sqlite3 import OperationalError
from typing import (
    Any,
    ClassVar,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)
import uuid
import warnings

import numpy as np
import pandas as pd
import pydantic
from pydantic import Field
import sqlalchemy as sa
from sqlalchemy import Table
from sqlalchemy import inspect
from sqlalchemy.orm import joinedload
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import text as sql_text
from trulens.core.database import base as core_db
from trulens.core.database import exceptions as db_exceptions
from trulens.core.database import migrations as db_migrations
from trulens.core.database import orm as db_orm
from trulens.core.database import utils as db_utils
from trulens.core.database.legacy import migration as legacy_migration
from trulens.core.database.migrations import data as data_migrations
from trulens.core.otel.utils import is_otel_tracing_enabled
from trulens.core.schema import app as app_schema
from trulens.core.schema import base as base_schema
from trulens.core.schema import dataset as dataset_schema
from trulens.core.schema import feedback as feedback_schema
from trulens.core.schema import groundtruth as groundtruth_schema
from trulens.core.schema import prompt as prompt_schema
from trulens.core.schema import record as record_schema
from trulens.core.schema import types as types_schema
from trulens.core.schema.event import Event
from trulens.core.utils import constants as constants_utils
from trulens.core.utils import pyschema as pyschema_utils
from trulens.core.utils import python as python_utils
from trulens.core.utils import serial as serial_utils
from trulens.core.utils import text as text_utils
from trulens.otel.semconv.trace import ErrorAttributes
from trulens.otel.semconv.trace import GenAIAttributes
from trulens.otel.semconv.trace import ResourceAttributes
from trulens.otel.semconv.trace import SpanAttributes

logger = logging.getLogger(__name__)


# Imported for backward compatibility. The Snowflake-specific Alembic impl is
# now registered by the ``trulens-connectors-snowflake`` package; importing
# ``SnowflakeImpl`` from here is preserved as a deprecated alias.
def __getattr__(name):  # pragma: no cover - lightweight back-compat shim
    if name == "SnowflakeImpl":
        try:
            from trulens.connectors.snowflake.sqlalchemy_db import (
                SnowflakeImpl as _SnowflakeImpl,
            )
        except Exception:
            from alembic.ddl.impl import DefaultImpl as _DefaultImpl

            class _SnowflakeImpl(_DefaultImpl):
                __dialect__ = "snowflake"

        return _SnowflakeImpl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class SQLAlchemyDB(core_db.DB):
    """Database implemented using sqlalchemy.

    See abstract class [DB][trulens.core.database.base.DB] for method reference.
    """

    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(
        arbitrary_types_allowed=True
    )

    table_prefix: str = core_db.DEFAULT_DATABASE_PREFIX
    """The prefix to use for all table names.

    [DB][trulens.core.database.base.DB] interface requirement.
    """

    engine_params: dict = Field(default_factory=dict)
    """SQLAlchemy-related engine params."""

    session_params: dict = Field(default_factory=dict)
    """SQLAlchemy-related session."""

    engine: Optional[sa.Engine] = None
    """SQLAlchemy engine."""

    session: Optional[sessionmaker] = None
    """SQLAlchemy session(maker)."""

    orm: Type[db_orm.ORM]
    """Container of all the ORM classes for this database.

    This should be set to a subclass of
    [ORM][trulens.core.database.orm.ORM] upon initialization.
    """

    def __str__(self) -> str:
        """Relatively concise identifier string for this instance."""

        if self.engine is None:
            return "SQLAlchemyDB(no engine)"

        return f"SQLAlchemyDB({self.engine.url.database})"

    # for DB's WithIdentString mixin
    def _ident_str(self) -> str:
        """Even more concise identifier string than __str__."""

        if self.engine is None:
            return "(no engine)"

        if self.engine.url.database is None:
            return f"{self.engine.url.drivername} db"

        return self.engine.url.database

    def __init__(
        self,
        redact_keys: bool = core_db.DEFAULT_DATABASE_REDACT_KEYS,
        table_prefix: str = core_db.DEFAULT_DATABASE_PREFIX,
        **kwargs: Dict[str, Any],
    ):
        super().__init__(
            redact_keys=redact_keys,
            table_prefix=table_prefix,
            orm=db_orm.make_orm_for_prefix(table_prefix=table_prefix),
            **kwargs,
        )
        self._reload_engine()
        if db_utils.is_memory_sqlite(self.engine):
            warnings.warn(
                UserWarning(
                    "SQLite in-memory may not be threadsafe. "
                    "See https://www.sqlite.org/threadsafe.html"
                ),
                stacklevel=2,
            )

    def _reload_engine(self):
        if self.engine is None:
            self._apply_engine_param_overrides()
            self.engine = sa.create_engine(**self.engine_params)
        self.session = sessionmaker(self.engine, **self.session_params)

    def _apply_engine_param_overrides(self) -> None:
        """Hook for subclasses to mutate ``self.engine_params`` before an
        engine is constructed. Default is a no-op."""
        return None

    def _needs_null_feedback_hack(self, feedback_result: Any) -> bool:
        """Hook for subclasses that cannot bind a None qmark to nullable
        numeric columns on INSERT/UPDATE. Default: never use the workaround."""
        return False

    def _latency_expr(self) -> Any:
        """Hook for subclasses to provide a dialect-specific latency
        expression (averaged record latency in seconds). The default covers
        SQLite via ``julianday`` and Postgres via ``epoch``."""
        dialect = self.engine.dialect.name
        if dialect == "postgresql":
            return sa.func.avg(
                sa.extract(
                    "epoch",
                    sa.cast(self.orm.Event.timestamp, sa.DateTime)
                    - sa.cast(self.orm.Event.start_timestamp, sa.DateTime),
                )
            )
        return sa.func.avg(
            sa.func.julianday(self.orm.Event.timestamp) * 86400
            - sa.func.julianday(self.orm.Event.start_timestamp) * 86400
        )

    def _latency_seconds_expr(self) -> Any:
        """Return record latency in seconds without aggregation."""
        if self.engine.dialect.name == "postgresql":
            return sa.extract(
                "epoch",
                sa.cast(self.orm.Event.timestamp, sa.DateTime)
                - sa.cast(self.orm.Event.start_timestamp, sa.DateTime),
            )
        return (
            sa.func.julianday(self.orm.Event.timestamp) * 86400
            - sa.func.julianday(self.orm.Event.start_timestamp) * 86400
        )

    def _json_path_expr(self, column_obj: Any, path: str) -> Any:
        """Build a SQL expression that extracts ``path`` from a JSON column.
        Default covers SQLite/MySQL/Postgres. Subclasses override for other
        dialects (e.g. Snowflake)."""
        dialect = self.engine.dialect.name
        if dialect == "postgresql":
            return sa.func.json_extract_path_text(column_obj, path)
        # SQLite and MySQL use json_extract with JSONPath syntax.
        return sa.func.json_extract(column_obj, f'$."{path}"')

    def _time_bucket_expr(self, bucket: str) -> Any:
        """Return a portable day or week bucket expression."""
        if bucket not in ("day", "week"):
            raise ValueError("bucket must be 'day' or 'week'")
        if self.engine.dialect.name == "postgresql":
            return sa.func.date_trunc(bucket, self.orm.Event.start_timestamp)
        if bucket == "day":
            return sa.func.strftime(
                "%Y-%m-%d 00:00:00", self.orm.Event.start_timestamp
            )
        weekday = sa.cast(
            sa.func.strftime("%w", self.orm.Event.start_timestamp), sa.Integer
        )
        return sa.func.date(
            self.orm.Event.start_timestamp,
            sa.func.printf("-%d days", (weekday + 6) % 7),
        )

    @classmethod
    def from_tru_args(
        cls,
        database_url: Optional[str] = None,
        database_engine: Optional[sa.Engine] = None,
        database_redact_keys: Optional[
            bool
        ] = core_db.DEFAULT_DATABASE_REDACT_KEYS,
        database_prefix: Optional[str] = core_db.DEFAULT_DATABASE_PREFIX,
        **kwargs: Dict[str, Any],
    ) -> SQLAlchemyDB:
        """Process database-related configuration provided to the [Tru][trulens.core.session.TruSession] class to
        create a database.

        Emits warnings if appropriate.
        """

        if "table_prefix" not in kwargs:
            kwargs["table_prefix"] = database_prefix

        if "redact_keys" not in kwargs:
            kwargs["redact_keys"] = database_redact_keys

        if database_engine is not None:
            new_db: core_db.DB = SQLAlchemyDB.from_db_engine(
                database_engine, **kwargs
            )
        else:
            if database_url is None:
                database_url = f"sqlite:///{core_db.DEFAULT_DATABASE_FILE}"
            new_db: core_db.DB = SQLAlchemyDB.from_db_url(
                database_url, **kwargs
            )

        logger.info(
            "%s Initialized with db url %s ."
            % (text_utils.UNICODE_SQUID, new_db.engine.url)
        )

        return new_db

    @classmethod
    def from_db_url(cls, url: str, **kwargs: Dict[str, Any]) -> SQLAlchemyDB:
        """
        Create a database for the given url.

        Args:
            url: The database url. This includes database type.

            kwargs: Additional arguments to pass to the database constructor.

        Returns:
            A database instance.
        """

        # Params needed for https://github.com/truera/trulens/issues/470
        # Params are from
        # https://stackoverflow.com/questions/55457069/how-to-fix-operationalerror-psycopg2-operationalerror-server-closed-the-conn

        default_engine_params = {
            "url": url,
            "pool_size": 10,
            "pool_recycle": 300,
            "pool_pre_ping": True,
        }

        if not db_utils.is_memory_sqlite(url=url):
            # These params cannot be given to memory-based sqlite engine.
            default_engine_params["max_overflow"] = 2
            default_engine_params["pool_use_lifo"] = True

        if "engine_params" in kwargs:
            for k, v in default_engine_params.items():
                if k not in kwargs["engine_params"]:
                    kwargs["engine_params"][k] = v
        else:
            kwargs["engine_params"] = default_engine_params

        return cls(**kwargs)

    @classmethod
    def from_db_engine(
        cls, engine: sa.Engine, **kwargs: Dict[str, Any]
    ) -> SQLAlchemyDB:
        """
        Create a database for the given engine.
        Args:
            engine: The database engine.
            kwargs: Additional arguments to pass to the database constructor.
        Returns:
            A database instance.
        """

        return cls(engine=engine, **kwargs)

    def check_db_revision(self):
        """See
        [DB.check_db_revision][trulens.core.database.base.DB.check_db_revision]."""

        if self.engine is None:
            raise ValueError("Database engine not initialized.")

        db_utils.check_db_revision(self.engine, self.table_prefix)

    def get_db_revision(self) -> Optional[str]:
        if self.engine is None:
            raise ValueError("Database engine not initialized.")
        return db_migrations.get_current_db_revision(
            self.engine, self.table_prefix
        )

    def migrate_database(self, prior_prefix: Optional[str] = None):
        """See [DB.migrate_database][trulens.core.database.base.DB.migrate_database]."""

        if self.engine is None:
            raise ValueError("Database engine not initialized.")

        try:
            # Expect to get the the behind exception.
            db_utils.check_db_revision(
                self.engine, prefix=self.table_prefix, prior_prefix=prior_prefix
            )

            # If we get here, our db revision does not need upgrade.
            logger.warning("Database does not need migration.")

        except db_exceptions.DatabaseVersionException as e:
            if e.reason == db_exceptions.DatabaseVersionException.Reason.BEHIND:
                revisions = db_migrations.DbRevisions.load(self.engine)
                from_version = revisions.current
                ### SCHEMA MIGRATION ###
                if db_utils.is_legacy_sqlite(self.engine):
                    raise RuntimeError(
                        "Migrating legacy sqlite database is no longer supported. "
                        "A database reset is required. This will delete all existing data: "
                        "`TruSession.reset_database()`."
                    ) from e

                else:
                    ## TODO Create backups here. This is not sqlalchemy's strong suit: https://stackoverflow.com/questions/56990946/how-to-backup-up-a-sqlalchmey-database
                    ### We might allow migrate_database to take a backup url (and suggest user to supply if not supplied ala `TruSession().migrate_database(backup_db_url="...")`)
                    ### We might try copy_database as a backup, but it would need to automatically handle clearing the db, and also current implementation requires migrate to run first.
                    ### A valid backup would need to be able to copy an old version, not the newest version
                    db_migrations.upgrade_db(
                        self.engine, revision="head", prefix=self.table_prefix
                    )

                self._reload_engine()  # let sqlalchemy recognize the migrated schema

                ### DATA MIGRATION ###
                data_migrations.data_migrate(self, from_version)
                return

            elif (
                e.reason == db_exceptions.DatabaseVersionException.Reason.AHEAD
            ):
                # Rethrow the ahead message suggesting to upgrade trulens.
                raise e

            elif (
                e.reason
                == db_exceptions.DatabaseVersionException.Reason.RECONFIGURED
            ):
                # Rename table to change prefix.

                prior_prefix = e.prior_prefix

                logger.warning(
                    'Renaming tables from prefix "%s" to "%s".',
                    prior_prefix,
                    self.table_prefix,
                )
                # logger.warning("Please ignore these warnings: \"SAWarning: This declarative base already contains...\"")

                with self.engine.connect() as c:
                    for table_name in ["alembic_version"] + [
                        c._table_base_name
                        for c in self.orm.registry.values()
                        if hasattr(c, "_table_base_name")
                    ]:
                        old_version_table = f"{prior_prefix}{table_name}"
                        new_version_table = f"{self.table_prefix}{table_name}"

                        logger.warning(
                            "  %s -> %s", old_version_table, new_version_table
                        )

                        c.execute(
                            sql_text(
                                """ALTER TABLE %s RENAME TO %s;"""
                                % (old_version_table, new_version_table)
                            )
                        )

            else:
                # TODO: better message here for unhandled cases?
                raise e

    def reset_database(self):
        """See [DB.reset_database][trulens.core.database.base.DB.reset_database]."""

        # meta = MetaData()
        meta = self.orm.metadata

        tables = [
            Table(f"{self.table_prefix}alembic_version", self.orm.metadata)
        ] + [
            c.__table__
            for c in self.orm.registry.values()
            if hasattr(c, "__table__")
        ]
        meta.drop_all(bind=self.engine, tables=tables)

        self.migrate_database()

    def insert_record(
        self, record: record_schema.Record
    ) -> types_schema.RecordID:
        """See [DB.insert_record][trulens.core.database.base.DB.insert_record]."""
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")
        # TODO: thread safety

        _rec = self.orm.Record.parse(record, redact_keys=self.redact_keys)
        with self.session.begin() as session:
            if (
                session
                .query(self.orm.Record)
                .filter_by(record_id=record.record_id)
                .first()
            ):
                session.merge(_rec)  # update existing
            else:
                session.merge(_rec)  # add new record # .add was not thread safe

            logger.info(
                "%s added record %s", text_utils.UNICODE_CHECK, _rec.record_id
            )

            return _rec.record_id

    def batch_insert_record(
        self, records: List[record_schema.Record]
    ) -> List[types_schema.RecordID]:
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")
        """See [DB.batch_insert_record][trulens.core.database.base.DB.batch_insert_record]."""
        with self.session.begin() as session:
            records_list = [
                self.orm.Record.parse(r, redact_keys=self.redact_keys)
                for r in records
            ]
            session.add_all(records_list)
            logger.info(f"{text_utils.UNICODE_CHECK} added record batch")
            # return record ids from orm objects
            return [r.record_id for r in records_list]

    def get_app(
        self, app_id: types_schema.AppID
    ) -> Optional[serial_utils.JSONized]:
        """See [DB.get_app][trulens.core.database.base.DB.get_app]."""

        with self.session.begin() as session:
            if (
                _app := session
                .query(self.orm.AppDefinition)
                .filter_by(app_id=app_id)
                .first()
            ):
                return json.loads(_app.app_json)

    def update_app_metadata(
        self, app_id: types_schema.AppID, metadata: Dict[str, Any]
    ) -> Optional[app_schema.AppDefinition]:
        """See [DB.update_app_metadata][trulens.core.database.base.DB.update_app_metadata]."""

        def nested_update(metadata: dict, update: dict):
            for k, v in update.items():
                if isinstance(v, dict) and k in metadata:
                    nested_update(metadata[k], v)
                else:
                    metadata[k] = v

        with self.session.begin() as session:
            if (
                _app := session
                .query(self.orm.AppDefinition)
                .filter_by(app_id=app_id)
                .first()
            ):
                app_json = json.loads(_app.app_json)
                if "metadata" not in app_json:
                    app_json["metadata"] = {}
                nested_update(app_json["metadata"], metadata)
                _app.app_json = json.dumps(app_json)

    def get_apps(
        self, app_name: Optional[types_schema.AppName] = None
    ) -> Iterable[serial_utils.JSON]:
        """See [DB.get_apps][trulens.core.database.base.DB.get_apps]."""

        with self.session.begin() as session:
            q = sa.select(self.orm.AppDefinition)
            if app_name:
                q = q.filter_by(app_name=app_name)
            app_defs = (row[0] for row in session.execute(q))
            for _app in app_defs:
                yield json.loads(_app.app_json)

    def insert_app(self, app: app_schema.AppDefinition) -> types_schema.AppID:
        """See [DB.insert_app][trulens.core.database.base.DB.insert_app]."""

        # TODO: thread safety

        with self.session.begin() as session:
            if (
                _app := session
                .query(self.orm.AppDefinition)
                .filter_by(app_id=app.app_id)
                .first()
            ):
                _app.app_json = app.model_dump_json()
            else:
                _app = self.orm.AppDefinition.parse(
                    app, redact_keys=self.redact_keys
                )
                session.merge(_app)  # .add was not thread safe

            logger.info(
                "%s added app %s", text_utils.UNICODE_CHECK, _app.app_id
            )

            return _app.app_id

    def delete_app(self, app_id: types_schema.AppID) -> None:
        """
        Deletes an app from the database based on its app_id.

        Args:
            app_id (schema.AppID): The unique identifier of the app to be deleted.
        """
        with self.session.begin() as session:
            _app = (
                session
                .query(self.orm.AppDefinition)
                .filter_by(app_id=app_id)
                .first()
            )
            if _app:
                session.delete(_app)
                logger.info(f"{text_utils.UNICODE_CHECK} deleted app {app_id}")
            else:
                logger.warning(f"App {app_id} not found for deletion.")

    def insert_feedback_definition(
        self, feedback_definition: feedback_schema.FeedbackDefinition
    ) -> types_schema.FeedbackDefinitionID:
        """See [DB.insert_feedback_definition][trulens.core.database.base.DB.insert_feedback_definition]."""

        # TODO: thread safety

        with self.session.begin() as session:
            if (
                _fb_def := session
                .query(self.orm.FeedbackDefinition)
                .filter_by(
                    feedback_definition_id=feedback_definition.feedback_definition_id
                )
                .first()
            ):
                _fb_def.feedback_json = self.orm.FeedbackDefinition.parse(
                    feedback_definition, redact_keys=self.redact_keys
                ).feedback_json
            else:
                _fb_def = self.orm.FeedbackDefinition.parse(
                    feedback_definition, redact_keys=self.redact_keys
                )
                session.merge(_fb_def)  # .add was not thread safe

            logger.info(
                "%s added feedback definition %s",
                text_utils.UNICODE_CHECK,
                _fb_def.feedback_definition_id,
            )

            return _fb_def.feedback_definition_id

    def get_feedback_defs(
        self,
        feedback_definition_id: Optional[
            types_schema.FeedbackDefinitionID
        ] = None,
    ) -> pd.DataFrame:
        """See [DB.get_feedback_defs][trulens.core.database.base.DB.get_feedback_defs]."""

        with self.session.begin() as session:
            q = sa.select(self.orm.FeedbackDefinition)
            if feedback_definition_id:
                q = q.filter_by(feedback_definition_id=feedback_definition_id)
            fb_defs = (row[0] for row in session.execute(q))
            return pd.DataFrame(
                data=(
                    (fb.feedback_definition_id, json.loads(fb.feedback_json))
                    for fb in fb_defs
                ),
                columns=["feedback_definition_id", "feedback_json"],
            )

    def insert_feedback(
        self, feedback_result: feedback_schema.FeedbackResult
    ) -> types_schema.FeedbackResultID:
        """See [DB.insert_feedback][trulens.core.database.base.DB.insert_feedback]."""
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")

        # TODO: thread safety

        _feedback_result = self.orm.FeedbackResult.parse(
            feedback_result, redact_keys=self.redact_keys
        )
        with self.session.begin() as session:
            # Some dialects (e.g. the Snowflake stored-procedure connector)
            # cannot bind a None qmark to nullable numeric columns on
            # INSERT/UPDATE. Subclasses override
            # ``_needs_null_feedback_hack`` to enable a two-step workaround.
            use_snowflake_hack = self._needs_null_feedback_hack(
                _feedback_result
            )
            if not use_snowflake_hack:
                session.merge(_feedback_result)
            else:
                _feedback_result.result = -1
                session.merge(_feedback_result)
                _feedback_result.result = None
                session.flush()  # Ensure the merge is executed before the update.
                session.execute(
                    sql_text(
                        """
                    UPDATE trulens_feedbacks
                    SET result=NULL
                    WHERE trulens_feedbacks.feedback_result_id = :feedback_result_id
                        """.replace("\n", " ")
                    ),
                    {"feedback_result_id": feedback_result.feedback_result_id},
                )
                session.flush()

            status = feedback_schema.FeedbackResultStatus(
                _feedback_result.status
            )

            if status == feedback_schema.FeedbackResultStatus.DONE:
                icon = text_utils.UNICODE_CHECK
            elif status == feedback_schema.FeedbackResultStatus.RUNNING:
                icon = text_utils.UNICODE_HOURGLASS
            elif status == feedback_schema.FeedbackResultStatus.NONE:
                icon = text_utils.UNICODE_CLOCK
            elif status == feedback_schema.FeedbackResultStatus.FAILED:
                icon = text_utils.UNICODE_STOP
            else:
                icon = "???"

            logger.info(
                "%s feedback result %s %s %s",
                icon,
                _feedback_result.name,
                status.name,
                _feedback_result.feedback_result_id,
            )

            return _feedback_result.feedback_result_id

    def batch_insert_feedback(
        self, feedback_results: List[feedback_schema.FeedbackResult]
    ) -> List[types_schema.FeedbackResultID]:
        """See [DB.batch_insert_feedback][trulens.core.database.base.DB.batch_insert_feedback]."""
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")
        # Some dialects need each NULL-result row to take the slow per-row path
        # (see ``_needs_null_feedback_hack``).
        if any(
            self._needs_null_feedback_hack(curr) for curr in feedback_results
        ):
            ret = []
            for curr in feedback_results:
                ret.append(self.insert_feedback(curr))
            return ret
        with self.session.begin() as session:
            feedback_results_list = [
                self.orm.FeedbackResult.parse(f, redact_keys=self.redact_keys)
                for f in feedback_results
            ]
            session.add_all(feedback_results_list)
            return [f.feedback_result_id for f in feedback_results_list]

    def _feedback_query(
        self,
        count_by_status: bool = False,
        shuffle: bool = False,
        record_id: Optional[types_schema.RecordID] = None,
        feedback_result_id: Optional[types_schema.FeedbackResultID] = None,
        feedback_definition_id: Optional[
            types_schema.FeedbackDefinitionID
        ] = None,
        status: Optional[
            Union[
                feedback_schema.FeedbackResultStatus,
                Sequence[feedback_schema.FeedbackResultStatus],
            ]
        ] = None,
        last_ts_before: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
        run_location: Optional[feedback_schema.FeedbackRunLocation] = None,
    ):
        if count_by_status:
            q = sa.select(
                self.orm.FeedbackResult.status,
                sa.func.count(self.orm.FeedbackResult.feedback_result_id),
            ).group_by(self.orm.FeedbackResult.status)
        else:
            q = sa.select(self.orm.FeedbackResult)

        if record_id:
            q = q.filter_by(record_id=record_id)

        if feedback_result_id:
            q = q.filter_by(feedback_result_id=feedback_result_id)

        if feedback_definition_id:
            q = q.filter_by(feedback_definition_id=feedback_definition_id)

        if (
            run_location is None
            or run_location == feedback_schema.FeedbackRunLocation.IN_APP
        ):
            # For legacy reasons, we handle the IN_APP and NULL/None case as the same.
            q = q.filter(
                sa.or_(
                    self.orm.FeedbackDefinition.run_location.is_(None),
                    self.orm.FeedbackDefinition.run_location
                    == feedback_schema.FeedbackRunLocation.IN_APP.value,
                )
            )
        else:
            q = q.filter(
                self.orm.FeedbackDefinition.run_location == run_location.value
            )
        q = q.filter(
            self.orm.FeedbackResult.feedback_definition_id
            == self.orm.FeedbackDefinition.feedback_definition_id
        )

        if status:
            if isinstance(status, feedback_schema.FeedbackResultStatus):
                status = [status]
            q = q.filter(
                self.orm.FeedbackResult.status.in_([s.value for s in status])
            )
        if last_ts_before:
            q = q.filter(
                self.orm.FeedbackResult.last_ts < last_ts_before.timestamp()
            )

        if offset is not None:
            q = q.offset(offset)

        if limit is not None:
            q = q.limit(limit)

        if shuffle:
            q = q.order_by(sa.func.random())

        return q

    def get_feedback_count_by_status(
        self,
        record_id: Optional[types_schema.RecordID] = None,
        feedback_result_id: Optional[types_schema.FeedbackResultID] = None,
        feedback_definition_id: Optional[
            types_schema.FeedbackDefinitionID
        ] = None,
        status: Optional[
            Union[
                feedback_schema.FeedbackResultStatus,
                Sequence[feedback_schema.FeedbackResultStatus],
            ]
        ] = None,
        last_ts_before: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
        shuffle: bool = False,
        run_location: Optional[feedback_schema.FeedbackRunLocation] = None,
    ) -> Dict[feedback_schema.FeedbackResultStatus, int]:
        """See [DB.get_feedback_count_by_status][trulens.core.database.base.DB.get_feedback_count_by_status]."""
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")
        with self.session.begin() as session:
            q = self._feedback_query(
                count_by_status=True,
                **python_utils.locals_except("self", "session"),
            )
            results = session.execute(q)

            return {
                feedback_schema.FeedbackResultStatus(row[0]): row[1]
                for row in results
            }

    def get_feedback(
        self,
        record_id: Optional[types_schema.RecordID] = None,
        feedback_result_id: Optional[types_schema.FeedbackResultID] = None,
        feedback_definition_id: Optional[
            types_schema.FeedbackDefinitionID
        ] = None,
        status: Optional[
            Union[
                feedback_schema.FeedbackResultStatus,
                Sequence[feedback_schema.FeedbackResultStatus],
            ]
        ] = None,
        last_ts_before: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
        shuffle: Optional[bool] = False,
        run_location: Optional[feedback_schema.FeedbackRunLocation] = None,
    ) -> pd.DataFrame:
        """See [DB.get_feedback][trulens.core.database.base.DB.get_feedback]."""
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")
        with self.session.begin() as session:
            q = self._feedback_query(
                **python_utils.locals_except("self", "session")
            )

            results = (row[0] for row in session.execute(q))

            return _extract_feedback_results(results)

    @staticmethod
    def _avg_score_excluding_sentinel(score_col: sa.Column) -> sa.Column:
        """Average *score_col*, ignoring rows holding the unparsable sentinel.

        A judge that returns nothing parseable stores
        [UNPARSABLE_SCORE][trulens.core.utils.constants.UNPARSABLE_SCORE]
        (-1.0) as its result. Averaging that in disguises a judge failure as a
        mediocre metric: three stored scores of `1.0, 1.0, -1.0` reported
        `0.33` instead of `1.0`. `BatchEvaluator._aggregate_scores` filters the
        same sentinel out before aggregating; the leaderboard aggregates need
        the same treatment so both surfaces agree.

        The value comes from `trulens.core.utils.constants` rather than from
        `trulens.feedback.llm_provider` because `trulens.feedback` is optional
        and `trulens.core` installs without it.

        Only the sentinel is filtered. A genuine negative score, such as `-0.5`
        for a penalty metric, is still averaged in.

        If every score for a metric is a sentinel then no parsable score is
        left to average, and the sentinel itself is reported rather than NULL,
        so the failure stays visible in the leaderboard instead of leaving the
        column blank.

        Args:
            score_col: The score column to average.

        Returns:
            A SQLAlchemy column expression yielding the average of the parsable
            scores, or the sentinel when there are none.
        """
        unparsable = constants_utils.UNPARSABLE_SCORE
        # AVG ignores NULLs, so mapping the sentinel to NULL excludes just
        # those rows while leaving every other score to be averaged.
        parsable = sa.case((score_col != unparsable, score_col))
        return sa.func.coalesce(
            sa.func.avg(parsable), sa.literal(unparsable, sa.Float)
        )

    def _json_extract_otel(self, column: str, path: str) -> sa.Column:
        """Helper function to extract JSON values from a JSON column in the Event table.

        Args:
            column: The name of the JSON column to extract from (e.g. 'record_attributes', 'record', etc.)
            path: The JSON path to extract from the column

        Returns:
            A SQLAlchemy column expression that extracts the value at the given path

        Raises:
            ValueError: If the column doesn't exist or is not a JSON column
        """
        if not hasattr(self.orm.Event, column):
            raise ValueError(f"Column {column} not found in Event table")

        column_obj = getattr(self.orm.Event, column)
        if not isinstance(column_obj.type, sa.JSON):
            raise ValueError(f"Column {column} is not a JSON column")

        return self._json_path_expr(column_obj, path)

    def _get_paginated_record_ids_otel(
        self,
        app_ids: Optional[List[str]] = None,
        app_name: Optional[types_schema.AppName] = None,
        app_version: Optional[types_schema.AppVersion] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
        run_name: Optional[types_schema.RunName] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> sa.Select:
        """Get a paginated query for record IDs from the OTEL event table.

        Args:
            app_ids: List of app IDs to filter by. Defaults to None.
            app_name: App name to filter by. Defaults to None.
            app_version: App version to filter by. Defaults to None.
            app_versions: List of app versions to filter by. Defaults to None.
            run_name: Run name to filter by. Defaults to None.
            offset: Offset for pagination. Defaults to None.
            limit: Limit for pagination. Defaults to None.

        Returns:
            A SQLAlchemy select statement for record IDs with pagination applied.
        """

        # Base select statement for record IDs and timestamps
        stmt = sa.select(
            self._json_extract_otel(
                "record_attributes", SpanAttributes.RECORD_ID
            ).label("record_id"),
            sa.func.min(self.orm.Event.start_timestamp).label(
                "min_start_timestamp"
            ),
        )

        # Common conditions for filtering
        conditions = [
            # Filter for record_root span type events
            self._json_extract_otel(
                "record_attributes", SpanAttributes.SPAN_TYPE
            )
            == SpanAttributes.SpanType.RECORD_ROOT.value,
            # Filter out NULL and empty record IDs
            self._json_extract_otel(
                "record_attributes", SpanAttributes.RECORD_ID
            ).isnot(None),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.RECORD_ID
            )
            != "",
        ]

        # Add app_name filter if provided
        if app_name:
            app_name_expr = self._json_extract_otel(
                "resource_attributes", ResourceAttributes.APP_NAME
            )
            conditions.append(app_name_expr == app_name)

        if app_version:
            app_version_expr = self._json_extract_otel(
                "resource_attributes", ResourceAttributes.APP_VERSION
            )
            conditions.append(app_version_expr == app_version)

        if app_versions:
            app_version_expr = self._json_extract_otel(
                "resource_attributes", ResourceAttributes.APP_VERSION
            )
            conditions.append(app_version_expr.in_(app_versions))

        if app_ids:
            app_id_expr = self._json_extract_otel(
                "resource_attributes", ResourceAttributes.APP_ID
            )
            conditions.append(
                sa.or_(
                    app_id_expr.in_(app_ids),
                    app_id_expr.is_(None),
                    app_id_expr == "",
                )
            )

        if run_name:
            run_name_expr = self._json_extract_otel(
                "record_attributes", SpanAttributes.RUN_NAME
            )
            conditions.append(run_name_expr == run_name)
        if start_time is not None:
            conditions.append(self.orm.Event.start_timestamp >= start_time)
        if end_time is not None:
            conditions.append(self.orm.Event.start_timestamp < end_time)

        # Apply all conditions
        stmt = stmt.where(sa.and_(*conditions))

        # Group by record_id to get unique records
        stmt = stmt.group_by("record_id")

        # Order by timestamp descending (newest first)
        stmt = stmt.order_by(
            sa.desc("min_start_timestamp"), sa.text("record_id")
        )

        # Apply pagination
        if limit is not None:
            stmt = stmt.limit(limit)
        if offset is not None:
            stmt = stmt.offset(offset)

        return stmt

    def _expand_conversation_record_ids_otel(
        self, session, matched_record_ids: List[types_schema.RecordID]
    ) -> List[types_schema.RecordID]:
        record_id_expr = self._json_extract_otel(
            "record_attributes", SpanAttributes.RECORD_ID
        )
        conversation_expr = self._json_extract_otel(
            "record_attributes", SpanAttributes.CONVERSATION_ID
        )
        app_name_expr = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_NAME
        )
        version_expr = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_VERSION
        )
        root_condition = (
            self._json_extract_otel(
                "record_attributes", SpanAttributes.SPAN_TYPE
            )
            == SpanAttributes.SpanType.RECORD_ROOT.value
        )
        matched_rows = session.execute(
            sa.select(
                record_id_expr, conversation_expr, app_name_expr, version_expr
            ).where(root_condition, record_id_expr.in_(matched_record_ids))
        ).all()
        conversation_keys = {
            (row[2], row[3], row[1])
            for row in matched_rows
            if row[1] not in (None, "")
        }
        expanded = set(matched_record_ids)
        if conversation_keys:
            conditions = [
                sa.and_(
                    app_name_expr == app_name,
                    version_expr == version,
                    conversation_expr == conversation_id,
                )
                for app_name, version, conversation_id in conversation_keys
            ]
            expanded.update(
                session.execute(
                    sa.select(record_id_expr).where(
                        root_condition, sa.or_(*conditions)
                    )
                ).scalars()
            )
        return list(expanded)

    def _get_records_and_feedback_otel(
        self,
        app_ids: Optional[List[str]] = None,
        app_name: Optional[types_schema.AppName] = None,
        app_version: Optional[types_schema.AppVersion] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
        run_name: Optional[types_schema.RunName] = None,
        record_ids: Optional[List[types_schema.RecordID]] = None,
        matched_record_ids: Optional[List[types_schema.RecordID]] = None,
        include_conversation_context: bool = False,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, Sequence[str]]:
        """Get records and feedback from the OTEL event table.

        This method builds a records dataframe from the EVENT table that mirrors
        the structure of the pre-OTEL ORM's get_records_and_feedback method.

        Args:
            app_ids: List of app IDs to filter by. Defaults to None.
            app_name: App name to filter by. Defaults to None.
            app_version: App version to filter by. Defaults to None.
            app_versions: List of app versions to filter by. Defaults to None.
            run_name: Run name to filter by. Defaults to None.
            record_ids: List of record IDs to filter by. Defaults to None.
            offset: Offset for pagination. Defaults to None.
            limit: Limit for pagination. Defaults to None.

        Returns:
            A tuple of (records dataframe, feedback column names).
        """
        with self.session.begin() as session:
            if matched_record_ids is not None:
                record_ids = matched_record_ids
            if include_conversation_context and matched_record_ids:
                record_ids = self._expand_conversation_record_ids_otel(
                    session, matched_record_ids
                )
            # Get paginated record IDs
            if record_ids is None:
                record_id_subquery = self._get_paginated_record_ids_otel(
                    app_ids=app_ids,
                    app_name=app_name,
                    app_version=app_version,
                    app_versions=app_versions,
                    run_name=run_name,
                    start_time=start_time,
                    end_time=end_time,
                    offset=offset,
                    limit=limit,
                )
                record_ids_sql = sa.select(
                    record_id_subquery.subquery().c.record_id
                )
            else:
                record_ids_sql = record_ids[
                    offset or 0 : (offset or 0) + limit
                    if limit is not None
                    else None
                ]

            # Now get all events for those record IDs
            stmt = sa.select(self.orm.Event).where(
                self._json_extract_otel(
                    "record_attributes", SpanAttributes.RECORD_ID
                ).in_(record_ids_sql)
            )

            # Execute query
            events = session.execute(stmt).scalars().all()
            result, feedback_columns = (
                self._get_records_and_feedback_otel_from_events(
                    events=events,
                    app_ids=app_ids,
                    app_name=app_name,
                )
            )
            result["is_match"] = result["record_id"].isin(
                matched_record_ids or result["record_id"]
            )
            return result, feedback_columns

    def _build_otel_conditions(
        self,
        span_type: Optional[str],
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
    ) -> list:
        conditions = [
            self._json_extract_otel(
                "record_attributes", SpanAttributes.RECORD_ID
            ).isnot(None),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.RECORD_ID
            )
            != "",
        ]
        if span_type is not None:
            conditions.append(
                self._json_extract_otel(
                    "record_attributes", SpanAttributes.SPAN_TYPE
                )
                == span_type
            )
        if app_name:
            conditions.append(
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_NAME
                )
                == app_name
            )
        if app_versions:
            conditions.append(
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_VERSION
                ).in_(app_versions)
            )
        return conditions

    def _build_otel_app_cost_conditions(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
    ) -> list:
        """Conditions selecting the spans whose cost counts as app cost.

        Providers and client hooks write cost on child spans (GENERATION,
        AGENT, ...), not on the RECORD_ROOT. Like the records view, a record's
        cost is the sum over all of its spans except evaluation spans, whose
        cost is reported separately as eval cost.
        """
        span_type_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.SPAN_TYPE
        )
        conditions = self._build_otel_conditions(
            None, app_name=app_name, app_versions=app_versions
        )
        conditions.append(
            sa.or_(
                span_type_col.is_(None),
                span_type_col.notin_([
                    SpanAttributes.SpanType.EVAL.value,
                    SpanAttributes.SpanType.EVAL_ROOT.value,
                    SpanAttributes.SpanType.EVAL_DECISION.value,
                ]),
            )
        )
        return conditions

    def _get_leaderboard_aggregates_otel(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        app_name_col = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_NAME
        ).label("app_name")
        app_version_col = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_VERSION
        ).label("app_version")
        app_id_col = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_ID
        ).label("app_id")
        record_id_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.RECORD_ID
        )
        cost_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.COST.COST
        )
        currency_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.COST.CURRENCY
        )
        tokens_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.COST.NUM_TOKENS
        )

        record_root_conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.RECORD_ROOT.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        latency_expr = self._latency_expr()
        recent_cutoff = datetime.now(timezone.utc).replace(
            tzinfo=None
        ) - timedelta(days=7)

        base_stmt = (
            sa
            .select(
                app_name_col,
                app_version_col,
                app_id_col,
                sa.func.count(sa.distinct(record_id_col)).label("Records"),
                sa.func.sum(
                    sa.case(
                        (self.orm.Event.start_timestamp >= recent_cutoff, 1),
                        else_=0,
                    )
                ).label("Recent Records"),
                sa.func.max(self.orm.Event.start_timestamp).label(
                    "Latest Record Timestamp"
                ),
                latency_expr.label("Average Latency (s)"),
            )
            .where(sa.and_(*record_root_conditions))
            .group_by(
                sa.text("app_name"),
                sa.text("app_version"),
                sa.text("app_id"),
            )
        )

        # Cost lives on child spans, so it is summed over every non-eval span
        # of each record rather than over the RECORD_ROOT spans above. A
        # missing currency counts as USD, as in the records view.
        cost_conditions = self._build_otel_app_cost_conditions(
            app_name=app_name,
            app_versions=app_versions,
        )
        cost_expr = sa.cast(
            sa.func.coalesce(cost_col, sa.literal("0")), sa.Float
        )
        cost_stmt = (
            sa
            .select(
                app_name_col,
                app_version_col,
                app_id_col,
                # Sum cost per currency rather than summing every record's cost
                # into one number and labelling it with whichever currency
                # sorts last. Mixing currencies in a single total is wrong and
                # is what Cost.__add__ refuses to do.
                sa.func.sum(
                    sa.case(
                        (
                            sa.func.coalesce(currency_col, sa.literal("USD"))
                            == sa.literal("USD"),
                            cost_expr,
                        ),
                        else_=0.0,
                    )
                ).label("Total Cost (USD)"),
                sa.func.sum(
                    sa.case(
                        (
                            currency_col == sa.literal("Snowflake credits"),
                            cost_expr,
                        ),
                        else_=0.0,
                    )
                ).label("Total Cost (Snowflake Credits)"),
                sa.func.sum(
                    sa.cast(
                        sa.func.coalesce(tokens_col, sa.literal("0")),
                        sa.Float,
                    )
                ).label("Total Tokens"),
            )
            .where(sa.and_(*cost_conditions))
            .group_by(
                sa.text("app_name"),
                sa.text("app_version"),
                sa.text("app_id"),
            )
        )

        metric_name_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.EVAL_ROOT.METRIC_NAME
        ).label("metric_name")
        score_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.EVAL_ROOT.SCORE
        )

        eval_conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.EVAL_ROOT.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        eval_stmt = (
            sa
            .select(
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_NAME
                ).label("app_name"),
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_VERSION
                ).label("app_version"),
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_ID
                ).label("app_id"),
                metric_name_col,
                self._avg_score_excluding_sentinel(
                    sa.cast(score_col, sa.Float)
                ).label("avg_score"),
            )
            .where(sa.and_(*eval_conditions))
            .group_by(
                sa.text("app_name"),
                sa.text("app_version"),
                sa.text("app_id"),
                sa.text("metric_name"),
            )
        )

        decision_rate_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.EVAL_DECISION.SAMPLE_RATE
        )
        decision_conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.EVAL_DECISION.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        decision_stmt = (
            sa
            .select(
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_NAME
                ).label("app_name"),
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_VERSION
                ).label("app_version"),
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_ID
                ).label("app_id"),
                sa.cast(decision_rate_col, sa.Float).label("sample_rate"),
                self.orm.Event.start_timestamp.label("decision_timestamp"),
                self.orm.Event.event_id.label("event_id"),
            )
            .where(sa.and_(*decision_conditions))
            .order_by(self.orm.Event.start_timestamp, self.orm.Event.event_id)
        )

        tool_conditions = self._build_otel_conditions(
            None, app_name=app_name, app_versions=app_versions
        )
        tool_conditions.append(
            self._json_extract_otel(
                "record_attributes", SpanAttributes.SPAN_TYPE
            ).in_([
                SpanAttributes.SpanType.TOOL.value,
                SpanAttributes.SpanType.MCP.value,
            ])
        )
        tool_stmt = sa.select(
            app_name_col,
            app_version_col,
            app_id_col,
            record_id_col.label("record_id"),
            self.orm.Event.start_timestamp,
            self.orm.Event.timestamp,
            self.orm.Event.event_id,
            self._json_extract_otel(
                "record_attributes", SpanAttributes.MCP.TOOL_NAME
            ).label("mcp_tool_name"),
            self._json_extract_otel(
                "record_attributes", GenAIAttributes.TOOL.NAME
            ).label("tool_name"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.CALL.FUNCTION
            ).label("function_name"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.MCP.INPUT_ARGUMENTS
            ).label("mcp_arguments"),
            self._json_extract_otel(
                "record_attributes", GenAIAttributes.TOOL.CALL_ARGUMENTS
            ).label("tool_arguments"),
            self._json_extract_otel(
                "record_attributes", ErrorAttributes.TYPE
            ).label("error_type"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.CALL.ERROR
            ).label("call_error"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.MCP.OUTPUT_IS_ERROR
            ).label("mcp_output_is_error"),
        ).where(sa.and_(*tool_conditions))

        # Coding-agent verification is derived per record from the TOOL
        # spans' CODING_AGENT attributes, like the tool statistics below,
        # so the spans are fetched and summarized in Python.
        verification_conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.TOOL.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        verification_stmt = sa.select(
            app_name_col,
            app_version_col,
            app_id_col,
            record_id_col.label("record_id"),
            self.orm.Event.start_timestamp,
            self.orm.Event.timestamp,
            self.orm.Event.event_id,
            self._json_extract_otel(
                "record_attributes", SpanAttributes.CODING_AGENT.COMMAND_KIND
            ).label("command_kind"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.CODING_AGENT.EXIT_CODE
            ).label("exit_code"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.CODING_AGENT.IS_TEST_FILE
            ).label("is_test_file"),
        ).where(sa.and_(*verification_conditions))

        with self.session.begin() as session:
            base_rows = session.execute(base_stmt).all()
            cost_rows = session.execute(cost_stmt).all()
            eval_rows = session.execute(eval_stmt).all()
            decision_rows = session.execute(decision_stmt).all()
            tool_rows = session.execute(tool_stmt).all()
            verification_rows = session.execute(verification_stmt).all()

        base_df = pd.DataFrame(
            base_rows,
            columns=[
                "app_name",
                "app_version",
                "app_id",
                "Records",
                "Recent Records",
                "Latest Record Timestamp",
                "Average Latency (s)",
            ],
        )
        cost_cols = [
            "Total Cost (USD)",
            "Total Cost (Snowflake Credits)",
            "Total Tokens",
        ]
        cost_df = pd.DataFrame(
            cost_rows,
            columns=["app_name", "app_version", "app_id", *cost_cols],
        )
        base_df = base_df.merge(
            cost_df, on=["app_name", "app_version", "app_id"], how="left"
        )
        base_df[cost_cols] = base_df[cost_cols].fillna(0.0)

        if verification_rows:
            spans_by_record: Dict[Tuple[str, str, str, str], List[dict]] = {}
            for row in verification_rows:
                key = (
                    row.app_name,
                    row.app_version,
                    row.app_id,
                    row.record_id,
                )
                spans_by_record.setdefault(key, []).append({
                    "sort_key": (
                        row.start_timestamp,
                        row.timestamp,
                        row.event_id,
                    ),
                    "is_edit": row.is_test_file is not None,
                    "is_test_file": self._is_true_otel_attribute(
                        row.is_test_file
                    ),
                    "command_kind": row.command_kind,
                    "exit_code": self._coerce_exit_code_otel_attribute(
                        row.exit_code
                    ),
                })
            record_verification_rows = []
            for key, spans in spans_by_record.items():
                summary = self._summarize_coding_agent_verification(spans)
                record_verification_rows.append({
                    "app_name": key[0],
                    "app_version": key[1],
                    "app_id": key[2],
                    "verification": summary["verification"],
                })
            record_verification = pd.DataFrame(record_verification_rows)
            group_cols = ["app_name", "app_version", "app_id"]
            verification_totals = record_verification.groupby(
                group_cols, as_index=False, dropna=False
            ).agg(
                records_with_edits=("verification", "count"),
                passed_records=(
                    "verification",
                    lambda values: (values == "passed").sum(),
                ),
            )
            base_df = base_df.merge(
                verification_totals, on=group_cols, how="left"
            )
            # "Verified %" is null when an app version has no records
            # with edits: 0.0 is reserved for "records with edits
            # existed, but none passed". The division by a `where`d
            # denominator leaves those rows NaN, like "Average Repeated
            # Tool Calls" below.
            base_df["Verified %"] = (
                100.0
                * base_df["passed_records"]
                / base_df["records_with_edits"].where(
                    base_df["records_with_edits"] > 0
                )
            )
            base_df = base_df.drop(
                columns=["records_with_edits", "passed_records"]
            )
        else:
            base_df["Verified %"] = np.nan

        tool_stat_cols = [
            "Tool Error Rate",
            "Average Repeated Tool Calls",
            "Average Tool Calls per Record",
        ]
        if tool_rows:
            calls_by_record: Dict[Tuple[str, str, str, str], List[dict]] = {}
            for row in tool_rows:
                key = (row.app_name, row.app_version, row.app_id, row.record_id)
                calls_by_record.setdefault(key, []).append({
                    "sort_key": (
                        row.start_timestamp,
                        row.timestamp,
                        row.event_id,
                    ),
                    "name": row.mcp_tool_name
                    or row.tool_name
                    or row.function_name,
                    "arguments": row.mcp_arguments
                    if row.mcp_arguments is not None
                    else row.tool_arguments,
                    "is_error": row.error_type is not None
                    or self._is_call_error_otel_attribute(row.call_error)
                    or self._is_true_otel_attribute(row.mcp_output_is_error),
                })
            record_tool_rows = []
            for key, calls in calls_by_record.items():
                stats = self._summarize_tool_calls(calls)
                record_tool_rows.append({
                    "app_name": key[0],
                    "app_version": key[1],
                    "app_id": key[2],
                    **stats,
                })
            record_tools = pd.DataFrame(record_tool_rows)
            group_cols = ["app_name", "app_version", "app_id"]
            tool_totals = record_tools.groupby(
                group_cols, as_index=False, dropna=False
            ).agg(
                tool_calls=("tool_calls", "sum"),
                tool_errors=("tool_errors", "sum"),
                repeated_tool_calls=("repeated_tool_calls", "sum"),
                unknown_repetition=(
                    "repeated_tool_calls",
                    lambda values: values.isna().sum(),
                ),
            )
            base_df = base_df.merge(tool_totals, on=group_cols, how="left")
            base_df["Tool Error Rate"] = (
                base_df["tool_errors"]
                / base_df["tool_calls"].where(base_df["tool_calls"] > 0)
            ).fillna(0.0)
            base_df["Average Tool Calls per Record"] = (
                base_df["tool_calls"] / base_df["Records"]
            ).fillna(0.0)
            known_records = base_df["Records"] - base_df[
                "unknown_repetition"
            ].fillna(0)
            base_df["Average Repeated Tool Calls"] = base_df[
                "repeated_tool_calls"
            ].fillna(0) / known_records.where(known_records > 0)
            base_df = base_df.drop(
                columns=[
                    "tool_calls",
                    "tool_errors",
                    "repeated_tool_calls",
                    "unknown_repetition",
                ]
            )
        else:
            base_df[tool_stat_cols] = 0.0

        if base_df.empty:
            return base_df, []

        feedback_col_names = []
        if eval_rows:
            eval_df = pd.DataFrame(
                eval_rows,
                columns=[
                    "app_name",
                    "app_version",
                    "app_id",
                    "metric_name",
                    "avg_score",
                ],
            )
            pivot = eval_df.pivot_table(
                index=["app_name", "app_version", "app_id"],
                columns="metric_name",
                values="avg_score",
                aggfunc="mean",
            ).reset_index()
            feedback_col_names = [
                c
                for c in pivot.columns
                if c not in ("app_name", "app_version", "app_id")
            ]
            base_df = base_df.merge(
                pivot,
                on=["app_name", "app_version", "app_id"],
                how="left",
            )

        base_df["Sample Rate"] = np.nan
        base_df["Sample Rate Min"] = np.nan
        base_df["Sample Rate Max"] = np.nan
        if decision_rows:
            decision_df = pd.DataFrame(
                decision_rows,
                columns=[
                    "app_name",
                    "app_version",
                    "app_id",
                    "sample_rate",
                    "decision_timestamp",
                    "event_id",
                ],
            )
            group_cols = ["app_name", "app_version", "app_id"]
            decision_df = decision_df.sort_values(
                ["decision_timestamp", "event_id"], kind="stable"
            )
            rate_bounds = decision_df.groupby(
                group_cols, as_index=False, dropna=False
            ).agg(**{
                "Sample Rate Min": ("sample_rate", "min"),
                "Sample Rate Max": ("sample_rate", "max"),
            })
            latest_rates = decision_df.drop_duplicates(
                subset=group_cols, keep="last"
            )[group_cols + ["sample_rate"]].rename(
                columns={"sample_rate": "Sample Rate"}
            )
            rate_df = latest_rates.merge(rate_bounds, on=group_cols, how="left")
            base_df = base_df.drop(
                columns=["Sample Rate", "Sample Rate Min", "Sample Rate Max"]
            ).merge(rate_df, on=group_cols, how="left")

        base_df = base_df.round(3)
        base_df["tags"] = ""
        return base_df, feedback_col_names

    def get_feedback_score_trends(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
        bucket: str = "day",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """See [DB.get_feedback_score_trends][trulens.core.database.base.DB.get_feedback_score_trends]."""
        if not is_otel_tracing_enabled():
            return pd.DataFrame()

        bucket_col = self._time_bucket_expr(bucket).label("time_bucket")
        score_col = sa.cast(
            self._json_extract_otel(
                "record_attributes", SpanAttributes.EVAL_ROOT.SCORE
            ),
            sa.Float,
        )
        conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.EVAL_ROOT.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        if start_time is not None:
            conditions.append(self.orm.Event.start_timestamp >= start_time)
        if end_time is not None:
            conditions.append(self.orm.Event.start_timestamp < end_time)
        stmt = (
            sa
            .select(
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_NAME
                ).label("app_name"),
                self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_VERSION
                ).label("app_version"),
                self._json_extract_otel(
                    "record_attributes", SpanAttributes.EVAL_ROOT.METRIC_NAME
                ).label("metric_name"),
                bucket_col,
                sa.func.count(score_col).label("count"),
                sa.func.avg(score_col).label("mean"),
                sa.func.avg(score_col * score_col).label("mean_square"),
            )
            .where(sa.and_(*conditions))
            .group_by(
                sa.text("app_name"),
                sa.text("app_version"),
                sa.text("metric_name"),
                bucket_col,
            )
            .order_by(bucket_col)
        )
        with self.session.begin() as session:
            rows = session.execute(stmt).all()
        trends = pd.DataFrame(
            rows,
            columns=[
                "app_name",
                "app_version",
                "metric_name",
                "time_bucket",
                "count",
                "mean",
                "mean_square",
            ],
        )
        if trends.empty:
            return trends
        trends["time_bucket"] = pd.to_datetime(trends["time_bucket"])
        variance = (trends["mean_square"] - trends["mean"] ** 2).clip(lower=0)
        sample_variance = (
            variance * trends["count"] / (trends["count"] - 1)
        ).where(trends["count"] > 1)
        standard_error = np.sqrt(sample_variance / trends["count"])
        trends["standard_error"] = standard_error
        margin = 1.96 * standard_error
        trends["ci_lower"] = (trends["mean"] - margin).clip(lower=0)
        trends["ci_upper"] = (trends["mean"] + margin).clip(upper=1)
        return trends.drop(columns=["mean_square"])

    def get_app_metric_trends(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
        bucket: str = "day",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """See [DB.get_app_metric_trends][trulens.core.database.base.DB.get_app_metric_trends]."""
        if not is_otel_tracing_enabled():
            return pd.DataFrame()
        conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.RECORD_ROOT.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        if start_time is not None:
            conditions.append(self.orm.Event.start_timestamp >= start_time)
        if end_time is not None:
            conditions.append(self.orm.Event.start_timestamp < end_time)
        app_name_col = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_NAME
        ).label("app_name")
        app_version_col = self._json_extract_otel(
            "resource_attributes", ResourceAttributes.APP_VERSION
        ).label("app_version")
        record_id_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.RECORD_ID
        )
        stmt = sa.select(
            app_name_col,
            app_version_col,
            self._time_bucket_expr(bucket).label("time_bucket"),
            record_id_col.label("record_id"),
            self._latency_seconds_expr().label("latency"),
        ).where(sa.and_(*conditions))
        # Cost lives on child spans, so sum it over every non-eval span of the
        # records selected above, per currency, as the records view does.
        cost_col = self._json_extract_otel(
            "record_attributes", SpanAttributes.COST.COST
        )
        cost_conditions = self._build_otel_app_cost_conditions(
            app_name=app_name, app_versions=app_versions
        )
        cost_conditions.extend([
            cost_col.isnot(None),
            record_id_col.in_(
                sa.select(record_id_col).where(*conditions).correlate(None)
            ),
        ])
        cost_stmt = (
            sa
            .select(
                app_name_col,
                app_version_col,
                record_id_col.label("record_id"),
                sa.func.coalesce(
                    self._json_extract_otel(
                        "record_attributes", SpanAttributes.COST.CURRENCY
                    ),
                    sa.literal("USD"),
                ).label("currency"),
                sa.func.sum(sa.cast(cost_col, sa.Float)).label("cost"),
            )
            .where(sa.and_(*cost_conditions))
            .group_by(
                sa.text("app_name"),
                sa.text("app_version"),
                sa.text("record_id"),
                sa.text("currency"),
            )
        )
        with self.session.begin() as session:
            rows = session.execute(stmt).all()
            cost_rows = session.execute(cost_stmt).all()
        records = pd.DataFrame(
            rows,
            columns=[
                "app_name",
                "app_version",
                "time_bucket",
                "record_id",
                "latency",
            ],
        )
        if records.empty:
            return records
        # Postgres returns EXTRACT(EPOCH ...) as numeric, which arrives as
        # Decimal; the quantiles below cannot mix Decimal with float.
        records["latency"] = records["latency"].astype(float)
        records["time_bucket"] = pd.to_datetime(records["time_bucket"])
        records = records.sort_values("time_bucket").drop_duplicates(
            subset=["app_name", "app_version", "record_id"], keep="last"
        )
        tool_records, _ = self._get_records_and_feedback_otel(
            app_name=app_name,
            app_versions=app_versions,
            start_time=start_time,
            end_time=end_time,
        )
        tool_trends = pd.DataFrame()
        if not tool_records.empty:
            record_tool_stats = tool_records[
                ["record_id", "tool_calls", "tool_errors"]
            ].drop_duplicates("record_id")
            record_tool_stats = records[
                ["app_name", "app_version", "time_bucket", "record_id"]
            ].merge(record_tool_stats, on="record_id", how="left")
            record_tool_stats[["tool_calls", "tool_errors"]] = (
                record_tool_stats[["tool_calls", "tool_errors"]].fillna(0)
            )
            tool_trends = record_tool_stats.groupby(
                ["app_name", "app_version", "time_bucket"],
                as_index=False,
                dropna=False,
            ).agg(
                tool_calls=("tool_calls", "sum"),
                tool_errors=("tool_errors", "sum"),
            )
            tool_trends["tool_error_rate"] = (
                tool_trends["tool_errors"]
                / tool_trends["tool_calls"].where(tool_trends["tool_calls"] > 0)
            ).fillna(0.0)
        costs = pd.DataFrame(
            cost_rows,
            columns=[
                "app_name",
                "app_version",
                "record_id",
                "currency",
                "cost",
            ],
        )
        records = records.merge(
            costs, on=["app_name", "app_version", "record_id"], how="left"
        )
        records["currency"] = records["currency"].fillna("USD")
        records["cost"] = records["cost"].fillna(0.0)
        group_cols = ["app_name", "app_version", "time_bucket", "currency"]
        result = (
            records
            .groupby(group_cols, as_index=False, dropna=False)
            .agg(
                record_count=("latency", "count"),
                average_latency=("latency", "mean"),
                p90_latency=("latency", lambda values: values.quantile(0.90)),
                p99_latency=("latency", lambda values: values.quantile(0.99)),
                total_app_cost=("cost", "sum"),
                average_app_cost=("cost", "mean"),
            )
            .sort_values("time_bucket")
        )
        if not tool_trends.empty:
            result = result.merge(
                tool_trends,
                on=["app_name", "app_version", "time_bucket"],
                how="left",
            )
        else:
            result["tool_calls"] = 0
            result["tool_errors"] = 0
            result["tool_error_rate"] = 0.0
        return result

    def get_eval_cost_trends(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
        bucket: str = "day",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """See [DB.get_eval_cost_trends][trulens.core.database.base.DB.get_eval_cost_trends]."""
        if not is_otel_tracing_enabled():
            return pd.DataFrame()
        conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.EVAL_ROOT.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        if start_time is not None:
            conditions.append(self.orm.Event.start_timestamp >= start_time)
        if end_time is not None:
            conditions.append(self.orm.Event.start_timestamp < end_time)
        stmt = sa.select(
            self._json_extract_otel(
                "resource_attributes", ResourceAttributes.APP_NAME
            ).label("app_name"),
            self._json_extract_otel(
                "resource_attributes", ResourceAttributes.APP_VERSION
            ).label("app_version"),
            self._time_bucket_expr(bucket).label("time_bucket"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.RECORD_ID
            ).label("record_id"),
            sa.cast(
                self._json_extract_otel(
                    "record_attributes", SpanAttributes.COST.COST
                ),
                sa.Float,
            ).label("cost"),
            self._json_extract_otel(
                "record_attributes", SpanAttributes.COST.CURRENCY
            ).label("currency"),
        ).where(sa.and_(*conditions))
        with self.session.begin() as session:
            rows = session.execute(stmt).all()
        evals = pd.DataFrame(
            rows,
            columns=[
                "app_name",
                "app_version",
                "time_bucket",
                "record_id",
                "cost",
                "currency",
            ],
        )
        if evals.empty:
            return evals
        evals = evals[evals["cost"].notna()].copy()
        if evals.empty:
            return evals
        evals["time_bucket"] = pd.to_datetime(evals["time_bucket"])
        evals["currency"] = evals["currency"].fillna("USD")
        group_cols = ["app_name", "app_version", "time_bucket", "currency"]
        return (
            evals
            .groupby(group_cols, as_index=False, dropna=False)
            .agg(
                evaluated_record_count=("record_id", "nunique"),
                total_eval_cost=("cost", "sum"),
            )
            .assign(
                average_eval_cost=lambda frame: (
                    frame["total_eval_cost"] / frame["evaluated_record_count"]
                )
            )
            .sort_values("time_bucket")
        )

    def get_eval_drilldown_record_ids(
        self,
        app_name: types_schema.AppName,
        app_versions: List[types_schema.AppVersion],
        metric_kind: str,
        metric_name: str,
        start_time: datetime,
        end_time: datetime,
        currency: Optional[str] = None,
    ) -> List[types_schema.RecordID]:
        if not is_otel_tracing_enabled():
            raise NotImplementedError(
                "Evaluation-time drill-down requires OTEL tracing."
            )
        if metric_kind not in ("feedback", "eval_cost"):
            raise ValueError(
                f"Unsupported evaluation drill-down: {metric_kind}"
            )
        conditions = self._build_otel_conditions(
            SpanAttributes.SpanType.EVAL_ROOT.value,
            app_name=app_name,
            app_versions=app_versions,
        )
        conditions.extend([
            self.orm.Event.start_timestamp >= start_time,
            self.orm.Event.start_timestamp < end_time,
        ])
        if metric_kind == "feedback":
            metric_expr = self._json_extract_otel(
                "record_attributes", SpanAttributes.EVAL_ROOT.METRIC_NAME
            )
            conditions.append(metric_expr.in_(metric_name.split(",")))
            score_expr = self._json_extract_otel(
                "record_attributes", SpanAttributes.EVAL_ROOT.SCORE
            )
            conditions.append(score_expr.isnot(None))
        if currency:
            currency_expr = self._json_extract_otel(
                "record_attributes", SpanAttributes.COST.CURRENCY
            )
            if currency == "USD":
                conditions.append(
                    sa.or_(currency_expr == currency, currency_expr.is_(None))
                )
            else:
                conditions.append(currency_expr == currency)
        record_id_expr = self._json_extract_otel(
            "record_attributes", SpanAttributes.RECORD_ID
        )
        stmt = (
            sa
            .select(record_id_expr.label("record_id"))
            .where(sa.and_(*conditions))
            .group_by(record_id_expr)
        )
        with self.session.begin() as session:
            return list(session.execute(stmt).scalars().all())

    def _get_leaderboard_aggregates_pre_otel(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        # Non-OTel mode is only supported on SQLite and Postgres. The latency
        # expression below needs julianday() (SQLite) or epoch extraction
        # (Postgres), and Snowflake does not support non-OTel mode at all.
        # Fail here with a clear error rather than emitting SQL that
        # references a function the backend does not have.
        dialect = self.engine.dialect.name
        if dialect not in ("sqlite", "postgresql"):
            raise NotImplementedError(
                f"Leaderboard aggregates are not supported on the {dialect!r} "
                "dialect with OTel tracing disabled. Enable OTel tracing "
                "(the default) to use the leaderboard with this backend."
            )

        # cost_json/perf_json are stored as TEXT (TYPE_JSON = Text).
        # _json_path_expr extracts scalar values from text-encoded JSON at the
        # database level (json_extract on SQLite/MySQL, json_extract_path_text
        # on PostgreSQL) so all aggregation stays in SQL rather than pulling
        # every raw record into Python.
        n_tokens_expr = sa.cast(
            sa.func.coalesce(
                self._json_path_expr(self.orm.Record.cost_json, "n_tokens"),
                sa.literal("0"),
            ),
            sa.Float,
        )
        cost_expr = sa.cast(
            sa.func.coalesce(
                self._json_path_expr(self.orm.Record.cost_json, "cost"),
                sa.literal("0"),
            ),
            sa.Float,
        )
        currency_expr = self._json_path_expr(
            self.orm.Record.cost_json, "cost_currency"
        )

        # Dialect-aware average latency from ISO datetime strings in perf_json.
        start_str = self._json_path_expr(
            self.orm.Record.perf_json, "start_time"
        )
        end_str = self._json_path_expr(self.orm.Record.perf_json, "end_time")
        if dialect == "postgresql":
            latency_expr = sa.func.avg(
                sa.extract(
                    "epoch",
                    sa.cast(end_str, sa.DateTime)
                    - sa.cast(start_str, sa.DateTime),
                )
            )
        else:
            latency_expr = sa.func.avg(
                (sa.func.julianday(end_str) - sa.func.julianday(start_str))
                * 86400
            )

        with self.session.begin() as session:
            record_stmt = sa.select(
                self.orm.AppDefinition.app_name.label("app_name"),
                self.orm.AppDefinition.app_version.label("app_version"),
                self.orm.AppDefinition.app_id.label("app_id"),
                sa.func.count(sa.distinct(self.orm.Record.record_id)).label(
                    "Records"
                ),
                sa.func.sum(n_tokens_expr).label("Total Tokens"),
                latency_expr.label("Average Latency (s)"),
                sa.func.sum(
                    sa.case(
                        (currency_expr == sa.literal("Snowflake credits"), 0.0),
                        else_=cost_expr,
                    )
                ).label("Total Cost (USD)"),
                sa.func.sum(
                    sa.case(
                        (
                            currency_expr == sa.literal("Snowflake credits"),
                            cost_expr,
                        ),
                        else_=0.0,
                    )
                ).label("Total Cost (Snowflake Credits)"),
            ).join(self.orm.Record.app)
            if app_name:
                record_stmt = record_stmt.where(
                    self.orm.AppDefinition.app_name == app_name
                )
            if app_versions:
                record_stmt = record_stmt.where(
                    self.orm.AppDefinition.app_version.in_(app_versions)
                )
            record_stmt = record_stmt.group_by(
                self.orm.AppDefinition.app_name,
                self.orm.AppDefinition.app_version,
                self.orm.AppDefinition.app_id,
            )
            base_rows = session.execute(record_stmt).all()

            fb_stmt = (
                sa
                .select(
                    self.orm.AppDefinition.app_name.label("app_name"),
                    self.orm.AppDefinition.app_version.label("app_version"),
                    self.orm.AppDefinition.app_id.label("app_id"),
                    self.orm.FeedbackResult.name.label("metric_name"),
                    self._avg_score_excluding_sentinel(
                        self.orm.FeedbackResult.result
                    ).label("avg_score"),
                )
                .join(
                    self.orm.Record,
                    self.orm.FeedbackResult.record_id
                    == self.orm.Record.record_id,
                )
                .join(self.orm.Record.app)
            )
            if app_name:
                fb_stmt = fb_stmt.where(
                    self.orm.AppDefinition.app_name == app_name
                )
            if app_versions:
                fb_stmt = fb_stmt.where(
                    self.orm.AppDefinition.app_version.in_(app_versions)
                )
            fb_stmt = fb_stmt.group_by(
                self.orm.AppDefinition.app_name,
                self.orm.AppDefinition.app_version,
                self.orm.AppDefinition.app_id,
                self.orm.FeedbackResult.name,
            )
            fb_rows = session.execute(fb_stmt).all()

        base_df = pd.DataFrame(
            base_rows,
            columns=[
                "app_name",
                "app_version",
                "app_id",
                "Records",
                "Total Tokens",
                "Average Latency (s)",
                "Total Cost (USD)",
                "Total Cost (Snowflake Credits)",
            ],
        )
        if base_df.empty:
            empty = pd.DataFrame(
                columns=[
                    "app_name",
                    "app_version",
                    "app_id",
                    "Records",
                    "Total Tokens",
                    "Average Latency (s)",
                    "Total Cost (USD)",
                    "Total Cost (Snowflake Credits)",
                ]
            )
            empty["tags"] = pd.Series(dtype=str)
            return empty, []

        base_df["tags"] = ""

        feedback_col_names = []
        if fb_rows:
            fb_df = pd.DataFrame(
                fb_rows,
                columns=[
                    "app_name",
                    "app_version",
                    "app_id",
                    "metric_name",
                    "avg_score",
                ],
            )
            pivot = fb_df.pivot_table(
                index=["app_name", "app_version", "app_id"],
                columns="metric_name",
                values="avg_score",
                aggfunc="mean",
            ).reset_index()
            feedback_col_names = [
                c
                for c in pivot.columns
                if c not in ("app_name", "app_version", "app_id")
            ]
            base_df = base_df.merge(
                pivot,
                on=["app_name", "app_version", "app_id"],
                how="left",
            )

        base_df = base_df.round(3)
        return base_df, feedback_col_names

    def get_leaderboard_aggregates(
        self,
        app_name: Optional[types_schema.AppName] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """See [DB.get_leaderboard_aggregates][trulens.core.database.base.DB.get_leaderboard_aggregates]."""
        if is_otel_tracing_enabled():
            return self._get_leaderboard_aggregates_otel(
                app_name=app_name,
                app_versions=app_versions,
            )
        return self._get_leaderboard_aggregates_pre_otel(
            app_name=app_name,
            app_versions=app_versions,
        )

    def get_records_and_feedback(
        self,
        app_ids: Optional[List[types_schema.AppID]] = None,
        app_name: Optional[types_schema.AppName] = None,
        app_version: Optional[types_schema.AppVersion] = None,
        app_versions: Optional[List[types_schema.AppVersion]] = None,
        run_name: Optional[types_schema.RunName] = None,
        record_ids: Optional[List[types_schema.RecordID]] = None,
        matched_record_ids: Optional[List[types_schema.RecordID]] = None,
        include_conversation_context: bool = False,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, Sequence[str]]:
        """See [DB.get_records_and_feedback][trulens.core.database.base.DB.get_records_and_feedback]."""
        if app_ids:
            logger.warning(
                "`app_ids` is deprecated. Please use `app_name`, and `app_versions` instead."
            )
        if app_version:
            logger.warning(
                "`app_version` is deprecated. Please use `app_versions` instead."
            )
        if is_otel_tracing_enabled():
            return self._get_records_and_feedback_otel(
                app_ids=app_ids,
                app_name=app_name,
                app_version=app_version,
                app_versions=app_versions,
                run_name=run_name,
                record_ids=record_ids,
                matched_record_ids=matched_record_ids,
                include_conversation_context=include_conversation_context,
                start_time=start_time,
                end_time=end_time,
                offset=offset,
                limit=limit,
            )
        elif run_name:
            raise RuntimeError(
                "`run_name` is not supported in the pre-OTel implementation."
            )

        # Original implementation for pre-OTEL ORM

        # TODO: Add pagination to this method. Currently the joinedload in
        # select below disables lazy loading of records which will be a problem
        # for large databases without the use of pagination.

        if record_ids is not None:
            raise NotImplementedError(
                "`record_ids` is not supported in the pre-OTEL implementation."
            )

        with self.session.begin() as session:
            stmt = sa.select(self.orm.Record)
            # NOTE: We are selecting records here because offset and limit need
            # to be with respect to those rows instead of AppDefinition or
            # FeedbackResult rows.

            if app_ids:
                stmt = stmt.where(self.orm.Record.app_id.in_(app_ids))

            if app_name:
                # stmt = stmt.options(joinedload(self.orm.Record.app))
                stmt = stmt.join(self.orm.Record.app).filter(
                    self.orm.AppDefinition.app_name == app_name
                )

            if app_version:
                # stmt = stmt.options(joinedload(self.orm.Record.app))
                stmt = stmt.join(self.orm.Record.app).filter(
                    self.orm.AppDefinition.app_version == app_version
                )

            if app_versions:
                stmt = stmt.join(self.orm.Record.app).filter(
                    self.orm.AppDefinition.app_version.in_(app_versions)
                )

            stmt = stmt.options(joinedload(self.orm.Record.feedback_results))
            stmt = stmt.options(joinedload(self.orm.Record.app))
            # NOTE(piotrm): The joinedload here makes it so that the
            # feedback_results and app definitions get loaded eagerly instead if lazily when
            # accessed later.

            # TODO(piotrm): The subsequent logic in helper methods end up
            # reading all of the records and feedback_results in order to create
            # a DataFrame so there is no reason to not eagerly get all of this
            # data. Ideally, though, we would be making some sort of lazy
            # DataFrame and then could use the lazy join feature of sqlalchemy.

            stmt = stmt.order_by(
                self.orm.Record.ts.desc(), self.orm.Record.record_id
            )
            # NOTE: feedback_results order is governed by the order_by on the
            # orm.FeedbackResult.record backref definition. Here, we need to
            # order Records as we did not use an auto join to retrieve them. If
            # records were to be retrieved from AppDefinition.records via auto
            # join, though, the orm backref ordering would be able to take hold.

            # Apply pagination
            if limit is not None:
                stmt = stmt.limit(limit)
            if offset is not None:
                stmt = stmt.offset(offset)

            ex = session.execute(stmt).unique()
            # unique needed for joinedload above.

            records = [rec[0] for rec in ex]
            # TODO: Make the iteration of records lazy in some way. See
            # TODO(piotrm) above.

            return AppsExtractor().get_df_and_cols(records=records)

    def insert_ground_truth(
        self, ground_truth: groundtruth_schema.GroundTruth
    ) -> types_schema.GroundTruthID:
        """See [DB.insert_ground_truth][trulens.core.database.base.DB.insert_ground_truth]."""

        # TODO: thread safety
        with self.session.begin() as session:
            if (
                _ground_truth := session
                .query(self.orm.GroundTruth)
                .filter_by(ground_truth_id=ground_truth.ground_truth_id)
                .first()
            ):
                # Update the existing record for idempotency
                _ground_truth.ground_truth_json = ground_truth.model_dump_json()
            else:
                _ground_truth = self.orm.GroundTruth.parse(
                    ground_truth, redact_keys=self.redact_keys
                )

                session.merge(_ground_truth)

            logger.info(
                f"{text_utils.UNICODE_CHECK} added ground truth {_ground_truth.ground_truth_id}"
            )

            return _ground_truth.ground_truth_id

    def batch_insert_ground_truth(
        self, ground_truths: List[groundtruth_schema.GroundTruth]
    ) -> List[types_schema.GroundTruthID]:
        """See [DB.batch_insert_ground_truth][trulens.core.database.base.DB.batch_insert_ground_truth]."""
        with self.session.begin() as session:
            ground_truth_ids = [gt.ground_truth_id for gt in ground_truths]

            # Fetch existing GroundTruth records that match these ids in one query
            existing_ground_truths = (
                session
                .query(self.orm.GroundTruth)
                .filter(
                    self.orm.GroundTruth.ground_truth_id.in_(ground_truth_ids)
                )
                .all()
            )

            existing_ground_truth_dict = {
                gt.ground_truth_id: gt for gt in existing_ground_truths
            }

            ground_truths_to_insert = []
            for ground_truth in ground_truths:
                if ground_truth.ground_truth_id in existing_ground_truth_dict:
                    existing_record = existing_ground_truth_dict[
                        ground_truth.ground_truth_id
                    ]
                    # Update the existing record for idempotency
                    existing_record.ground_truth_json = (
                        ground_truth.model_dump_json()
                    )
                else:
                    new_ground_truth = self.orm.GroundTruth.parse(
                        ground_truth, redact_keys=self.redact_keys
                    )
                    ground_truths_to_insert.append(new_ground_truth)

            session.add_all(ground_truths_to_insert)
            return [gt.ground_truth_id for gt in ground_truths]

    def get_ground_truth(
        self, ground_truth_id: str | None = None
    ) -> Optional[serial_utils.JSONized]:
        """See [DB.get_ground_truth][trulens.core.database.base.DB.get_ground_truth]."""

        with self.session.begin() as session:
            if (
                _ground_truth := session
                .query(self.orm.GroundTruth)
                .filter_by(ground_truth_id=ground_truth_id)
                .first()
            ):
                return json.loads(_ground_truth.ground_truth_json)

    def get_ground_truths_by_dataset(
        self, dataset_name: str
    ) -> pd.DataFrame | None:
        """See [DB.get_ground_truths_by_dataset][trulens.core.database.base.DB.get_ground_truths_by_dataset]."""
        with self.session.begin() as session:
            q = sa.select(self.orm.Dataset)
            all_datasets = (row[0] for row in session.execute(q))
            df = None
            for dataset in all_datasets:
                dataset_json = json.loads(dataset.dataset_json)
                if (
                    "name" in dataset_json
                    and dataset_json["name"] == dataset_name
                ):
                    q = sa.select(self.orm.GroundTruth).filter_by(
                        dataset_id=dataset.dataset_id
                    )
                    results = (row[0] for row in session.execute(q))

                    if df is None:
                        df = _extract_ground_truths(results)
                    else:
                        df = pd.concat([df, _extract_ground_truths(results)])
            return df
            # TODO: use a generator instead of a list? (for large datasets)

    def get_virtual_ground_truth(
        self,
        user_table_name: str,
        user_schema_mapping: Dict[str, str],
        user_schema_name: Optional[str] = None,
    ) -> pd.DataFrame:
        virtual_gt_schema_mapping: groundtruth_schema.VirtualGroundTruthSchemaMapping = groundtruth_schema.VirtualGroundTruthSchemaMapping.validate_mapping(
            user_schema_mapping
        )
        with self.session.begin() as session:
            try:
                # Dynamically construct the column mappings
                inspector = inspect(session.get_bind())
                user_columns = inspector.get_columns(
                    user_table_name, schema=user_schema_name
                )

                # Dynamically define the table with its columns
                user_table = sa.Table(
                    user_table_name,
                    sa.MetaData(),
                    *[
                        sa.Column(
                            col["name"], col["type"], nullable=col["nullable"]
                        )
                        for col in user_columns
                    ],
                    schema=user_schema_name,
                )

                # Ensure all required columns exist
                required_columns = {
                    getattr(virtual_gt_schema_mapping, field)
                    for field in virtual_gt_schema_mapping.model_dump()
                    if getattr(virtual_gt_schema_mapping, field)
                }

                existing_columns = {col.name for col in user_table.columns}
                missing_columns = required_columns - existing_columns
                if missing_columns:
                    raise ValueError(
                        f"Missing required columns in user table '{user_table_name}': {', '.join(missing_columns)}"
                    )

                # Create a query to fetch the mapped data
                column_mapping = {
                    field: user_table.c[
                        getattr(virtual_gt_schema_mapping, field)
                    ]
                    for field in virtual_gt_schema_mapping.model_dump()
                    if getattr(virtual_gt_schema_mapping, field)
                }

                query = sa.select(*column_mapping.values())
                results = session.execute(query).fetchall()

                # Convert results to DataFrame
                if not results:
                    return pd.DataFrame()
                return pd.DataFrame(
                    data=results, columns=list(column_mapping.keys())
                )
            except Exception as e:
                raise ValueError(
                    f"Failed to fetch virtual ground truth: {str(e)}"
                )

    def insert_dataset(
        self, dataset: dataset_schema.Dataset
    ) -> types_schema.DatasetID:
        """See [DB.insert_dataset][trulens.core.database.base.DB.insert_dataset]."""

        with self.session.begin() as session:
            if (
                _dataset := session
                .query(self.orm.Dataset)
                .filter_by(dataset_id=dataset.dataset_id)
                .first()
            ):
                # Update the existing record for idempotency
                _dataset.dataset_json = dataset.model_dump_json()
            else:
                _dataset = self.orm.Dataset.parse(
                    dataset, redact_keys=self.redact_keys
                )
                session.merge(_dataset)

            logger.info(
                f"{text_utils.UNICODE_CHECK} added dataset {_dataset.dataset_id}"
            )

            return _dataset.dataset_id

    def get_datasets(self) -> pd.DataFrame:
        """See [DB.get_datasets][trulens.core.database.base.DB.get_datasets]."""

        with self.session.begin() as session:
            results = session.query(self.orm.Dataset)

            def _row(ds):
                # Dataset ORM stores everything except the id in dataset_json;
                # name and meta are not columns.
                dataset_json = json.loads(ds.dataset_json)
                return (
                    ds.dataset_id,
                    dataset_json.get("name"),
                    dataset_json.get("meta"),
                )

            return pd.DataFrame(
                data=[_row(ds) for ds in results],
                columns=["dataset_id", "name", "meta"],
            )

    def insert_prompt(
        self, prompt: prompt_schema.Prompt
    ) -> types_schema.PromptID:
        """See [DB.insert_prompt][trulens.core.database.base.DB.insert_prompt]."""

        with self.session.begin() as session:
            if (
                _prompt := session
                .query(self.orm.Prompt)
                .filter_by(prompt_id=prompt.prompt_id)
                .first()
            ):
                if _prompt.prompt_type != prompt.prompt_type.value:
                    raise ValueError(
                        f"Prompt {prompt.slug!r} already exists with type "
                        f"{_prompt.prompt_type!r}. Prompt type is fixed after "
                        "creation."
                    )
                # Keep when the prompt was first created; only the metadata
                # and `updated_at` change.
                stored = prompt_schema.Prompt.model_validate_json(
                    _prompt.prompt_json
                )
                prompt = prompt.model_copy(
                    update={"created_at": stored.created_at}
                )
                _prompt.prompt_json = prompt.model_dump_json()
            else:
                _prompt = self.orm.Prompt.parse(
                    prompt, redact_keys=self.redact_keys
                )
                session.merge(_prompt)

            logger.info(
                f"{text_utils.UNICODE_CHECK} added prompt {_prompt.prompt_id}"
            )

            return _prompt.prompt_id

    def get_prompt(
        self,
        prompt_id: Optional[types_schema.PromptID] = None,
        slug: Optional[str] = None,
    ) -> Optional[prompt_schema.Prompt]:
        """See [DB.get_prompt][trulens.core.database.base.DB.get_prompt]."""

        if prompt_id is None and slug is None:
            raise ValueError("Either `prompt_id` or `slug` must be given.")

        with self.session.begin() as session:
            query = session.query(self.orm.Prompt)
            if prompt_id is not None:
                query = query.filter_by(prompt_id=prompt_id)
            else:
                query = query.filter_by(slug=slug)

            if (_prompt := query.first()) is None:
                return None

            return prompt_schema.Prompt.model_validate_json(_prompt.prompt_json)

    def get_prompts(self) -> pd.DataFrame:
        """See [DB.get_prompts][trulens.core.database.base.DB.get_prompts]."""

        with self.session.begin() as session:
            results = session.query(self.orm.Prompt).order_by(
                self.orm.Prompt.slug
            )
            return _extract_prompts(results)

    def _retry_on_conflict(self, operation, attempts: int = 5):
        """Re-run `operation` when a concurrent writer wins the insert race.

        Two processes moving the same label for the first time both see no row
        and both insert. The loser gets an integrity error and, on the retry,
        finds the row and takes the update path instead. This is what keeps one
        current pointer per `(prompt_id, label)`.
        """

        for attempt in range(attempts):
            try:
                return operation()
            except sa.exc.IntegrityError:
                if attempt == attempts - 1:
                    raise
                logger.debug(
                    "Prompt write lost an insert race, retrying (attempt %d).",
                    attempt + 1,
                )

    def insert_prompt_version(
        self,
        version: prompt_schema.PromptVersion,
        move_latest: bool = True,
    ) -> types_schema.PromptVersionID:
        """See [DB.insert_prompt_version][trulens.core.database.base.DB.insert_prompt_version]."""

        return self._retry_on_conflict(
            lambda: self._insert_prompt_version(version, move_latest)
        )

    def _insert_prompt_version(
        self,
        version: prompt_schema.PromptVersion,
        move_latest: bool,
    ) -> types_schema.PromptVersionID:
        with self.session.begin() as session:
            _prompt = (
                session
                .query(self.orm.Prompt)
                .filter_by(prompt_id=version.prompt_id)
                .first()
            )
            if _prompt is None:
                raise ValueError(
                    f"No prompt with id {version.prompt_id!r} exists."
                )
            if _prompt.prompt_type != version.prompt_type.value:
                raise ValueError(
                    f"Version type {version.prompt_type.value!r} does not match "
                    f"prompt type {_prompt.prompt_type!r}."
                )

            existing = (
                session
                .query(self.orm.PromptVersion)
                .filter_by(version_id=version.version_id)
                .first()
            )
            if existing is None:
                session.add(
                    self.orm.PromptVersion.parse(
                        version, redact_keys=self.redact_keys
                    )
                )
                logger.info(
                    f"{text_utils.UNICODE_CHECK} added prompt version "
                    f"{version.version_id}"
                )

            if move_latest:
                self._set_prompt_label(
                    session,
                    prompt_id=version.prompt_id,
                    label=prompt_schema.LATEST_LABEL,
                    version_id=version.version_id,
                    moved_by=version.created_by,
                )

            return version.version_id

    def get_prompt_version(
        self, version_id: types_schema.PromptVersionID
    ) -> Optional[prompt_schema.PromptVersion]:
        """See [DB.get_prompt_version][trulens.core.database.base.DB.get_prompt_version]."""

        with self.session.begin() as session:
            _version = (
                session
                .query(self.orm.PromptVersion)
                .filter_by(version_id=version_id)
                .first()
            )
            if _version is None:
                return None

            return prompt_schema.PromptVersion.model_validate_json(
                _version.prompt_version_json
            )

    def get_prompt_versions(
        self, prompt_id: types_schema.PromptID
    ) -> pd.DataFrame:
        """See [DB.get_prompt_versions][trulens.core.database.base.DB.get_prompt_versions]."""

        with self.session.begin() as session:
            results = (
                session
                .query(self.orm.PromptVersion)
                .filter_by(prompt_id=prompt_id)
                .order_by(self.orm.PromptVersion.created_at)
            )
            return _extract_prompt_versions(results)

    def _set_prompt_label(
        self,
        session,
        prompt_id: types_schema.PromptID,
        label: str,
        version_id: types_schema.PromptVersionID,
        moved_by: Optional[str] = None,
    ) -> prompt_schema.PromptLabel:
        """Move a label inside an open transaction."""

        now = datetime.now(timezone.utc)

        _label = (
            session
            .query(self.orm.PromptLabel)
            .filter_by(prompt_id=prompt_id, label=label)
            .with_for_update()
            .first()
        )
        previous_version_id = _label.version_id if _label else None

        if _label is None:
            _label = self.orm.PromptLabel(
                prompt_id=prompt_id,
                label=label,
                version_id=version_id,
                updated_at=now.timestamp(),
            )
            session.add(_label)
        else:
            _label.version_id = version_id
            _label.updated_at = now.timestamp()

        history = prompt_schema.PromptLabelHistory(
            history_id=str(uuid.uuid4()),
            prompt_id=prompt_id,
            label=label,
            previous_version_id=previous_version_id,
            new_version_id=version_id,
            moved_by=moved_by,
            timestamp=now,
        )
        session.add(
            self.orm.PromptLabelHistory.parse(
                history, redact_keys=self.redact_keys
            )
        )

        return prompt_schema.PromptLabel(
            prompt_id=prompt_id,
            label=label,
            version_id=version_id,
            updated_at=now,
        )

    def set_prompt_label(
        self,
        prompt_id: types_schema.PromptID,
        label: str,
        version_id: types_schema.PromptVersionID,
        moved_by: Optional[str] = None,
    ) -> prompt_schema.PromptLabel:
        """See [DB.set_prompt_label][trulens.core.database.base.DB.set_prompt_label]."""

        return self._retry_on_conflict(
            lambda: self._set_prompt_label_txn(
                prompt_id, label, version_id, moved_by
            )
        )

    def _set_prompt_label_txn(
        self,
        prompt_id: types_schema.PromptID,
        label: str,
        version_id: types_schema.PromptVersionID,
        moved_by: Optional[str],
    ) -> prompt_schema.PromptLabel:
        with self.session.begin() as session:
            _version = (
                session
                .query(self.orm.PromptVersion)
                .filter_by(version_id=version_id, prompt_id=prompt_id)
                .first()
            )
            if _version is None:
                raise ValueError(
                    f"Version {version_id!r} does not belong to prompt "
                    f"{prompt_id!r}."
                )

            return self._set_prompt_label(
                session,
                prompt_id=prompt_id,
                label=label,
                version_id=version_id,
                moved_by=moved_by,
            )

    def get_prompt_label(
        self, prompt_id: types_schema.PromptID, label: str
    ) -> Optional[prompt_schema.PromptLabel]:
        """See [DB.get_prompt_label][trulens.core.database.base.DB.get_prompt_label]."""

        with self.session.begin() as session:
            _label = (
                session
                .query(self.orm.PromptLabel)
                .filter_by(prompt_id=prompt_id, label=label)
                .first()
            )
            if _label is None:
                return None

            return prompt_schema.PromptLabel(
                prompt_id=_label.prompt_id,
                label=_label.label,
                version_id=_label.version_id,
                updated_at=datetime.fromtimestamp(
                    _label.updated_at, tz=timezone.utc
                ),
            )

    def get_prompt_labels(
        self, prompt_id: types_schema.PromptID
    ) -> pd.DataFrame:
        """See [DB.get_prompt_labels][trulens.core.database.base.DB.get_prompt_labels]."""

        with self.session.begin() as session:
            results = (
                session
                .query(self.orm.PromptLabel)
                .filter_by(prompt_id=prompt_id)
                .order_by(self.orm.PromptLabel.label)
            )
            return pd.DataFrame(
                data=(
                    (
                        row.prompt_id,
                        row.label,
                        row.version_id,
                        datetime.fromtimestamp(row.updated_at, tz=timezone.utc),
                    )
                    for row in results
                ),
                columns=["prompt_id", "label", "version_id", "updated_at"],
            )

    def get_prompt_label_history(
        self,
        prompt_id: types_schema.PromptID,
        label: Optional[str] = None,
    ) -> pd.DataFrame:
        """See [DB.get_prompt_label_history][trulens.core.database.base.DB.get_prompt_label_history]."""

        with self.session.begin() as session:
            query = session.query(self.orm.PromptLabelHistory).filter_by(
                prompt_id=prompt_id
            )
            if label is not None:
                query = query.filter_by(label=label)
            results = query.order_by(
                self.orm.PromptLabelHistory.timestamp.desc()
            )

            return pd.DataFrame(
                data=(
                    (
                        row.history_id,
                        row.prompt_id,
                        row.label,
                        row.previous_version_id,
                        row.new_version_id,
                        row.moved_by,
                        datetime.fromtimestamp(row.timestamp, tz=timezone.utc),
                    )
                    for row in results
                ),
                columns=[
                    "history_id",
                    "prompt_id",
                    "label",
                    "previous_version_id",
                    "new_version_id",
                    "moved_by",
                    "timestamp",
                ],
            )

    def insert_event(self, event: Event) -> types_schema.EventID:
        """See [DB.insert_event][trulens.core.database.base.DB.insert_event]."""
        return self.insert_events([event])[0]

    def insert_events(self, events: List[Event]) -> List[types_schema.EventID]:
        """Insert a batch of events into the database."""
        with self.session.begin() as session:
            events_to_insert = [
                self.orm.Event.parse(event, redact_keys=self.redact_keys)
                for event in events
            ]
            session.add_all(events_to_insert)
            ret = [event.event_id for event in events_to_insert]
            for curr in ret:
                logger.info(f"{text_utils.UNICODE_CHECK} added event {curr}")
            return ret

    def get_events(
        self,
        app_name: Optional[str],
        app_version: Optional[str],
        record_ids: Optional[List[str]],
        start_time: Optional[datetime],
    ) -> pd.DataFrame:
        """See [DB.get_events][trulens.core.database.base.DB.get_events]."""
        with self.session.begin() as session:
            where_clauses = []
            if app_name is not None:
                app_name_expr = self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_NAME
                )
                where_clauses.append(app_name_expr == app_name)
            if app_version is not None:
                app_version_expr = self._json_extract_otel(
                    "resource_attributes", ResourceAttributes.APP_VERSION
                )
                where_clauses.append(app_version_expr == app_version)
            if record_ids is not None:
                record_id_expr = self._json_extract_otel(
                    "record_attributes", SpanAttributes.RECORD_ID
                )
                where_clauses.append(record_id_expr.in_(record_ids))
            if start_time is not None:
                where_clauses.append(self.orm.Event.timestamp >= start_time)

            if len(where_clauses) == 0:
                q = sa.select(self.orm.Event)
            elif len(where_clauses) == 1:
                q = sa.select(self.orm.Event).where(where_clauses[0])
            else:
                q = sa.select(self.orm.Event).where(sa.and_(*where_clauses))
            return pd.read_sql(q, session.bind)

    def _extract_namespaced_attributes(
        self, record_attributes: Dict[str, Any], namespace_prefix: str
    ) -> Dict[str, Any]:
        """Extract attributes that are namespaced under a given prefix.

        Args:
            record_attributes: Dictionary of all span attributes
            namespace_prefix: The namespace prefix to look for (e.g., "ai.observability.call.kwargs")

        Returns:
            Dictionary with namespace-stripped keys and their values
        """
        prefix_with_dot = namespace_prefix + "."
        return {
            key[len(prefix_with_dot) :]: value
            for key, value in record_attributes.items()
            if key.startswith(prefix_with_dot)
        }


# Use this Perf for missing Perfs.
# TODO: Migrate the database instead.
def _make_no_perf():
    # Def to avoid circular imports.
    return base_schema.Perf.min().model_dump()


def _extract_feedback_results(
    results: Iterable["db_orm.FeedbackResult"],
) -> pd.DataFrame:
    def _extract(_result: "db_orm.FeedbackResult"):
        app_json = json.loads(_result.record.app.app_json)
        _type = app_schema.AppDefinition.model_validate(app_json).root_class

        return (
            _result.record_id,
            _result.feedback_result_id,
            _result.feedback_definition_id,
            _result.last_ts,
            feedback_schema.FeedbackResultStatus(_result.status),
            _result.error,
            _result.name,
            _result.result,
            _result.multi_result,
            _result.cost_json,  # why is cost_json not parsed?
            json.loads(_result.record.perf_json)
            if _result.record.perf_json
            != legacy_migration.MIGRATION_UNKNOWN_STR
            else _make_no_perf(),
            json.loads(_result.calls_json)["calls"],
            json.loads(_result.feedback_definition.feedback_json)
            if _result.feedback_definition is not None
            else None,
            json.loads(_result.record.record_json),
            app_json,
            _type,
        )

    df = pd.DataFrame(
        data=(_extract(r) for r in results),
        columns=[
            "record_id",
            "feedback_result_id",
            "feedback_definition_id",
            "last_ts",
            "status",
            "error",
            "fname",
            "result",
            "multi_result",
            "cost_json",
            "perf_json",
            "calls_json",
            "feedback_json",
            "record_json",
            "app_json",
            "type",
        ],
    )
    df["latency"] = _extract_latency(df["perf_json"])
    df = pd.concat([df, _extract_tokens_and_cost(df["cost_json"])], axis=1)
    return df


def _extract_latency(
    series: pd.Series,
) -> pd.Series:
    def _extract(perf_json: Union[str, dict, base_schema.Perf]) -> float:
        if perf_json == legacy_migration.MIGRATION_UNKNOWN_STR:
            return np.nan

        if isinstance(perf_json, str):
            perf_json = json.loads(perf_json)

        if isinstance(perf_json, dict):
            perf_json = base_schema.Perf.model_validate(perf_json)

        if isinstance(perf_json, base_schema.Perf):
            return (
                perf_json.latency.seconds + perf_json.latency.microseconds / 1e6
            )

        if perf_json is None:
            return 0

        raise ValueError(f"Failed to parse perf_json: {perf_json}")

    return series.apply(_extract)


def _extract_tokens_and_cost(cost_json: pd.Series) -> pd.DataFrame:
    def _extract(_cost_json: Union[str, dict]) -> Tuple[int, float, str]:
        if isinstance(_cost_json, str):
            _cost_json = json.loads(_cost_json)
        if _cost_json is not None:
            cost = base_schema.Cost(**_cost_json)
        else:
            cost = base_schema.Cost()
        return cost.n_tokens, cost.cost, cost.cost_currency

    return pd.DataFrame(
        data=(_extract(c) for c in cost_json),
        columns=["total_tokens", "total_cost", "cost_currency"],
    )


def _extract_prompts(
    results: Iterable["db_orm.Prompt"],
) -> pd.DataFrame:
    def _extract(_result: "db_orm.Prompt"):
        prompt_json = json.loads(_result.prompt_json)

        return (
            _result.prompt_id,
            prompt_json["slug"],
            prompt_json["name"],
            prompt_json["prompt_type"],
            prompt_json.get("description"),
            prompt_json.get("tags", []),
            prompt_json.get("created_at"),
            prompt_json.get("updated_at"),
        )

    return pd.DataFrame(
        data=(_extract(r) for r in results),
        columns=[
            "prompt_id",
            "slug",
            "name",
            "prompt_type",
            "description",
            "tags",
            "created_at",
            "updated_at",
        ],
    )


def _extract_prompt_versions(
    results: Iterable["db_orm.PromptVersion"],
) -> pd.DataFrame:
    def _extract(_result: "db_orm.PromptVersion"):
        version_json = json.loads(_result.prompt_version_json)

        return (
            _result.version_id,
            _result.prompt_id,
            version_json.get("parent_version_id"),
            version_json["prompt_type"],
            version_json.get("variables", []),
            version_json.get("change_note"),
            _result.content_hash,
            version_json.get("created_at"),
            version_json.get("created_by"),
        )

    return pd.DataFrame(
        data=(_extract(r) for r in results),
        columns=[
            "version_id",
            "prompt_id",
            "parent_version_id",
            "prompt_type",
            "variables",
            "change_note",
            "content_hash",
            "created_at",
            "created_by",
        ],
    )


def _extract_ground_truths(
    results: Iterable["db_orm.GroundTruth"],
) -> pd.DataFrame:
    def _extract(_result: "db_orm.GroundTruth"):
        ground_truth_json = json.loads(_result.ground_truth_json)

        return (
            _result.ground_truth_id,
            _result.dataset_id,
            ground_truth_json["query"],
            ground_truth_json["query_id"],
            ground_truth_json["expected_response"],
            ground_truth_json["expected_chunks"],
            ground_truth_json["meta"],
        )

    return pd.DataFrame(
        data=(_extract(r) for r in results),
        columns=[
            "ground_truth_id",
            "dataset_id",
            "query",
            "query_id",
            "expected_response",
            "expected_chunks",
            "meta",
        ],
    )


class AppsExtractor(core_db.BaseAppsExtractor):
    """Utilities for creating dataframes from orm instances."""

    def __init__(self):
        self.feedback_columns = set()

    def get_df_and_cols(
        self,
        apps: Optional[List["db_orm.ORM.AppDefinition"]] = None,
        records: Optional[List["db_orm.ORM.Record"]] = None,
    ) -> Tuple[pd.DataFrame, Sequence[str]]:
        """Produces a records dataframe which joins in information from apps and
        feedback results.

        Args:
            apps: If given, includes all records of all of the apps in this
                iterable.

            records: If given, includes only these records. Mutually exclusive
                with `apps`.
        """

        assert apps is None or records is None, (
            "`apps` and `records` are mutually exclusive"
        )

        if apps is not None:
            df = pd.concat(self.extract_apps(apps))

        elif records is not None:
            apps = {record.app for record in records}
            df = pd.concat(self.extract_apps(apps=apps, records=records))

        else:
            raise ValueError("'apps` or `records` must be provided")

        df["latency"] = _extract_latency(df["perf_json"])
        df.reset_index(
            drop=True, inplace=True
        )  # prevent index mismatch on the horizontal concat that follows
        df = pd.concat([df, _extract_tokens_and_cost(df["cost_json"])], axis=1)
        df["app_json"] = df["app_json"].apply(json.loads)
        df["record_json"] = df["record_json"].apply(json.loads)
        df["input"] = df["input"].apply(json.loads)
        df["output"] = df["output"].apply(json.loads)

        return df, list(self.feedback_columns)

    def extract_apps(
        self,
        apps: Iterable["db_orm.ORM.AppDefinition"],
        records: Optional[List["db_orm.ORM.Record"]] = None,
    ) -> Iterable[pd.DataFrame]:
        """
        Creates record rows with app information.

        TODO: The means for enumerating records in this method is not ideal as
        it does a lot of filtering.
        """

        yield pd.DataFrame(
            [], columns=self.app_cols + self.rec_cols
        )  # prevent empty iterator
        for _app in apps:
            try:
                if records is None:
                    # If records not provided, get all of them for `_app`.
                    _recs = _app.records
                else:
                    # Otherwise get only the ones in `records`. WARNING: Avoid
                    # using _app.records here as doing so might get all of the
                    # records even the ones not in `records`
                    _recs = (
                        record
                        for record in records
                        if record.app_id == _app.app_id
                    )

                if _recs:
                    df = pd.DataFrame(data=self.extract_records(_recs))

                    for col in self.app_cols:
                        if col == "type":
                            # Previous DBs did not contain entire app so we cannot
                            # deserialize AppDefinition here unless we fix prior DBs
                            # in migration. Because of this, loading just the
                            # `root_class` here.

                            df[col] = str(
                                pyschema_utils.Class.model_validate(
                                    json.loads(_app.app_json).get("root_class")
                                )
                            )

                        else:
                            df[col] = getattr(_app, col)

                    df["app_name"] = _app.app_name
                    df["app_version"] = _app.app_version
                    yield df
            except OperationalError as e:
                print(
                    "Error encountered while attempting to retrieve an app. "
                    "This issue may stem from a corrupted database."
                )
                print(f"Error details: {e}")

    def extract_records(
        self, records: Iterable["db_orm.ORM.Record"]
    ) -> Iterable[pd.Series]:
        if is_otel_tracing_enabled():
            raise RuntimeError("Not supported with OTel tracing enabled!")
        for _rec in records:
            calls = defaultdict(list)
            values = defaultdict(list)
            feedback_cost = {}
            try:
                for _res in _rec.feedback_results:
                    calls[_res.name].append(
                        json.loads(_res.calls_json)["calls"]
                    )

                    feedback_usage = json.loads(_res.cost_json)
                    cost_currency = feedback_usage.get("cost_currency", "USD")

                    if "cost" in feedback_usage:
                        feedback_cost[
                            f"{_res.name} feedback cost in {cost_currency}"
                        ] = feedback_usage["cost"]

                    if (
                        _res.multi_result not in [None, "null", "None"]
                        and (multi_result := json.loads(_res.multi_result))
                        is not None
                    ):
                        for key, val in multi_result.items():
                            if (
                                val is not None
                            ):  # avoid getting Nones into np.mean
                                name = f"{_res.name}{core_db.MULTI_CALL_NAME_DELIMITER}{key}"
                                values[name] = val
                                self.feedback_columns.add(name)
                    elif (
                        _res.result is not None
                    ):  # avoid getting Nones into np.mean
                        values[_res.name].append(_res.result)
                        self.feedback_columns.add(_res.name)

                row = {
                    **{k: np.mean(v) for k, v in values.items()},
                    **{k + "_calls": flatten(v) for k, v in calls.items()},
                    **{k: v for k, v in feedback_cost.items()},
                }

                for col in self.rec_cols:
                    row[col] = (
                        datetime.fromtimestamp(_rec.ts).isoformat()
                        if col == "ts"
                        else getattr(_rec, col, None)
                    )

                yield row

            except Exception as e:
                # Handling unexpected errors, possibly due to database issues.
                print(
                    "Error encountered while attempting to retrieve feedback results. "
                    "This issue may stem from a corrupted database."
                )
                print(f"Error details: {e}")


def flatten(nested: Iterable[Iterable[Any]]) -> List[Any]:
    def _flatten(
        _nested: Iterable[Iterable[Any]],
    ) -> Generator[Any, None, None]:
        for iterable in _nested:
            yield from iterable

    return list(_flatten(nested))

import time
from pathlib import Path
from unittest import mock

import pytest
from alembic import command
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from sqlalchemy.pool.impl import QueuePool

from mlflow.environment_variables import MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS
from mlflow.exceptions import MlflowException
from mlflow.store.db import utils
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES, SQLITE
from mlflow.store.tracking.dbmodels.initial_models import Base as InitialBase
from mlflow.utils.file_utils import path_to_local_sqlite_uri
from mlflow.utils.time import get_current_time_millis


def test_create_sqlalchemy_engine_inject_pool_options(monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOL_SIZE", "2")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE", "3600")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW", "4")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_ECHO", "TRUE")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "QueuePool")
    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("mydb://host:port/")
        mock_create_engine.assert_called_once_with(
            "mydb://host:port/",
            pool_pre_ping=True,
            pool_size=2,
            max_overflow=4,
            pool_recycle=3600,
            echo=True,
            poolclass=QueuePool,
        )


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (
            {"MLFLOW_SQLALCHEMYSTORE_POOL_SIZE": "1", "MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW": "0"},
            {"pool_size": 1, "max_overflow": 0},
        ),
        ({"MLFLOW_SQLALCHEMYSTORE_POOL_SIZE": "0"}, {"pool_size": 0}),
    ],
)
def test_create_sqlalchemy_engine_zero_pool_options(monkeypatch, env, expected):
    for name in [
        "MLFLOW_SQLALCHEMYSTORE_POOL_SIZE",
        "MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW",
        "MLFLOW_SQLALCHEMYSTORE_POOLCLASS",
    ]:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("mydb://host:port/")
        mock_create_engine.assert_called_once_with(
            "mydb://host:port/", pool_pre_ping=True, **expected
        )


def test_create_sqlalchemy_engine_null_pool(monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("mydb://host:port/")
        mock_create_engine.assert_called_once_with(
            "mydb://host:port/",
            pool_pre_ping=True,
            poolclass=NullPool,
        )


def test_create_sqlalchemy_engine_invalid_pool(monkeypatch):
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "SomethingInvalid")
    with mock.patch("sqlalchemy.create_engine"):
        with pytest.raises(ValueError, match=r"Invalid poolclass parameter.*"):
            utils.create_sqlalchemy_engine("mydb://host:port/")


def test_create_sqlalchemy_engine_no_pool_options(monkeypatch):
    monkeypatch.delenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", raising=False)
    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("mydb://host:port/")
        mock_create_engine.assert_called_once_with("mydb://host:port/", pool_pre_ping=True)


def test_alembic_escape_logic():
    url = "fakesql://cooluser%40stillusername:apassword@localhost:3306/testingdb"
    config = utils._get_alembic_config(url)
    assert config.get_main_option("sqlalchemy.url") == url


def test_create_sqlalchemy_engine_with_retry_success():
    with (
        mock.patch("sqlalchemy.inspect") as mock_sqlalchemy_inspect,
        mock.patch(
            "mlflow.store.db.utils.create_sqlalchemy_engine", return_value="Engine"
        ) as mock_create_sqlalchemy_engine,
        mock.patch("time.sleep") as mock_sleep,
    ):
        engine = utils.create_sqlalchemy_engine_with_retry("mydb://host:port/")
        mock_create_sqlalchemy_engine.assert_called_once_with("mydb://host:port/")
        mock_sqlalchemy_inspect.assert_called_once()
        mock_sleep.assert_not_called()
        assert engine == "Engine"


def test_create_sqlalchemy_engine_with_retry_success_after_third_call():
    with (
        mock.patch("sqlalchemy.inspect", side_effect=[Exception, Exception, "Inspect"]),
        mock.patch(
            "mlflow.store.db.utils.create_sqlalchemy_engine", return_value="Engine"
        ) as mock_create_sqlalchemy_engine,
        mock.patch("time.sleep"),
    ):
        engine = utils.create_sqlalchemy_engine_with_retry("mydb://host:port/")
        assert mock_create_sqlalchemy_engine.mock_calls == [mock.call("mydb://host:port/")] * 3
        assert engine == "Engine"


def test_create_sqlalchemy_engine_with_retry_fail():
    with (
        mock.patch(
            "sqlalchemy.inspect",
            side_effect=[Exception("failed")] * utils.MAX_RETRY_COUNT,
        ),
        mock.patch(
            "mlflow.store.db.utils.create_sqlalchemy_engine", return_value="Engine"
        ) as mock_create_sqlalchemy_engine,
        mock.patch("time.sleep"),
    ):
        with pytest.raises(Exception, match=r"failed"):
            utils.create_sqlalchemy_engine_with_retry("mydb://host:port/")
        assert (
            mock_create_sqlalchemy_engine.mock_calls
            == [mock.call("mydb://host:port/")] * utils.MAX_RETRY_COUNT
        )


def test_mysql_ssl_params(monkeypatch):
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_CA", "/path/to/ca.pem")
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_CERT", "/path/to/cert.pem")
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_KEY", "/path/to/key.pem")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")

    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("mysql+pymysql://user@host:port/db")

        # Check that create_engine was called with the right arguments
        mock_create_engine.assert_called_once_with(
            "mysql+pymysql://user@host:port/db",
            pool_pre_ping=True,
            connect_args={
                "ssl_ca": "/path/to/ca.pem",
                "ssl_cert": "/path/to/cert.pem",
                "ssl_key": "/path/to/key.pem",
            },
            poolclass=NullPool,
        )


def test_mysql_ssl_params_partial(monkeypatch):
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_CA", "/path/to/ca.pem")
    monkeypatch.delenv("MLFLOW_MYSQL_SSL_CERT", raising=False)
    monkeypatch.delenv("MLFLOW_MYSQL_SSL_KEY", raising=False)
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")

    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("mysql+pymysql://user@host:port/db")

        # Check that create_engine was called with the right arguments
        mock_create_engine.assert_called_once_with(
            "mysql+pymysql://user@host:port/db",
            pool_pre_ping=True,
            connect_args={
                "ssl_ca": "/path/to/ca.pem",
            },
            poolclass=NullPool,
        )


def test_non_mysql_no_ssl_params(monkeypatch):
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_CA", "/path/to/ca.pem")
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_CERT", "/path/to/cert.pem")
    monkeypatch.setenv("MLFLOW_MYSQL_SSL_KEY", "/path/to/key.pem")
    monkeypatch.setenv("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")

    with mock.patch("sqlalchemy.create_engine") as mock_create_engine:
        utils.create_sqlalchemy_engine("postgresql://user@host:port/db")

        # Check that create_engine was called without connect_args
        mock_create_engine.assert_called_once_with(
            "postgresql://user@host:port/db",
            pool_pre_ping=True,
            poolclass=NullPool,
        )


def test_check_sqlite_version_too_old():
    with mock.patch("mlflow.store.db.utils.sqlite3.sqlite_version", "3.30.1"):
        with pytest.raises(MlflowException, match=r"MLflow requires SQLite"):
            utils._check_sqlite_version("sqlite:///test.db")


def test_make_parent_dirs_if_sqlite(tmp_path: Path) -> None:
    nested_path = tmp_path / "a" / "b" / "c" / "test.db"
    db_uri = f"sqlite:///{nested_path}"

    assert not nested_path.parent.exists()
    utils._make_parent_dirs_if_sqlite(db_uri)
    assert nested_path.parent.exists()


def test_create_sqlalchemy_engine_with_retry_creates_literal_sqlite_path(tmp_path: Path) -> None:
    db_path = tmp_path / "a%2Bb" / "nested" / "mlflow.db"
    engine = utils.create_sqlalchemy_engine_with_retry(path_to_local_sqlite_uri(db_path))
    engine.dispose()

    assert db_path.exists()
    assert not (tmp_path / "a+b").exists()


def test_make_parent_dirs_if_sqlite_skips_memory_db() -> None:
    # Should not raise any errors for in-memory databases
    utils._make_parent_dirs_if_sqlite("sqlite:///:memory:")
    utils._make_parent_dirs_if_sqlite("sqlite://")


def test_make_parent_dirs_if_sqlite_skips_non_sqlite() -> None:
    # Should not raise any errors for non-SQLite URIs
    utils._make_parent_dirs_if_sqlite("postgresql://localhost/db")
    utils._make_parent_dirs_if_sqlite("mysql://localhost/db")


def test_get_current_time_millis_expression_unsupported_db_type() -> None:

    with pytest.raises(MlflowException, match="Unsupported db type: unsupported-db"):
        _ = utils.get_current_time_millis_expression("unsupported-db")


def test_get_current_time_millis_expression_sqlite_millisecond_precision() -> None:

    engine = utils.create_sqlalchemy_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    db_now = utils.get_current_time_millis_expression(db_type=SQLITE)

    before = get_current_time_millis()
    time.sleep(0.001)

    with Session() as session:
        result = session.execute(select(db_now)).scalar()

    time.sleep(0.001)
    after = get_current_time_millis()

    assert before < result < after


@pytest.mark.parametrize(
    ("db_type", "expected"),
    [
        (MSSQL, "datediff_big(MILLISECOND, '1970-01-01', sysutcdatetime())"),
        (
            MYSQL,
            (
                "floor(timestampdiff(MICROSECOND, '1970-01-01 00:00:00',"
                " utc_timestamp(3)) / CAST(1000 AS NUMERIC))"
            ),
        ),
        (POSTGRES, "floor(EXTRACT(epoch FROM now()) * 1000)"),
        (SQLITE, "CAST((julianday('now') - julianday('1970-01-01')) * 86400000 AS BIGINT)"),
    ],
    ids=[MSSQL, MYSQL, POSTGRES, SQLITE],
)
def test_get_current_time_millis_expression_raw_sql(db_type: str, expected: str) -> None:

    db_now = utils.get_current_time_millis_expression(db_type=db_type)
    assert str(db_now.compile(compile_kwargs={"literal_binds": True})) == expected


def test_initialize_tables_does_not_warn_for_empty_database(tmp_path, caplog):
    engine = utils.create_sqlalchemy_engine_with_retry(path_to_local_sqlite_uri(tmp_path / "db"))

    with (
        mock.patch("mlflow.store.db.utils._upgrade_db") as mock_upgrade_db,
        caplog.at_level("WARNING", logger=utils.__name__),
    ):
        utils._initialize_tables(engine)

    mock_upgrade_db.assert_called_once_with(engine)
    assert not caplog.records


def test_initialize_tables_warns_before_migrating_existing_database(tmp_path, caplog):
    # Schema created by MLflow 3.16.0, which lacks tables added by later migrations
    previous = "b7e2c1a4d9f3"
    engine = utils.create_sqlalchemy_engine_with_retry(path_to_local_sqlite_uri(tmp_path / "db"))
    config = utils._get_alembic_config(str(engine.url))
    InitialBase.metadata.create_all(engine)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, previous)
    assert not utils._all_tables_exist(engine)

    with caplog.at_level("WARNING", logger=utils.__name__):
        utils._initialize_tables(engine)

    [record] = caplog.records
    assert f"from schema version {previous} to the latest version" in record.getMessage()
    assert "Older MLflow versions will not be able to use" in record.getMessage()
    assert utils._get_schema_version(engine) == utils._get_latest_schema_revision()


def test_initialize_tables_does_not_warn_for_database_with_unrelated_tables(tmp_path, caplog):
    engine = utils.create_sqlalchemy_engine_with_retry(path_to_local_sqlite_uri(tmp_path / "db"))
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)"))

    with (
        mock.patch("mlflow.store.db.utils._upgrade_db") as mock_upgrade_db,
        caplog.at_level("WARNING", logger=utils.__name__),
    ):
        utils._initialize_tables(engine)

    mock_upgrade_db.assert_called_once_with(engine)
    assert not caplog.records


_COUNT_REGEXP_MATCHES = text("SELECT COUNT(*) FROM t WHERE v REGEXP :pattern")


def _sqlite_session_maker_with_values(values: list[str]):
    engine = utils.create_sqlalchemy_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE t (v TEXT)"))
        connection.execute(text("INSERT INTO t VALUES (:v)"), [{"v": v} for v in values])
    return utils._get_managed_session_maker(sessionmaker(bind=engine), SQLITE)


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("^a+b$", 1),
        ("^b", 0),
        ("^(?!b)", 1),
        # An invalid pattern matches nothing.
        ("(", 0),
    ],
)
def test_sqlite_regexp_matches(pattern: str, expected: int):
    managed_session = _sqlite_session_maker_with_values(["aab"])

    with managed_session() as session:
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": pattern}).scalar() == expected


def test_sqlite_regexp_fails_statement_that_exceeds_time_limit(monkeypatch):
    monkeypatch.setenv(MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.name, "0.2")
    # Backtracking through `(a|a)*$` takes time exponential in the number of a's.
    managed_session = _sqlite_session_maker_with_values(["a" * 26 + "b"])

    with (
        pytest.raises(MlflowException, match=MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.name) as exc_info,
        managed_session() as session,
    ):
        session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "(a|a)*$"})
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"

    # The next statement on the same connection starts with a full budget.
    with managed_session() as session:
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "^a+b$"}).scalar() == 1


def test_sqlite_regexp_time_limit_covers_all_rows_of_a_statement(monkeypatch):
    monkeypatch.setenv(MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.name, "0.3")
    # Each row takes milliseconds, far below the limit, but together the rows take seconds.
    managed_session = _sqlite_session_maker_with_values(["a" * 16 + "b"] * 300)

    with (
        pytest.raises(MlflowException, match=MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.name),
        managed_session() as session,
    ):
        session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "(a|a)*$"})


def test_sqlite_regexp_budget_stops_once_spent():
    budget = utils._SqliteRegexpBudget(limit_seconds=1.0, spent_seconds=1.5)

    with pytest.raises(TimeoutError, match="regex timed out"):
        budget.search("a", "a")
    assert budget.exhausted


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1.5", 1.5), ("0", None), ("-1", None), ("inf", None), ("nan", None)],
)
def test_get_sqlite_regexp_timeout_seconds(monkeypatch, value: str, expected: float | None):
    monkeypatch.setenv(MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.name, value)

    assert utils._get_sqlite_regexp_timeout_seconds() == expected


def test_get_sqlite_regexp_timeout_seconds_default(monkeypatch):
    monkeypatch.delenv(MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.name, raising=False)

    assert utils._get_sqlite_regexp_timeout_seconds() == 5.0

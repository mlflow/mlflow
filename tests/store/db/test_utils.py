import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest
import regex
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

    with (
        mock.patch("regex.compile") as mock_compile,
        pytest.raises(TimeoutError, match="regex timed out"),
    ):
        budget.search("a", "a")
    mock_compile.assert_not_called()
    assert budget.exhausted


def _compile_slowly(compiled: mock.Mock):
    def compile_slowly(pattern, cache_pattern):
        time.sleep(0.05)
        return compiled

    return compile_slowly


def test_sqlite_regexp_budget_takes_compile_time_off_the_time_to_match():
    budget = utils._SqliteRegexpBudget(limit_seconds=10.0)
    compiled = mock.Mock(search=mock.Mock(return_value=None))

    with mock.patch("regex.compile", side_effect=_compile_slowly(compiled)) as mock_compile:
        assert not budget.search("a", "b")
    mock_compile.assert_called_once()
    compiled.search.assert_called_once()
    assert compiled.search.call_args.kwargs["timeout"] < 10.0 - 0.04


def test_sqlite_regexp_budget_stops_when_compiling_takes_the_time_left():
    budget = utils._SqliteRegexpBudget(limit_seconds=0.02)
    compiled = mock.Mock()

    with (
        mock.patch("regex.compile", side_effect=_compile_slowly(compiled)) as mock_compile,
        pytest.raises(TimeoutError, match="regex timed out"),
    ):
        budget.search("a", "b")
    mock_compile.assert_called_once()
    compiled.search.assert_not_called()
    assert budget.exhausted


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("a{1000000}", "too long"),
        ("(?R)", "call a group"),
        # Groups nested this deeply make `regex` raise RecursionError instead of its own error.
        ("(" * 2000 + "a" + ")" * 2000, "could not compile the RLIKE pattern: RecursionError"),
    ],
)
def test_sqlite_regexp_fails_statement_with_unsupported_pattern(pattern: str, message: str):
    managed_session = _sqlite_session_maker_with_values(["aab"])

    with (
        pytest.raises(MlflowException, match=message) as exc_info,
        managed_session() as session,
    ):
        session.execute(_COUNT_REGEXP_MATCHES, {"pattern": pattern})
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"

    # The next statement on the same connection is unaffected.
    with managed_session() as session:
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "^a+b$"}).scalar() == 1


def test_sqlite_regexp_fails_statement_whose_patterns_are_too_long_together():
    managed_session = _sqlite_session_maker_with_values(["b", "b"])
    statement = text("SELECT COUNT(*) FROM t WHERE v REGEXP :first AND v REGEXP :second")

    with (
        pytest.raises(MlflowException, match="too long together") as exc_info,
        managed_session() as session,
    ):
        session.execute(statement, {"first": "a{3000}|b", "second": "c{3000}|b"})
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"

    # A statement can use either pattern on its own, on as many rows as it has.
    with managed_session() as session:
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "a{3000}|b"}).scalar() == 2
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "c{3000}|b"}).scalar() == 2


def test_sqlite_regexp_budget_does_not_stay_with_pooled_connection(tmp_path: Path):
    engine = utils.create_sqlalchemy_engine(f"sqlite:///{tmp_path / 'regexp.db'}")

    with engine.connect() as connection:
        connection_info = connection.info
        assert connection.execute(text("SELECT 'aab' REGEXP '^a+b$'")).scalar() == 1
        # SQLite calls REGEXP while rows are fetched, so the budget outlives the execution.
        assert utils._SQLITE_REGEXP_BUDGET_KEY in connection_info
    assert utils._SQLITE_REGEXP_BUDGET_KEY not in connection_info


def test_sqlite_regexp_matches_pattern_with_several_repeated_groups():
    value = "ab" * 20 + "cd" * 20 + "ef" * 20
    managed_session = _sqlite_session_maker_with_values([value, value + "ef"])

    with managed_session() as session:
        pattern = "^(ab){20}(cd){20}(ef){20}$"
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": pattern}).scalar() == 1


def test_sqlite_regexp_fails_statement_without_regex():
    managed_session = _sqlite_session_maker_with_values(["aab"])

    with mock.patch.dict(sys.modules, {"regex": None}):
        with (
            pytest.raises(MlflowException, match="pip install regex") as exc_info,
            managed_session() as session,
        ):
            session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "^a+b$"})
        assert exc_info.value.error_code == "NOT_IMPLEMENTED"

        # Statements that do not use REGEXP work without `regex`.
        with managed_session() as session:
            assert session.execute(text("SELECT COUNT(*) FROM t")).scalar() == 1


def test_store_db_utils_imports_without_regex():
    # `mlflow-skinny` does not depend on `regex`, so an installation that uses another database
    # for SQL storage may not have it.
    code = "import sys; sys.modules['regex'] = None; import mlflow.store.db.utils"
    subprocess.check_call([sys.executable, "-c", code], timeout=60)


def test_sqlite_regexp_fails_statement_when_matching_raises():
    managed_session = _sqlite_session_maker_with_values(["aab"])
    # `regex` raises MemoryError when a match needs more memory than `regex` lets it have.
    compiled = mock.Mock(search=mock.Mock(side_effect=MemoryError("out of memory")))

    with (
        mock.patch("regex.compile", return_value=compiled) as mock_compile,
        pytest.raises(
            MlflowException, match="could not evaluate the RLIKE pattern: MemoryError"
        ) as exc_info,
        managed_session() as session,
    ):
        session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "^a+b$"})
    mock_compile.assert_called_once_with("^a+b$", cache_pattern=False)
    compiled.search.assert_called_once()
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"

    # The next statement on the same connection is unaffected.
    with managed_session() as session:
        assert session.execute(_COUNT_REGEXP_MATCHES, {"pattern": "^a+b$"}).scalar() == 1


def test_sqlite_regexp_budget_does_not_compile_unsupported_pattern():
    budget = utils._SqliteRegexpBudget(limit_seconds=None)

    with (
        mock.patch("regex.compile") as mock_compile,
        pytest.raises(MlflowException, match="too long") as exc_info,
    ):
        budget.search("a{1000000}", "a")
    mock_compile.assert_not_called()
    assert budget.failure is exc_info.value
    assert budget.failure.error_code == "INVALID_PARAMETER_VALUE"


def test_sqlite_regexp_budget_reports_unexpected_compile_error():
    budget = utils._SqliteRegexpBudget(limit_seconds=None)

    # Some releases of `regex` raise this for a nested set that matches every character.
    with (
        mock.patch(
            "regex.compile",
            side_effect=AttributeError("'AnyAll' object has no attribute 'rebuild'"),
        ) as mock_compile,
        pytest.raises(
            MlflowException, match="could not compile the RLIKE pattern: AttributeError"
        ) as exc_info,
    ):
        budget.search("(?V1i)[^[:alpha:][^[:alpha:]]]", "a")
    mock_compile.assert_called_once()
    assert budget.failure is exc_info.value
    assert budget.failure.error_code == "INVALID_PARAMETER_VALUE"


def test_sqlite_regexp_budget_keeps_patterns_out_of_the_cache_of_regex():
    budget = utils._SqliteRegexpBudget(limit_seconds=None)

    with mock.patch("regex.compile", wraps=regex.compile) as mock_compile:
        assert budget.search("^a+b$", "aab")
        assert budget.search("^a+b$", "aab")
    mock_compile.assert_called_once_with("^a+b$", cache_pattern=False)


def test_sqlite_regexp_budget_leaves_no_pattern_text_in_regex():
    # Where `regex` records, for every pattern it compiles, whether the pattern sets the locale
    # flag. The last pattern is invalid.
    locale_sensitive = sys.modules[regex.compile.__module__]._locale_sensitive
    patterns = ["^leftover-0$", "^leftover-1$", "^leftover-2$", "(leftover"]
    budget = utils._SqliteRegexpBudget(limit_seconds=None)

    for pattern in patterns:
        assert not budget.search(pattern, "a")
    assert [pattern for pattern in patterns if (str, pattern) in locale_sensitive] == []


_UUID_PATTERN = "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
# The members of a character set that takes 90 characters to write.
_SET_MEMBERS = "a-z" * 30


@pytest.mark.parametrize(
    "pattern",
    [
        "^ab+c$",
        "a" * 5000,
        _UUID_PATTERN,
        f"{_UUID_PATTERN}.*{_UUID_PATTERN}.*{_UUID_PATTERN}",
        r"^(?:\d{1,3}\.){3}\d{1,3}$",
        r"^(?!(?:.*/)?src/app\.py$).*",
        r"issue #\d{3}",
        "a{0000000003}",
        # A repeated group counts as often as it is repeated, and what comes before it once.
        "^(ab){20}(cd){20}(ef){20}$",
        "((ab){20}cd){20}",
        r"^(?P<octet>\d{1,3}\.){3}\d{1,3}$",
        "a" * 4000 + "(?:ab){100}",
        "(?:" + "ab" * 300 + ")(?i)(?:c){50}",
        # Only the minimum count of a repetition is written out.
        "a{0,1000000}",
        '[^"]{1,1000000}',
        # Braces that are not a counted repetition.
        r"a\{1000000\}",
        '{"count": 1000000}',
        "{{#if user}}",
        "(?:abc){e<=1000000}",
        # A count after a closing brace repeats one item, or the item before a fuzzy matching
        # setting that allows no errors.
        r"\p{L}{1000}",
        "x}{1000}",
        "(?:ab){e<=0}{20}",
        "(?:" + "ab" * 300 + "){e<=1}c{50}",
        # Groups that are not calls.
        r"\(?Reason",
        "(?P<n>a)(?P=n)",
        "(?-i:a)b",
    ],
)
def test_get_sqlite_regexp_expanded_length_accepts(pattern: str):
    expanded_length = utils._get_sqlite_regexp_expanded_length(pattern)
    assert len(pattern) <= expanded_length <= utils._SQLITE_REGEXP_MAX_EXPANDED_LENGTH


@pytest.mark.parametrize(
    "pattern",
    [
        "a" * 5001,
        "a{1000000}",
        "a{1000000,}",
        "a{0000000000000000000001000000}",
        # More digits than `int` converts by default.
        "a{" + "9" * 4500 + "}",
        "[ab]{1000000}",
        "(?:ab|cd){1000000}",
        "(?:a{1000}){1000}",
        "(?=a{1000000})b",
        # The first backslash escapes the second, not the brace.
        r"a\\{1000000}",
        # Verbose mode ignores whitespace and comments inside a quantifier.
        "(?x)a{1 000 000}",
        "(?x)a{1#}\n000000}",
        # Outside verbose mode the first brace is a literal, so the second one repeats the `#`
        # in one pattern and the group in the other.
        "{1#{1000000}\n}",
        "(?:x{1#)(?:" + "ab" * 300 + "){50}\n}",
        # Whitespace, a comment or a flag between a group and its quantifier.
        "(?x)(?:" + "ab" * 300 + ") {50}",
        "(?x)(?:" + "ab" * 300 + ") # (((\n{50}",
        "(?:" + "ab" * 300 + ")(?#x){50}",
        "(?:" + "ab" * 300 + ")(?i){50}",
        # `regex` drops a fuzzy matching setting that allows no errors, so a count after one
        # repeats the group before it.
        "(?:" + "ab" * 300 + "){e<=0}{50}",
        "(?:" + "ab" * 300 + "){s<=0,i<=0,d<=0}{50}",
        "(?:" + "ab" * 300 + "){e<=0}{e<1}{50}",
        "(?:" + "ab" * 300 + "){e<=0:[{]}{50}",
        "(?x)(?:" + "ab" * 300 + ") {e<=0} {50}",
        "((?:ab){e<=0}{100}){e<=0}{100}",
        # Repeated groups add up, and a group that holds a repeated group multiplies it.
        "(ab){700}(cd){700}",
        "((ab){100}){100}",
        "(?:" + "ab" * 300 + "(c)){50}",
        # A parenthesis that is a member of a set neither opens nor closes a group, so the
        # group that is repeated starts at the start of each of these patterns. So does a `(`
        # after a `]` that follows a set operator, which does not close the set.
        "(" + "ab" * 300 + "[(]){50}",
        "(" + "ab" * 300 + "[)]){50}",
        "(" + "ab" * 300 + "[[](x)]){50}",
        "(?V1)(" + "ab" * 300 + "[a--](]){50}",
        # Nor does an escaped parenthesis.
        "(" + "ab" * 300 + r"\(){50}",
        # Kinds of group that the scan does not follow count from the start of the pattern.
        "(?i:" + "ab" * 300 + "){50}",
        "(?=" + "ab" * 300 + "){50}",
        # A set is written out as often as it is repeated. A `]` that comes first in a set, or
        # that follows a set operator, does not close it, so `[x]` is still part of the set.
        "[" + _SET_MEMBERS + "]{100}",
        "[]" + _SET_MEMBERS + "[x]{100}",
        "(?V1)[a--]" + _SET_MEMBERS + "[x]]{100}",
    ],
)
def test_get_sqlite_regexp_expanded_length_rejects_long_pattern(pattern: str):
    with pytest.raises(MlflowException, match="too long") as exc_info:
        utils._get_sqlite_regexp_expanded_length(pattern)
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    "pattern",
    [
        "(?R)",
        "(a)(?1)",
        "(a)(?-1)",
        "(?+1)(a)",
        "(?<n>a)(?&n)",
        "(?P<n>a)(?P>n)",
        "(?P<n>a)(?P&n)",
        "(?P<a>a?(?P&a))",
        # Verbose mode ignores whitespace and comments inside these prefixes.
        "(?x)(?P<n>a)(?P >n)",
        "(?x)(?P<n>a)(?P &n)",
        "(?x)(a)(?-#c\n1)",
    ],
)
def test_get_sqlite_regexp_expanded_length_rejects_group_call(pattern: str):
    with pytest.raises(MlflowException, match="call a group") as exc_info:
        utils._get_sqlite_regexp_expanded_length(pattern)
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"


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

import hashlib
import logging
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import sqlalchemy
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from packaging.version import Version
from sqlalchemy import BigInteger, event, func, literal_column, sql

# We need to import sqlalchemy.pool to convert poolclass string to class object
from sqlalchemy.pool import (
    AssertionPool,
    AsyncAdaptedQueuePool,
    NullPool,
    QueuePool,
    SingletonThreadPool,
    StaticPool,
)
from sqlalchemy.sql.elements import BinaryExpression

# CRITICAL: Import ORM modules to register all table metadata with Base.metadata.
# _all_tables_exist() depends on Base.metadata.tables being fully populated.
# If these imports are removed, Base.metadata.tables will be incomplete and
# _all_tables_exist() will return True even when tables are missing, silently
# skipping DB initialization/migration.
import mlflow.store.model_registry.dbmodels.models  # noqa: F401
import mlflow.store.tracking.dbmodels.models  # noqa: F401
import mlflow.store.workspace.dbmodels.models  # noqa: F401
from mlflow.environment_variables import (
    MLFLOW_MYSQL_SSL_CA,
    MLFLOW_MYSQL_SSL_CERT,
    MLFLOW_MYSQL_SSL_KEY,
    MLFLOW_SQLALCHEMYSTORE_ECHO,
    MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW,
    MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE,
    MLFLOW_SQLALCHEMYSTORE_POOL_SIZE,
    MLFLOW_SQLALCHEMYSTORE_POOLCLASS,
    MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    BAD_REQUEST,
    INTERNAL_ERROR,
    NOT_IMPLEMENTED,
    TEMPORARILY_UNAVAILABLE,
)
from mlflow.store.db.base_sql_model import Base
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES, SQLITE
from mlflow.store.tracking.dbmodels.initial_models import Base as InitialBase

if TYPE_CHECKING:
    import regex

_logger = logging.getLogger(__name__)

MAX_RETRY_COUNT = 10

_SQLITE_REGEXP_BUDGET_KEY = "mlflow_sqlite_regexp_budget"

# The longest RLIKE pattern that the SQLite REGEXP function compiles, counted in characters after
# writing out its counted repetitions, so that `a{100}` counts as 100. `regex` writes them out
# when it compiles a pattern, and compiling takes memory and native stack in proportion to the
# result. Compiling cannot be interrupted either, so the time limit does not cover it.
_SQLITE_REGEXP_MAX_EXPANDED_LENGTH = 5000

# What `regex` skips in verbose mode: whitespace and `#` comments that run to the end of a line.
_VERBOSE_FILLER = r"(?:\s|#[^\n]*+)*+"
_REPETITION_COUNT = rf"(?:{_VERBOSE_FILLER}[0-9])*+{_VERBOSE_FILLER}"
# A counted repetition such as `{3}`, `{2,}` or `{2,5}`, the way `regex` reads one in verbose
# mode. Group 1 holds the minimum count and group 2 is set when there is a comma.
_COUNTED_REPETITION = re.compile(r"\{(" + _REPETITION_COUNT + ")(," + _REPETITION_COUNT + r")?\}")
# A call to a group: `(?R)`, `(?1)`, `(?+1)`, `(?-1)`, `(?&name)`, `(?P>name)` or `(?P&name)`.
_GROUP_CALL = re.compile(
    r"\(\?(?:[R&0-9]|[+-]" + _VERBOSE_FILLER + "[0-9]|P" + _VERBOSE_FILLER + "[>&])"
)
# The start of a group that a quantifier after its `)` repeats as a whole: a capture group,
# named or not, a non-capture group, an atomic group or a lookbehind. `(?i)` and `(?#...)` are
# not among them, because a quantifier after one of those repeats the item before it.
_REPEATABLE_GROUP_START = re.compile(r"\((?:(?!\?)|\?(?:[:>]|P?<))")


def _get_min_repetition_count(pattern: str, pos: int) -> int | None:
    """
    Returns the minimum count of the counted repetition that starts at ``pos``, or None if none
    starts there. Every count above the limit comes back as one more than the limit.
    """
    match = _COUNTED_REPETITION.match(pattern, pos)
    if match is None:
        return None
    # This keeps digits that sit inside a comment, which can only make the count larger.
    digits = "".join(re.findall(r"[0-9]+", match[1]))
    if not digits and match[2] is None:
        return None
    digits = digits.lstrip("0")
    # Comparing lengths keeps `int` away from the cap on how many digits it converts.
    if len(digits) > len(str(_SQLITE_REGEXP_MAX_EXPANDED_LENGTH)):
        return _SQLITE_REGEXP_MAX_EXPANDED_LENGTH + 1
    return int(digits or "0")


def _get_sqlite_regexp_expanded_length(pattern: str) -> int:
    """
    Returns how long ``pattern`` can be with its counted repetitions written out. Raises
    MlflowException for a pattern that the SQLite REGEXP function does not evaluate, which is
    one that is over the limit or that calls a group.

    This reads the pattern as text instead of parsing it, so it cannot always tell where a group
    or a character set starts, or whether verbose mode is on. Wherever that matters it takes the
    reading that makes the pattern longer: it may refuse a pattern that would have been fine,
    but never lets through one that is over the limit. A repeated group counts as often as it
    is repeated, and so does everything before it when the scan cannot tell where it starts.
    """
    limit = _SQLITE_REGEXP_MAX_EXPANDED_LENGTH
    too_long = (
        f"The RLIKE pattern is too long for a SQLite backend store: it exceeds {limit} "
        "characters once its counted repetitions, such as `{100}`, are written out. Shorten "
        "the pattern or lower the repetition counts."
    )
    # The loop below would refuse this pattern too. Refusing it here keeps the loop from running
    # `_COUNTED_REPETITION` over text of any length.
    if len(pattern) > limit:
        raise MlflowException.invalid_parameter_value(too_long)

    # Upper bound on the length of the pattern before `pos` with its repetitions written out.
    expanded = 0
    # The last character that is not whitespace, which verbose mode ignores between an item and
    # its quantifier. A backslash stands for an escaped character.
    previous = ""
    # A `#` can start a verbose mode comment, which hides what a later quantifier repeats.
    maybe_comment = False
    # Sets that the scan has seen open, where the outermost one starts, and how long the set
    # that the last `]` closed can be.
    set_depth = 0
    set_start = 0
    set_length = 0
    # A `]` that comes first in a set, as in `[]a]` and `[^]a]`, is a member of it.
    first_in_set = False
    # What `expanded` was before the `(` of each group that is open. A group of another kind
    # than `_REPEATABLE_GROUP_START` gets 0, which counts it from the start of the pattern.
    group_starts = []
    # False once the scan cannot tell which `(` a `)` closes, because one of them may be a
    # member of a set. Every group counts from the start of the pattern from then on.
    groups_tracked = True
    # How long the group that the last `)` closed can be with its repetitions written out.
    group_length = 0
    # The longest item that came right before a `{` that does not start a counted repetition.
    # Such a `{` can start a fuzzy matching setting that allows no errors, such as `{e<=0}`.
    # `regex` drops a setting like that, so a quantifier after its `}` repeats that item.
    braced_length = 0
    pos = 0
    while pos < len(pattern):
        char = pattern[pos]
        width = 1
        if char == "\\":
            width = 2
        elif char == "(":
            if _GROUP_CALL.match(pattern, pos):
                # A group that calls itself recurses until `regex` runs out of memory.
                raise MlflowException.invalid_parameter_value(
                    "RLIKE patterns that call a group, such as `(?R)` or `(?1)`, are not "
                    "supported by a SQLite backend store."
                )
            groups_tracked = groups_tracked and set_depth == 0
            group_starts.append(expanded if _REPEATABLE_GROUP_START.match(pattern, pos) else 0)
        elif char == ")":
            # A `)` that is a member of a set takes a start that belongs to a later `)`, which
            # then gets an earlier start or none, and counts for more.
            group_start = group_starts.pop() if group_starts else 0
            group_length = expanded + 1 - (group_start if groups_tracked else 0)
        elif char == "{":
            # How long the item is that a quantifier here repeats.
            if maybe_comment:
                # Which item that is is unknown. It can reach back to the start of the pattern.
                item_length = expanded
            elif previous == ")":
                item_length = group_length
            elif previous == "]":
                item_length = set_length
            elif previous == "}":
                item_length = max(braced_length, 1)
            else:
                item_length = 1
            count = _get_min_repetition_count(pattern, pos)
            if count is None:
                braced_length = max(braced_length, item_length)
            elif count > 1:
                expanded += (count - 1) * item_length
        elif char == "[":
            if set_depth == 0:
                set_start = pos
            set_depth += 1
        elif char == "]":
            if first_in_set or set_depth:
                if not first_in_set:
                    set_depth -= 1
                set_length = pos + 1 - set_start
            else:
                # The scan lost track of the set this closes, so take the longest it can be.
                # Parentheses since the set started may have been members of it.
                set_length = pos + 1
                groups_tracked = False
        elif char == "#":
            maybe_comment = True

        expanded += width
        if expanded > limit:
            raise MlflowException.invalid_parameter_value(too_long)
        if not char.isspace():
            previous = char
        first_in_set = char == "[" or (first_in_set and char == "^")
        pos += width
    return expanded


def _get_sqlite_regexp_timeout_seconds() -> float | None:
    """
    Returns the configured SQLite REGEXP time limit, or None when no limit applies. Zero, negative,
    and non-finite values (``inf``, ``nan``) all mean no limit.
    """
    timeout_seconds = MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS.get()
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return None
    return timeout_seconds


@dataclass
class _SqliteRegexpBudget:
    """
    Time that one SQLite statement may spend in the REGEXP function, which backs the RLIKE
    operator. SQLite calls REGEXP once per row, so the limit covers the statement as a whole:
    a limit per call would let a pattern that is only slow on each row run for as long as there
    are rows.
    """

    limit_seconds: float | None
    spent_seconds: float = 0.0
    exhausted: bool = False
    # The error that failed the statement when REGEXP could not evaluate one of its patterns.
    # SQLite replaces what REGEXP raises with an error of its own, so the `handle_error`
    # listener raises this one in its place.
    failure: MlflowException | None = None
    # How long the patterns of the statement are together with their counted repetitions
    # written out. The compiled patterns stay in memory until the statement is done, so the
    # limit on the length of one pattern also covers all of them together.
    expanded_length: int = 0
    # Compiled once per statement because looking a pattern up in the cache of `regex` costs
    # several times more than matching a short string. None marks an invalid pattern.
    _compiled: "dict[str, regex.Pattern | None]" = field(default_factory=dict)

    def search(self, pattern: str, string: str) -> bool:
        start = time.perf_counter()
        try:
            # Stops here, before compiling another pattern, when no time is left.
            self._get_timeout(start)
            compiled = self._compile(pattern)
            if compiled is None:
                return False
            # Compiling the pattern has taken some of the time that was left.
            timeout = self._get_timeout(start)
            try:
                return compiled.search(string, timeout=timeout) is not None
            except TimeoutError:
                self.exhausted = True
                raise
            # A match can fail without running out of time. `regex` raises MemoryError, for
            # example, when a match needs more memory than `regex` lets it have.
            except Exception as e:
                self.failure = MlflowException.invalid_parameter_value(
                    f"A SQLite backend store could not evaluate the RLIKE pattern: {e!r}"
                )
                raise
        finally:
            self.spent_seconds += time.perf_counter() - start

    def _get_timeout(self, start: float) -> float | None:
        """
        Returns how long a match may take in the REGEXP call that began at ``start``, or None
        when no limit applies. Raises TimeoutError when the statement has no time left.
        """
        if self.limit_seconds is None:
            return None
        timeout = self.limit_seconds - self.spent_seconds - (time.perf_counter() - start)
        # `regex` reads a negative timeout as no timeout, so never pass one on.
        if timeout <= 0:
            self.exhausted = True
            raise TimeoutError("regex timed out")
        return timeout

    def _compile(self, pattern: str) -> "regex.Pattern | None":
        if pattern not in self._compiled:
            try:
                self.expanded_length += _get_sqlite_regexp_expanded_length(pattern)
                if self.expanded_length > _SQLITE_REGEXP_MAX_EXPANDED_LENGTH:
                    raise MlflowException.invalid_parameter_value(
                        "The RLIKE patterns of this filter are too long together for a SQLite "
                        f"backend store: they exceed {_SQLITE_REGEXP_MAX_EXPANDED_LENGTH} "
                        "characters once their counted repetitions, such as `{100}`, are "
                        "written out. Use fewer or shorter patterns, or lower the repetition "
                        "counts."
                    )
                self._compiled[pattern] = _compile_sqlite_regexp(pattern)
            except MlflowException as e:
                self.failure = e
                raise
        return self._compiled[pattern]


def _import_regex():
    """
    Imports `regex` for the SQLite REGEXP function, the only code that uses it. A top-level
    import would make this module fail to import in an `mlflow-skinny` installation that has the
    other packages for SQL storage but not `regex`, whichever database it uses.
    """
    try:
        import regex
    except ImportError as e:
        # Not the default INTERNAL_ERROR, whose HTTP status makes clients retry the request
        # for minutes before they show the message.
        raise MlflowException(
            "RLIKE filters on a SQLite backend store need the `regex` package. Install it with "
            "`pip install regex`.",
            error_code=NOT_IMPLEMENTED,
        ) from e
    return regex


def _compile_sqlite_regexp(pattern: str) -> "regex.Pattern | None":
    """
    Compiles ``pattern`` for the SQLite REGEXP function, which has checked the length of the
    pattern with `_get_sqlite_regexp_expanded_length`. Returns None for an invalid pattern,
    which matches nothing, and raises MlflowException for one that `regex` cannot compile.
    """
    regex = _import_regex()
    try:
        # `regex` would otherwise keep up to 500 compiled patterns in its own cache, and one
        # compiled pattern can take megabytes.
        return regex.compile(pattern, cache_pattern=False)
    except regex.error:
        return None
    # `regex` does not report every pattern it cannot compile with its own error. Groups nested
    # too deeply raise RecursionError, for example, and some releases raise KeyError or
    # AttributeError from inside the parser.
    except Exception as e:
        raise MlflowException.invalid_parameter_value(
            f"A SQLite backend store could not compile the RLIKE pattern: {e!r}"
        ) from e
    finally:
        _forget_sqlite_regexp(regex, pattern)


def _forget_sqlite_regexp(regex, pattern: str) -> None:
    """
    Removes what `regex` remembers about ``pattern`` after compiling it. For every pattern it
    compiles, cached or not, `regex` records whether the pattern sets the locale flag, and it
    only clears those records when its cache of compiled patterns fills up. The SQLite REGEXP
    function keeps its patterns out of that cache, so without this the text of every distinct
    RLIKE pattern would stay in memory for as long as the process runs.
    """
    # The records are not part of the API of `regex`, and the module that holds them has had
    # more than one name, so this looks them up where `compile` is defined and skips the
    # cleanup when they are not there.
    module = sys.modules.get(regex.compile.__module__)
    locale_sensitive = getattr(module, "_locale_sensitive", None)
    if isinstance(locale_sensitive, dict):
        locale_sensitive.pop((type(pattern), pattern), None)


def _get_package_dir():
    """Returns directory containing MLflow python package."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(current_dir, os.pardir, os.pardir))


def _all_tables_exist(engine):
    # Check if all ORM-defined tables exist in the database.
    # Derived from Base.metadata.tables so that newly added ORM models are
    # automatically included without requiring a manual update here.
    # Using issubset() instead of equality so that additional tables added by migrations
    # don't cause this check to fail. This prevents unnecessary calls to _initialize_tables
    # which can cause migration errors like "Can't locate revision identified by 'xxx'".
    expected_tables = set(Base.metadata.tables)
    actual_tables = {
        t for t in sqlalchemy.inspect(engine).get_table_names() if not t.startswith("alembic_")
    }
    return expected_tables.issubset(actual_tables)


def _is_empty_database(engine):
    # Alembic's bookkeeping table is ignored so a previously failed upgrade attempt
    # doesn't make the DB look populated.
    return all(t.startswith("alembic_") for t in sqlalchemy.inspect(engine).get_table_names())


def _has_mlflow_tables(engine):
    return not set(Base.metadata.tables).isdisjoint(sqlalchemy.inspect(engine).get_table_names())


def _initialize_tables(engine):
    if _has_mlflow_tables(engine):
        _logger.warning(
            "Migrating the existing MLflow database from schema version %s to the latest "
            "version in place. Older MLflow versions will not be able to use this database "
            "afterwards. To control when migrations run, back up the database and run "
            "'mlflow db upgrade <database_uri>' before starting an upgraded MLflow.",
            _get_schema_version(engine),
        )
    _logger.info("Creating initial MLflow database tables...")
    InitialBase.metadata.create_all(engine)
    _upgrade_db(engine)


def _safe_initialize_tables(engine: sqlalchemy.engine.Engine) -> None:
    from mlflow.utils.file_utils import ExclusiveFileLock

    if os.name == "nt":
        if not _all_tables_exist(engine):
            _initialize_tables(engine)
        return

    url_hash = hashlib.md5(
        str(engine.url).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()
    with ExclusiveFileLock(f"{tempfile.gettempdir()}/db_init_lock-{url_hash}"):
        if not _all_tables_exist(engine):
            _initialize_tables(engine)


def _get_latest_schema_revision():
    """Get latest schema revision as a string."""
    # We aren't executing any commands against a DB, so we leave the DB URL unspecified
    config = _get_alembic_config(db_url="")
    script = ScriptDirectory.from_config(config)
    heads = script.get_heads()
    if len(heads) != 1:
        raise MlflowException(
            f"Migration script directory was in unexpected state. Got {len(heads)} head "
            f"database versions but expected only 1. Found versions: {heads}"
        )
    return heads[0]


def _verify_schema(engine):
    head_revision = _get_latest_schema_revision()
    current_rev = _get_schema_version(engine)
    if current_rev != head_revision:
        raise MlflowException(
            f"Detected out-of-date database schema (found version {current_rev}, "
            f"but expected {head_revision}). Take a backup of your database, then run "
            "'mlflow db upgrade <database_uri>' "
            "to migrate your database to the latest schema. NOTE: schema migration may "
            "result in database downtime - please consult your database's documentation for "
            "more detail."
        )


def _get_managed_session_maker(SessionMaker, db_type):
    """
    Creates a factory for producing exception-safe SQLAlchemy sessions that are made available
    using a context manager. Any session produced by this factory is automatically committed
    if no exceptions are encountered within its associated context. If an exception is
    encountered, the session is rolled back. Finally, any session produced by this factory is
    automatically closed when the session's associated context is exited.
    """

    # Default to read_only=True to avoid accidentally treating read query as write
    # and send to the main workers. The test time validation detects when the
    # actual write query is marked read-only.
    @contextmanager
    def make_managed_session(read_only=True):
        """Provide a transactional scope around a series of operations."""
        with SessionMaker() as session:
            try:
                if db_type == SQLITE:
                    session.execute(sql.text("PRAGMA foreign_keys = ON;"))
                    session.execute(sql.text("PRAGMA busy_timeout = 20000;"))
                    session.execute(sql.text("PRAGMA case_sensitive_like = true;"))

                # Validation that only triggers while testing to make sure the
                # read_only flag is properly set.
                if read_only and os.environ.get("PYTEST_CURRENT_TEST"):

                    def _reject_flush(session, flush_context, instances):
                        raise MlflowException(
                            "Write operation detected on a read-only session. "
                            "ManagedSessionMaker creates read-only sessions "
                            "by default. Pass read_only=False to the constructor "
                            "to mark it as a write operation.",
                            error_code=INTERNAL_ERROR,
                        )

                    event.listen(session, "before_flush", _reject_flush)
                yield session
                session.commit()
            except MlflowException:
                session.rollback()
                raise
            except sqlalchemy.exc.OperationalError as e:
                session.rollback()
                _logger.exception(
                    "SQLAlchemy database error. The following exception is caught.\n%s",
                    e,
                )
                raise MlflowException(message=e, error_code=TEMPORARILY_UNAVAILABLE) from e
            except sqlalchemy.exc.SQLAlchemyError as e:
                session.rollback()
                raise MlflowException(message=e, error_code=BAD_REQUEST) from e
            except Exception as e:
                session.rollback()
                raise MlflowException(message=e, error_code=INTERNAL_ERROR) from e

    return make_managed_session


def _get_routing_session_maker(write_session_maker, read_session_maker, db_type):
    """
    Creates a routing-aware managed session factory that directs read operations to a
    read replica and write operations to the primary database.

    When a read replica URI is configured, read-only operations (marked with
    ``read_only=True``) use the read replica's session, while all other operations
    use the primary (write) session. If no read replica is configured, both session
    makers should be identical and all operations go to the primary database.

    Args:
        write_session_maker: SQLAlchemy ``sessionmaker`` bound to the primary (write) engine.
        read_session_maker: SQLAlchemy ``sessionmaker`` bound to the read replica engine.
        db_type: Database type string (e.g. ``"sqlite"``) forwarded to
            ``_get_managed_session_maker`` for dialect-specific session configuration.

    Returns:
        A context-manager factory accepting an optional ``read_only`` keyword argument.
    """
    _write = _get_managed_session_maker(write_session_maker, db_type)
    _read = _get_managed_session_maker(read_session_maker, db_type)

    @contextmanager
    def make_managed_session(read_only=True):
        with (_read if read_only else _write)(read_only=read_only) as session:
            yield session

    return make_managed_session


def _get_alembic_config(db_url, alembic_dir=None):
    """
    Constructs an alembic Config object referencing the specified database and migration script
    directory.

    Args:
        db_url: Database URL, like sqlite:///<absolute-path-to-local-db-file>. See
            https://docs.sqlalchemy.org/en/13/core/engines.html#database-urls for a full list of
            valid database URLs.
        alembic_dir: Path to migration script directory. Uses canonical migration script
            directory under mlflow/alembic if unspecified. TODO: remove this argument in MLflow 1.1,
            as it's only used to run special migrations for pre-1.0 users to remove duplicate
            constraint names.
    """
    from alembic.config import Config

    final_alembic_dir = (
        os.path.join(_get_package_dir(), "store", "db_migrations")
        if alembic_dir is None
        else alembic_dir
    )
    # Escape any '%' that appears in a db_url. This could be in a password,
    # url, or anything that is part of a potentially complex database url
    db_url = db_url.replace("%", "%%")
    config = Config(os.path.join(final_alembic_dir, "alembic.ini"))
    config.set_main_option("script_location", final_alembic_dir)
    config.set_main_option("sqlalchemy.url", db_url)
    return config


def _check_sqlite_version(db_url: str) -> None:
    """
    Check if SQLite version supports required features.

    MLflow requires SQLite 3.31.0 or higher for computed columns support.
    Raises MlflowException if the version is too old.
    """
    if not db_url.startswith("sqlite:"):
        return

    version_str = sqlite3.sqlite_version
    try:
        sqlite_version = Version(version_str)
    except Exception:
        return
    min_version_str = "3.31.0"
    if sqlite_version < Version(min_version_str):
        raise MlflowException(
            f"MLflow requires SQLite >= {min_version_str} for SQL based "
            f"store, but found {version_str}. Please upgrade your SQLite. "
            f"See https://www.sqlite.org/download.html for installation options."
        )


def _upgrade_db(engine):
    """
    Upgrade the schema of an MLflow tracking database to the latest supported version.
    Note that schema migrations can be slow and are not guaranteed to be transactional -
    we recommend taking a backup of your database before running migrations.

    Args:
        engine: SQLAlchemy engine connected to the database to upgrade.
    """
    # alembic adds significant import time, so we import it lazily
    from alembic import command

    db_url = str(engine.url)
    # Check SQLite version before running migrations
    _check_sqlite_version(db_url)
    _logger.info("Updating database tables")
    config = _get_alembic_config(db_url)
    # Initialize a shared connection to be used for the database upgrade, ensuring that
    # any connection-dependent state (e.g., the state of an in-memory database) is preserved
    # for reference by the upgrade routine. For more information, see
    # https://alembic.sqlalchemy.org/en/latest/cookbook.html#sharing-a-
    # connection-with-a-series-of-migration-commands-and-environments
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "heads")


def _get_schema_version(engine):
    with engine.connect() as connection:
        mc = MigrationContext.configure(connection)
        return mc.get_current_revision()


def _make_parent_dirs_if_sqlite(db_uri: str) -> None:
    """Create parent directories for SQLite database file if they don't exist."""
    if not db_uri.startswith("sqlite:///"):
        return
    # Use the path SQLAlchemy opens, which may be URL-decoded depending on its version.
    # Skip in-memory databases (:memory: or empty path)
    db_path = sqlalchemy.engine.make_url(db_uri).database
    if db_path and db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)


def get_current_time_millis_expression(db_type: str) -> BinaryExpression:
    """
    Make a SQL expression that gets the current time from the database clock in milliseconds since
    the Unix epoch

    Args:
        db_type: The database dialect string (``postgresql``, ``mysql``, ``sqlite``, ``mssql``).

    Returns:
        A SQLAlchemy binary expression. Use it in a query the same way you use a literal value.

    Raises:
        MlflowException: If ``db_type`` is not a supported dialect.
    """

    if db_type == POSTGRES:
        return func.floor(func.extract("epoch", func.now()) * 1000)

    if db_type == MYSQL:
        epoch = "1970-01-01 00:00:00"
        utc_now = func.utc_timestamp(3)
        microseconds_since_epoch = func.timestampdiff(literal_column("MICROSECOND"), epoch, utc_now)
        return func.floor(microseconds_since_epoch / 1000)

    if db_type == SQLITE:
        milliseconds_per_day = 24 * 3600 * 1000
        fractional_days_since_unix_epoch = func.julianday("now") - func.julianday("1970-01-01")
        return func.cast(fractional_days_since_unix_epoch * milliseconds_per_day, BigInteger)

    if db_type == MSSQL:
        return func.datediff_big(literal_column("MILLISECOND"), "1970-01-01", func.sysutcdatetime())

    raise MlflowException.invalid_parameter_value(f"Unsupported db type: {db_type}")


def create_sqlalchemy_engine_with_retry(db_uri):
    _make_parent_dirs_if_sqlite(db_uri)
    attempts = 0
    while True:
        attempts += 1
        engine = create_sqlalchemy_engine(db_uri)
        try:
            sqlalchemy.inspect(engine)
            return engine
        except Exception as e:
            if attempts < MAX_RETRY_COUNT:
                sleep_duration = 0.1 * ((2**attempts) - 1)
                _logger.warning(
                    "SQLAlchemy engine could not be created. The following exception is caught.\n"
                    "%s\nOperation will be retried in %.1f seconds",
                    e,
                    sleep_duration,
                )
                time.sleep(sleep_duration)
                continue
            raise


def create_sqlalchemy_engine(db_uri):
    pool_size = MLFLOW_SQLALCHEMYSTORE_POOL_SIZE.get()
    pool_max_overflow = MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW.get()
    pool_recycle = MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE.get()
    echo = MLFLOW_SQLALCHEMYSTORE_ECHO.get()
    poolclass = MLFLOW_SQLALCHEMYSTORE_POOLCLASS.get()
    kwargs = {}
    # Send argument only if they have been injected.
    # Some engine does not support them (for example sqllite)
    if pool_size is not None:
        kwargs["pool_size"] = pool_size
    if pool_max_overflow is not None:
        kwargs["max_overflow"] = pool_max_overflow
    if pool_recycle:
        kwargs["pool_recycle"] = pool_recycle
    if echo:
        kwargs["echo"] = echo
    if poolclass:
        pool_class_map = {
            "AssertionPool": AssertionPool,
            "AsyncAdaptedQueuePool": AsyncAdaptedQueuePool,
            "NullPool": NullPool,
            "QueuePool": QueuePool,
            "SingletonThreadPool": SingletonThreadPool,
            "StaticPool": StaticPool,
        }
        try:
            # FallbackAsyncAdaptedQueuePool was removed in SQLAlchemy 2.1
            from sqlalchemy.pool import FallbackAsyncAdaptedQueuePool

            pool_class_map["FallbackAsyncAdaptedQueuePool"] = FallbackAsyncAdaptedQueuePool
        except ImportError:
            pass
        if poolclass not in pool_class_map:
            list_str = " ".join(pool_class_map.keys())
            err_str = (
                f"Invalid poolclass parameter: {poolclass}. Set environment variable "
                f"poolclass to empty or one of the following values: {list_str}"
            )
            _logger.warning(err_str)
            raise ValueError(err_str)
        kwargs["poolclass"] = pool_class_map[poolclass]
    if kwargs:
        _logger.info("Create SQLAlchemy engine with pool options %s", kwargs)

    # Handle MySQL SSL certificates via connect_args
    if db_uri.startswith("mysql"):
        connect_args = {
            k: v
            for k, v in {
                "ssl_ca": MLFLOW_MYSQL_SSL_CA.get(),
                "ssl_cert": MLFLOW_MYSQL_SSL_CERT.get(),
                "ssl_key": MLFLOW_MYSQL_SSL_KEY.get(),
            }.items()
            if v
        }
        if connect_args:
            kwargs["connect_args"] = connect_args

    engine = sqlalchemy.create_engine(db_uri, pool_pre_ping=True, **kwargs)

    # Register custom functions for SQLite
    if db_uri.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _register_sqlite_functions(dbapi_conn, connection_record):
            connection_info = connection_record.info

            # Register REGEXP function to enable RLIKE operator support. Patterns come from
            # search filters, and the standard library `re` cannot stop a match that backtracks
            # heavily and holds the GIL throughout it. `regex` takes a timeout and releases the
            # GIL while it matches.
            def regexp(pattern, string):
                if string is None or pattern is None:
                    return False
                budget = connection_info.get(_SQLITE_REGEXP_BUDGET_KEY)
                if budget is None:
                    budget = _SqliteRegexpBudget(_get_sqlite_regexp_timeout_seconds())
                    connection_info[_SQLITE_REGEXP_BUDGET_KEY] = budget
                return budget.search(pattern, string)

            dbapi_conn.create_function("regexp", 2, regexp)

            # Register PERCENTILE aggregate function (PERCENTILE_CONT with linear interpolation)
            class PercentileAggregate:
                def __init__(self):
                    self.values = []
                    self.percentile_value = None

                def step(self, value, percentile):
                    if value is not None:
                        self.values.append(float(value))
                    if self.percentile_value is None and percentile is not None:
                        self.percentile_value = float(percentile)

                def finalize(self):
                    if not self.values or self.percentile_value is None:
                        return None

                    sorted_values = sorted(self.values)
                    n = len(sorted_values)
                    percentile_ratio = self.percentile_value / 100.0

                    # Linear interpolation: index = percentile_ratio * (n - 1)
                    index = percentile_ratio * (n - 1)
                    lower_idx = int(index)
                    upper_idx = min(lower_idx + 1, n - 1)
                    fraction = index - lower_idx

                    return sorted_values[lower_idx] + fraction * (
                        sorted_values[upper_idx] - sorted_values[lower_idx]
                    )

            dbapi_conn.create_aggregate("percentile", 2, PercentileAggregate)

        @event.listens_for(engine, "before_cursor_execute")
        def _reset_sqlite_regexp_budget(conn, cursor, statement, parameters, context, executemany):
            conn.info.pop(_SQLITE_REGEXP_BUDGET_KEY, None)

        # The budget has to outlive the statement, because SQLite calls REGEXP while the rows
        # are fetched. It holds the compiled patterns, which can take megabytes, so it does
        # not stay with a connection that waits in the pool for its next statement.
        @event.listens_for(engine, "checkin")
        def _drop_sqlite_regexp_budget(dbapi_conn, connection_record):
            connection_record.info.pop(_SQLITE_REGEXP_BUDGET_KEY, None)

        @event.listens_for(engine, "handle_error")
        def _raise_if_sqlite_regexp_failed(context):
            # No connection means the error happened while connecting.
            if context.connection is None:
                return
            budget = context.connection.info.get(_SQLITE_REGEXP_BUDGET_KEY)
            if budget is None:
                return
            # Without this, the error reaches the client as a retryable TEMPORARILY_UNAVAILABLE.
            if budget.failure is not None:
                raise budget.failure
            if budget.exhausted:
                raise MlflowException.invalid_parameter_value(
                    "The query was cancelled because evaluating its RLIKE patterns took longer "
                    f"than the {budget.limit_seconds} second limit set by "
                    f"{MLFLOW_SQLITE_REGEXP_TIMEOUT_SECONDS}. Simplify the patterns or increase "
                    "the limit."
                )

    # SQLAlchemy's MSSQL dialect calls the base fetch_clause() which generates
    # "FETCH FIRST n ROWS ONLY" but SQL Server requires "FETCH NEXT n ROWS ONLY".
    # Register an event listener to rewrite the generated SQL before execution.
    if db_uri.startswith("mssql"):

        @event.listens_for(engine, "before_cursor_execute", retval=True)
        def _fix_mssql_fetch_syntax(conn, cursor, statement, parameters, context, executemany):
            if " FETCH FIRST " in statement:
                statement = statement.replace(" FETCH FIRST ", " FETCH NEXT ")
            return statement, parameters

    return engine

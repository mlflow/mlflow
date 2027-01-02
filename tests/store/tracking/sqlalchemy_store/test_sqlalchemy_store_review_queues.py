import time
from unittest import mock

import pytest
from sqlalchemy import Delete, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from mlflow.exceptions import MlflowException
from mlflow.genai.label_schemas.label_schemas import InputPassFail
from mlflow.genai.review_queues import ReviewItemType, ReviewQueueType, ReviewStatus
from mlflow.genai.review_queues.validation import (
    MAX_ASSIGNED_USERS,
    MAX_CUSTOM_QUEUES_PER_EXPERIMENT,
    MAX_ITEM_IDS_PER_ADD_REQUEST,
    MAX_ITEMS_PER_QUEUE,
)
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    PERMISSION_DENIED,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.store.tracking.dbmodels.models import SqlReviewQueue, SqlReviewQueueItem

from tests.store.tracking.sqlalchemy_store.conftest import _create_experiments, _create_trace

pytestmark = pytest.mark.notrackingurimock


def _pass_fail(store, experiment_id, name):
    return store.create_label_schema(
        experiment_id=experiment_id,
        name=name,
        type="feedback",
        input=InputPassFail(positive_label="Yes", negative_label="No"),
    )


def _assert_error_code(exc_info, error_code):
    assert exc_info.value.error_code == ErrorCode.Name(error_code)


def _insert_pending_items(store, queue_id, count):
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add_all(
            SqlReviewQueueItem(
                queue_id=queue_id,
                item_type=str(ReviewItemType.TRACE),
                item_id=f"tr-fill-{i}",
                status=str(ReviewStatus.PENDING),
                creation_time_ms=0,
                last_update_time_ms=0,
            )
            for i in range(count)
        )


def _count_items(store, queue_id):
    with store.ManagedSessionMaker() as session:
        return session.query(SqlReviewQueueItem).filter_by(queue_id=queue_id).count()


# --------------------------------------------------------------------------
# Create
# --------------------------------------------------------------------------


def test_create_user_queue_defaults_to_all_schemas_and_single_user(store):
    exp_id = _create_experiments(store, "user_queue")
    queue = store.create_review_queue(exp_id, name="Alice", queue_type="user")

    assert queue.queue_id.startswith(SqlReviewQueue.QUEUE_ID_PREFIX)
    assert queue.experiment_id == exp_id
    # The user identifier is normalized (lowercased) and becomes the name.
    assert queue.name == "alice"
    assert queue.queue_type == ReviewQueueType.USER
    assert queue.users == ["alice"]
    # User queues attach no schemas; they resolve to all at read time.
    assert queue.schema_ids == []
    assert queue.creation_time_ms > 0
    assert queue.last_update_time_ms == queue.creation_time_ms


@pytest.mark.parametrize(
    ("name", "expected_key"),
    [("Foo", "foo"), ("BAR", "bar"), ("CAFÉ", "café")],
)
def test_name_assignment_derives_name_key(name, expected_key):
    # The @validates hook keeps name_key = name.lower() on any ORM name
    # assignment, so the store never sets it by hand. Uses Python's Unicode-aware
    # lower (consistent across dialects), covering both the constructor and a
    # later reassignment.
    constructed = SqlReviewQueue(queue_id="rq-x", experiment_id=1, name=name, queue_type="custom")
    assert constructed.name_key == expected_key

    reassigned = SqlReviewQueue(queue_id="rq-y", experiment_id=1, name="seed", queue_type="custom")
    reassigned.name = name
    assert reassigned.name_key == expected_key


def test_create_custom_queue_with_users_and_schema_subset(store):
    exp_id = _create_experiments(store, "custom_queue")
    ls1 = _pass_fail(store, exp_id, "quality")
    ls2 = _pass_fail(store, exp_id, "safety")

    queue = store.create_review_queue(
        exp_id,
        name="Q3 hallucinations",
        queue_type="custom",
        created_by="kris",
        users=["Bob", "Carol"],
        schema_ids=[ls1.schema_id],
    )

    assert queue.queue_type == ReviewQueueType.CUSTOM
    assert queue.name == "Q3 hallucinations"
    assert queue.created_by == "kris"
    assert queue.users == ["bob", "carol"]
    assert queue.schema_ids == [ls1.schema_id]
    assert ls2.schema_id not in queue.schema_ids


def test_create_custom_queue_with_no_users(store):
    exp_id = _create_experiments(store, "open_queue")
    queue = store.create_review_queue(exp_id, name="open", queue_type="custom")
    assert queue.users == []
    assert queue.schema_ids == []


def test_create_user_queue_rejects_schema_ids(store):
    exp_id = _create_experiments(store, "user_queue_schema")
    ls = _pass_fail(store, exp_id, "quality")
    with pytest.raises(MlflowException, match="cannot have explicitly-attached schemas") as exc:
        store.create_review_queue(
            exp_id, name="alice", queue_type="user", schema_ids=[ls.schema_id]
        )
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_user_queue_rejects_mismatched_users(store):
    exp_id = _create_experiments(store, "user_queue_users")
    with pytest.raises(MlflowException, match="exactly one assigned user equal to its name") as exc:
        store.create_review_queue(exp_id, name="alice", queue_type="user", users=["bob"])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_custom_queue_rejects_reserved_name(store):
    exp_id = _create_experiments(store, "reserved")
    with pytest.raises(MlflowException, match="reserved queue name") as exc:
        store.create_review_queue(exp_id, name="default", queue_type="custom")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_user_queue_allows_reserved_default_name(store):
    exp_id = _create_experiments(store, "default_user_queue")
    queue = store.create_review_queue(exp_id, name="default", queue_type="user")
    assert queue.name == "default"
    assert queue.users == ["default"]


def test_create_rejects_unknown_queue_type(store):
    exp_id = _create_experiments(store, "bad_type")
    with pytest.raises(MlflowException, match="`queue_type` must be one of") as exc:
        store.create_review_queue(exp_id, name="x", queue_type="nonsense")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_rejects_schema_from_other_experiment(store):
    exp_a = _create_experiments(store, "exp_a")
    exp_b = _create_experiments(store, "exp_b")
    ls_b = _pass_fail(store, exp_b, "quality")
    with pytest.raises(MlflowException, match="not found for experiment") as exc:
        store.create_review_queue(exp_a, name="q", queue_type="custom", schema_ids=[ls_b.schema_id])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_duplicate_name_raises(store):
    exp_id = _create_experiments(store, "dup")
    store.create_review_queue(exp_id, name="dupe", queue_type="custom")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_review_queue(exp_id, name="dupe", queue_type="custom")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


def test_create_custom_name_collides_case_insensitively(store):
    # Names are unique case-insensitively, so `Foo` and `foo` can't coexist
    # (the display casing is preserved on the one that wins).
    exp_id = _create_experiments(store, "dup_ci")
    store.create_review_queue(exp_id, name="Foo", queue_type="custom")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_review_queue(exp_id, name="foo", queue_type="custom")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)
    # The losing create doesn't mutate the winner: its display casing survives.
    assert store.get_review_queue_by_name(exp_id, name="foo").name == "Foo"


def test_create_custom_collides_with_user_queue_case_insensitively(store):
    # Custom and user queues share the name space; a custom name that matches a
    # user queue's (normalized) name case-insensitively is rejected.
    exp_id = _create_experiments(store, "cross_type_ci")
    store.create_review_queue(exp_id, name="alice", queue_type="user")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_review_queue(exp_id, name="Alice", queue_type="custom")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)
    # The surviving queue is still the original user queue, not a custom one.
    assert store.get_review_queue_by_name(exp_id, name="alice").queue_type == ReviewQueueType.USER


def test_create_duplicate_case_variant_race_maps_to_already_exists(store):
    # The concurrency guard must hold for a case-variant collision too: when the
    # loser of a race misses the pre-check, the unique (experiment_id, name_key)
    # constraint rejects the insert, and the disambiguating re-query (keyed on
    # name_key) must classify it as a duplicate -> RESOURCE_ALREADY_EXISTS, not a
    # leaked IntegrityError.
    exp_id = _create_experiments(store, "dup_ci_race")
    store.create_review_queue(exp_id, name="Foo", queue_type="custom")

    real_review_queue_query = type(store)._review_queue_query
    calls = {"n": 0}

    # Stub only the pre-check (the first `_review_queue_query`) into a miss. The
    # handler's disambiguating re-query uses `session.query(SqlReviewQueue)`
    # directly and is intentionally left unmocked, so it runs against the real DB
    # and exercises the genuine IntegrityError path: removing the disambiguation
    # would leak a raw IntegrityError and fail the `match="already exists"` below.
    def first_call_misses(self, session):
        calls["n"] += 1
        if calls["n"] == 1:
            empty = mock.MagicMock()
            empty.filter.return_value.one_or_none.return_value = None
            return empty
        return real_review_queue_query(self, session)

    with mock.patch.object(type(store), "_review_queue_query", first_call_misses):
        with pytest.raises(MlflowException, match="already exists") as exc:
            store.create_review_queue(exp_id, name="foo", queue_type="custom")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


def test_get_review_queue_by_name_is_case_insensitive(store):
    exp_id = _create_experiments(store, "by_name_ci")
    created = store.create_review_queue(exp_id, name="Foo", queue_type="custom")
    found = store.get_review_queue_by_name(exp_id, name="FOO")
    assert found.queue_id == created.queue_id
    assert found.name == "Foo"


def test_create_against_missing_experiment_raises(store):
    with pytest.raises(MlflowException, match="No Experiment with id") as exc:
        store.create_review_queue("999999", name="q", queue_type="custom")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_same_name_different_experiments_coexist(store):
    exp_a = _create_experiments(store, "coexist_a")
    exp_b = _create_experiments(store, "coexist_b")
    qa = store.create_review_queue(exp_a, name="shared", queue_type="custom")
    qb = store.create_review_queue(exp_b, name="shared", queue_type="custom")
    assert qa.queue_id != qb.queue_id


def test_create_custom_queue_accepts_users_at_cap(store):
    exp_id = _create_experiments(store, "cap_at_limit")
    at_cap = [f"u{i:02d}" for i in range(MAX_ASSIGNED_USERS)]
    queue = store.create_review_queue(exp_id, name="full", queue_type="custom", users=at_cap)
    assert queue.users == at_cap


def test_create_custom_queue_rejects_users_over_cap(store):
    exp_id = _create_experiments(store, "cap_over")
    with pytest.raises(MlflowException, match="at most 16 assigned users") as exc:
        store.create_review_queue(
            exp_id,
            name="too_many",
            queue_type="custom",
            users=[f"u{i:02d}" for i in range(MAX_ASSIGNED_USERS + 1)],
        )
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_custom_queue_caps_after_dedup(store):
    exp_id = _create_experiments(store, "cap_dedup")
    # 17 raw users that de-duplicate to 16 are accepted: the cap is checked on the
    # de-duplicated set, not the raw input.
    deduped = [f"u{i:02d}" for i in range(MAX_ASSIGNED_USERS)]
    queue = store.create_review_queue(
        exp_id, name="dupes", queue_type="custom", users=[*deduped, "u00"]
    )
    assert queue.users == deduped


def test_update_custom_queue_rejects_users_over_cap(store):
    exp_id = _create_experiments(store, "cap_update")
    queue = store.create_review_queue(exp_id, name="growing", queue_type="custom", users=["a"])
    with pytest.raises(MlflowException, match="at most 16 assigned users") as exc:
        store.update_review_queue(
            queue.queue_id, users=[f"u{i:02d}" for i in range(MAX_ASSIGNED_USERS + 1)]
        )
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_create_custom_queue_rejects_queue_over_experiment_cap(store):
    exp_id = _create_experiments(store, "queue_cap")
    for i in range(MAX_CUSTOM_QUEUES_PER_EXPERIMENT):
        store.create_review_queue(exp_id, name=f"q{i}", queue_type="custom")

    with pytest.raises(MlflowException, match="maximum of 25 custom review queues") as exc:
        store.create_review_queue(exp_id, name="one_too_many", queue_type="custom")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)
    names = {q.name for q in store.list_review_queues(exp_id)}
    assert len(names) == MAX_CUSTOM_QUEUES_PER_EXPERIMENT
    assert "one_too_many" not in names


def test_user_queue_is_not_counted_toward_queue_cap(store):
    exp_id = _create_experiments(store, "queue_cap_user")
    for i in range(MAX_CUSTOM_QUEUES_PER_EXPERIMENT):
        store.create_review_queue(exp_id, name=f"q{i}", queue_type="custom")

    queue = store.get_or_create_user_queue(exp_id, user="alice")
    assert queue.queue_type == ReviewQueueType.USER


# --------------------------------------------------------------------------
# get_or_create_user_queue
# --------------------------------------------------------------------------


def test_get_or_create_user_queue_is_idempotent(store):
    exp_id = _create_experiments(store, "goc")
    first = store.get_or_create_user_queue(exp_id, user="Alice")
    second = store.get_or_create_user_queue(exp_id, user="alice")
    assert first.queue_id == second.queue_id
    assert first.queue_type == ReviewQueueType.USER
    assert first.users == ["alice"]


def test_get_or_create_user_queue_finds_existing_created_queue(store):
    exp_id = _create_experiments(store, "goc_existing")
    created = store.create_review_queue(exp_id, name="bob", queue_type="user")
    fetched = store.get_or_create_user_queue(exp_id, user="bob")
    assert fetched.queue_id == created.queue_id


def test_get_or_create_user_queue_rejects_custom_name_collision(store):
    exp_id = _create_experiments(store, "goc_collision")
    # A custom queue squatting on the user's normalized name must not be
    # returned as if it were the user's personal queue.
    store.create_review_queue(exp_id, name="alice", queue_type="custom")
    with pytest.raises(MlflowException, match="non-user queue named") as exc:
        store.get_or_create_user_queue(exp_id, user="Alice")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


# --------------------------------------------------------------------------
# Get / get-by-name / list
# --------------------------------------------------------------------------


def test_get_review_queue(store):
    exp_id = _create_experiments(store, "get")
    created = store.create_review_queue(exp_id, name="q", queue_type="custom", users=["bob"])
    fetched = store.get_review_queue(created.queue_id)
    assert fetched.queue_id == created.queue_id
    assert fetched.users == ["bob"]


def test_get_review_queue_missing_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.get_review_queue("rq-does-not-exist")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_get_review_queue_by_name(store):
    exp_id = _create_experiments(store, "by_name")
    created = store.create_review_queue(exp_id, name="My Queue", queue_type="custom")
    fetched = store.get_review_queue_by_name(exp_id, name="My Queue")
    assert fetched.queue_id == created.queue_id


def test_get_review_queue_by_name_missing_raises(store):
    exp_id = _create_experiments(store, "by_name_missing")
    with pytest.raises(MlflowException, match="not found") as exc:
        store.get_review_queue_by_name(exp_id, name="nope")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_list_review_queues_newest_first(store):
    exp_id = _create_experiments(store, "list_order")
    q1 = store.create_review_queue(exp_id, name="first", queue_type="custom")
    # Sleep so creation_time_ms differs: SQLite's millisecond resolution can
    # collide on back-to-back creates, leaving the queue_id tiebreaker to decide
    # order and making the assertion flaky.
    time.sleep(0.005)
    q2 = store.create_review_queue(exp_id, name="second", queue_type="custom")
    listed = store.list_review_queues(exp_id)
    assert [q.queue_id for q in listed] == [q2.queue_id, q1.queue_id]


def test_list_review_queues_filtered_by_user(store):
    exp_id = _create_experiments(store, "list_user")
    store.create_review_queue(exp_id, name="alice", queue_type="user")
    custom = store.create_review_queue(
        exp_id, name="team", queue_type="custom", users=["alice", "bob"]
    )
    store.create_review_queue(exp_id, name="solo", queue_type="custom", users=["carol"])

    alice_queues = {q.name for q in store.list_review_queues(exp_id, user="Alice")}
    assert alice_queues == {"alice", "team"}

    bob_queues = {q.name for q in store.list_review_queues(exp_id, user="bob")}
    assert bob_queues == {"team"}

    assert custom.users == ["alice", "bob"]


def test_list_review_queues_filtered_by_item(store):
    exp_id = _create_experiments(store, "list_item")
    has_trace = store.create_review_queue(exp_id, name="with-trace", queue_type="custom")
    also_has = store.create_review_queue(exp_id, name="also-with-trace", queue_type="custom")
    store.create_review_queue(exp_id, name="without-trace", queue_type="custom")
    store.add_items_to_review_queue(has_trace.queue_id, item_ids=["tr-1"])
    store.add_items_to_review_queue(also_has.queue_id, item_ids=["tr-1", "tr-2"])

    # Only the queues containing tr-1 come back.
    containing = {q.name for q in store.list_review_queues(exp_id, item_id="tr-1")}
    assert containing == {"with-trace", "also-with-trace"}

    # tr-2 is in only one of them.
    assert {q.name for q in store.list_review_queues(exp_id, item_id="tr-2")} == {"also-with-trace"}

    # An item in no queue yields nothing.
    assert {q.name for q in store.list_review_queues(exp_id, item_id="tr-absent")} == set()


def test_list_review_queues_scopes_to_assigned_user(store):
    exp_id = _create_experiments(store, "list_scoped")
    store.get_or_create_user_queue(exp_id, user="default")
    store.create_review_queue(exp_id, name="solo", queue_type="custom", users=["carol"])

    # A user's scoped list contains only the queues they are assigned to; the
    # no-auth 'default' user queue belongs to 'default', not bob, so it is not
    # included for bob (neither is the 'solo' queue, which bob is not on).
    bob_queues = {q.name for q in store.list_review_queues(exp_id, user="bob")}
    assert bob_queues == set()


def test_list_review_queues_pagination(store):
    exp_id = _create_experiments(store, "list_paginate")
    for i in range(5):
        store.create_review_queue(exp_id, name=f"q{i}", queue_type="custom")
    page1 = store.list_review_queues(exp_id, max_results=2)
    assert len(page1) == 2
    assert page1.token is not None
    page2 = store.list_review_queues(exp_id, max_results=2, page_token=page1.token)
    assert len(page2) == 2
    page3 = store.list_review_queues(exp_id, max_results=2, page_token=page2.token)
    assert len(page3) == 1
    assert page3.token is None
    all_ids = {q.queue_id for q in [*page1, *page2, *page3]}
    assert len(all_ids) == 5


def _fill_queue(store, queue_id, *, pending, complete):
    item_ids = [f"tr-{i}" for i in range(pending + complete)]
    store.add_items_to_review_queue(queue_id, item_ids=item_ids)
    for item_id in item_ids[pending:]:
        store.set_review_queue_item_status(
            queue_id, item_id=item_id, status="complete", completed_by="bob"
        )


def test_get_and_list_review_queues_return_item_counts(store):
    exp_id = _create_experiments(store, "item_counts")
    full = store.create_review_queue(exp_id, name="full", queue_type="custom")
    empty = store.create_review_queue(exp_id, name="empty", queue_type="custom")
    _fill_queue(store, full.queue_id, pending=3, complete=2)

    expected = {full.queue_id: (5, 3), empty.queue_id: (0, 0)}
    fetched = [store.get_review_queue(queue_id) for queue_id in expected]
    fetched += [store.get_review_queue_by_name(exp_id, name=name) for name in ("full", "empty")]
    listed = store.list_review_queues(exp_id)
    assert len(listed) == 2
    for read in [*fetched, *listed]:
        assert (read.total_item_count, read.pending_item_count) == expected[read.queue_id]
        # Zero counts are set on the proto, not left absent.
        proto = read.to_proto()
        assert proto.HasField("total_item_count")
        assert proto.HasField("pending_item_count")


def test_item_counts_follow_status_changes(store):
    exp_id = _create_experiments(store, "item_counts_status")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    _fill_queue(store, queue.queue_id, pending=3, complete=2)

    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-0", status="complete", completed_by="bob"
    )

    fetched = store.get_review_queue(queue.queue_id)
    assert (fetched.total_item_count, fetched.pending_item_count) == (5, 2)


def test_list_review_queues_loads_item_counts_in_one_query(store):
    exp_id = _create_experiments(store, "item_counts_batched")
    for i in range(20):
        queue = store.create_review_queue(exp_id, name=f"q{i}", queue_type="custom")
        store.add_items_to_review_queue(
            queue.queue_id, item_ids=[f"tr-{j}" for j in range(i % 3 + 1)]
        )

    count_queries = []

    def capture_count(_conn, _cursor, statement, *_args):
        if "count(" in statement.lower() and SqlReviewQueueItem.__tablename__ in statement:
            count_queries.append(statement)

    event.listen(store.engine, "before_cursor_execute", capture_count)
    try:
        queues = store.list_review_queues(exp_id)
    finally:
        event.remove(store.engine, "before_cursor_execute", capture_count)

    assert len(count_queries) == 1
    assert {q.name: q.total_item_count for q in queues} == {f"q{i}": i % 3 + 1 for i in range(20)}
    assert all(q.pending_item_count == q.total_item_count for q in queues)


def test_get_review_queue_without_item_counts_skips_count_query(store):
    exp_id = _create_experiments(store, "item_counts_skipped")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    _fill_queue(store, queue.queue_id, pending=2, complete=1)

    count_queries = []

    def capture_count(_conn, _cursor, statement, *_args):
        if "count(" in statement.lower() and SqlReviewQueueItem.__tablename__ in statement:
            count_queries.append(statement)

    event.listen(store.engine, "before_cursor_execute", capture_count)
    try:
        fetched = [
            store.get_review_queue(queue.queue_id, with_item_counts=False),
            store.get_review_queue_by_name(exp_id, name="q", with_item_counts=False),
        ]
    finally:
        event.remove(store.engine, "before_cursor_execute", capture_count)

    assert count_queries == []
    for read in fetched:
        assert read.queue_id == queue.queue_id
        assert read.total_item_count is None
        assert read.pending_item_count is None


def test_create_update_and_get_or_create_leave_item_counts_unset(store):
    exp_id = _create_experiments(store, "item_counts_unset")
    created = store.create_review_queue(exp_id, name="q", queue_type="custom")
    updated = store.update_review_queue(created.queue_id, name="renamed")
    user_queue = store.get_or_create_user_queue(exp_id, user="alice")
    _fill_queue(store, user_queue.queue_id, pending=1, complete=0)
    # The second call returns the existing queue, not a newly created one.
    existing_user_queue = store.get_or_create_user_queue(exp_id, user="alice")
    assert existing_user_queue.queue_id == user_queue.queue_id
    for queue in (created, updated, user_queue, existing_user_queue):
        assert queue.total_item_count is None
        assert queue.pending_item_count is None
        assert not queue.to_proto().HasField("total_item_count")


# --------------------------------------------------------------------------
# Update
# --------------------------------------------------------------------------


def test_update_custom_queue_replaces_users_and_schemas(store):
    exp_id = _create_experiments(store, "update")
    ls1 = _pass_fail(store, exp_id, "quality")
    ls2 = _pass_fail(store, exp_id, "safety")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["bob"], schema_ids=[ls1.schema_id]
    )

    updated = store.update_review_queue(
        queue.queue_id, users=["dave", "erin"], schema_ids=[ls1.schema_id, ls2.schema_id]
    )
    assert updated.users == ["dave", "erin"]
    assert sorted(updated.schema_ids) == sorted([ls1.schema_id, ls2.schema_id])
    assert updated.last_update_time_ms >= queue.creation_time_ms


def test_update_with_empty_lists_clears_associations(store):
    exp_id = _create_experiments(store, "update_clear")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["bob"], schema_ids=[ls.schema_id]
    )
    updated = store.update_review_queue(queue.queue_id, users=[], schema_ids=[])
    assert updated.users == []
    assert updated.schema_ids == []


def test_update_only_users_leaves_schemas_untouched(store):
    exp_id = _create_experiments(store, "update_partial")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["bob"], schema_ids=[ls.schema_id]
    )
    updated = store.update_review_queue(queue.queue_id, users=["dave"])
    assert updated.users == ["dave"]
    assert updated.schema_ids == [ls.schema_id]


def test_update_user_queue_raises(store):
    exp_id = _create_experiments(store, "update_user_queue")
    queue = store.create_review_queue(exp_id, name="alice", queue_type="user")
    with pytest.raises(MlflowException, match="fixed and cannot be updated") as exc:
        store.update_review_queue(queue.queue_id, users=["bob"])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_update_missing_queue_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.update_review_queue("rq-missing", users=["bob"])
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_update_rejects_schema_from_other_experiment(store):
    exp_a = _create_experiments(store, "update_xexp_a")
    exp_b = _create_experiments(store, "update_xexp_b")
    ls_b = _pass_fail(store, exp_b, "quality")
    queue = store.create_review_queue(exp_a, name="q", queue_type="custom")
    with pytest.raises(MlflowException, match="not found for experiment") as exc:
        store.update_review_queue(queue.queue_id, schema_ids=[ls_b.schema_id])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_update_questions_locked_once_traces_assigned(store):
    exp_id = _create_experiments(store, "update_locked")
    ls1 = _pass_fail(store, exp_id, "quality")
    ls2 = _pass_fail(store, exp_id, "safety")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", schema_ids=[ls1.schema_id]
    )
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    with pytest.raises(MlflowException, match="locked once items are assigned") as exc:
        store.update_review_queue(queue.queue_id, schema_ids=[ls1.schema_id, ls2.schema_id])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_update_users_allowed_after_traces_assigned(store):
    exp_id = _create_experiments(store, "update_users_with_traces")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["bob"], schema_ids=[ls.schema_id]
    )
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    # Questions are locked, but assigned users stay editable.
    updated = store.update_review_queue(queue.queue_id, users=["dave"])
    assert updated.users == ["dave"]
    assert updated.schema_ids == [ls.schema_id]


def test_update_questions_allowed_after_traces_detached(store):
    exp_id = _create_experiments(store, "update_after_detach")
    ls1 = _pass_fail(store, exp_id, "quality")
    ls2 = _pass_fail(store, exp_id, "safety")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", schema_ids=[ls1.schema_id]
    )
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    store.remove_items_from_review_queue(queue.queue_id, item_ids=["tr-1"])
    # With the queue empty again, questions can be edited.
    updated = store.update_review_queue(queue.queue_id, schema_ids=[ls1.schema_id, ls2.schema_id])
    assert sorted(updated.schema_ids) == sorted([ls1.schema_id, ls2.schema_id])


def test_update_renames_custom_queue(store):
    exp_id = _create_experiments(store, "rename")
    queue = store.create_review_queue(exp_id, name="old name", queue_type="custom")
    updated = store.update_review_queue(queue.queue_id, name="new name")
    assert updated.name == "new name"
    assert store.get_review_queue_by_name(exp_id, name="new name").queue_id == queue.queue_id


def test_update_rename_leaves_associations_untouched(store):
    exp_id = _create_experiments(store, "rename_partial")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="before", queue_type="custom", users=["bob"], schema_ids=[ls.schema_id]
    )
    updated = store.update_review_queue(queue.queue_id, name="after")
    assert updated.name == "after"
    assert updated.users == ["bob"]
    assert updated.schema_ids == [ls.schema_id]


def test_update_rename_to_existing_name_raises(store):
    exp_id = _create_experiments(store, "rename_clash")
    store.create_review_queue(exp_id, name="taken", queue_type="custom")
    queue = store.create_review_queue(exp_id, name="mine", queue_type="custom")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.update_review_queue(queue.queue_id, name="taken")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


def test_update_rename_to_existing_name_case_insensitive_raises(store):
    exp_id = _create_experiments(store, "rename_clash_ci")
    store.create_review_queue(exp_id, name="taken", queue_type="custom")
    queue = store.create_review_queue(exp_id, name="mine", queue_type="custom")
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.update_review_queue(queue.queue_id, name="TAKEN")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


def test_update_rename_changes_display_case_only(store):
    # Re-casing a queue's own name (same name_key) is allowed; it can't collide
    # with itself, and the display casing is updated.
    exp_id = _create_experiments(store, "rename_recase")
    queue = store.create_review_queue(exp_id, name="Foo", queue_type="custom")
    updated = store.update_review_queue(queue.queue_id, name="foo")
    assert updated.name == "foo"


def test_update_display_case_rename_surfaces_unrelated_integrity_error(store):
    # A pure display-case rename keeps the same name_key, so it can't violate the
    # (experiment_id, name_key) uniqueness. An unrelated IntegrityError at flush
    # must therefore surface as the generic underlying error (the managed session
    # re-wraps it), not be mislabeled as a name collision.
    exp_id = _create_experiments(store, "recase_passthrough")
    queue = store.create_review_queue(exp_id, name="Foo", queue_type="custom")

    real_flush = Session.flush

    # Only fail flushes that carry pending writes (the rename), leaving the
    # no-op autoflush before the row load untouched.
    def boom_on_pending(self, *args, **kwargs):
        if self.dirty or self.new or self.deleted:
            raise IntegrityError("unrelated", None, Exception("unrelated"))
        return real_flush(self, *args, **kwargs)

    with mock.patch.object(Session, "flush", boom_on_pending):
        with pytest.raises(MlflowException, match="unrelated") as exc:
            store.update_review_queue(queue.queue_id, name="foo")
    # Surfaced generically, NOT translated into a name collision (arming
    # `renamed_to` on a display-case change is exactly what this guards against).
    assert "already exists" not in str(exc.value)


def test_update_keychanging_rename_translates_integrity_error(store):
    # A rename that changes name_key can violate uniqueness, so an IntegrityError
    # at flush is translated into a clean RESOURCE_ALREADY_EXISTS on the name.
    exp_id = _create_experiments(store, "rename_translate")
    queue = store.create_review_queue(exp_id, name="Foo", queue_type="custom")

    real_flush = Session.flush

    def boom_on_pending(self, *args, **kwargs):
        if self.dirty or self.new or self.deleted:
            raise IntegrityError("dup", None, Exception("dup"))
        return real_flush(self, *args, **kwargs)

    with mock.patch.object(Session, "flush", boom_on_pending):
        with pytest.raises(MlflowException, match="already exists") as exc:
            store.update_review_queue(queue.queue_id, name="Bar")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


def test_update_rename_to_reserved_name_raises(store):
    exp_id = _create_experiments(store, "rename_reserved")
    queue = store.create_review_queue(exp_id, name="mine", queue_type="custom")
    with pytest.raises(MlflowException, match="reserved queue name") as exc:
        store.update_review_queue(queue.queue_id, name="default")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_update_rename_to_same_name_is_noop(store):
    exp_id = _create_experiments(store, "rename_same")
    queue = store.create_review_queue(exp_id, name="stable", queue_type="custom")
    updated = store.update_review_queue(queue.queue_id, name="stable")
    assert updated.name == "stable"


def test_update_rename_user_queue_raises(store):
    exp_id = _create_experiments(store, "rename_user")
    queue = store.create_review_queue(exp_id, name="alice", queue_type="user")
    with pytest.raises(MlflowException, match="fixed and cannot be updated") as exc:
        store.update_review_queue(queue.queue_id, name="renamed")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


# --------------------------------------------------------------------------
# Owner reassignment (via update_review_queue new_owner)
# --------------------------------------------------------------------------


def test_change_owner_reassigns_custom_queue(store):
    exp_id = _create_experiments(store, "chown")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom", created_by="alice")
    updated = store.update_review_queue(queue.queue_id, new_owner="bob")
    assert updated.created_by == "bob"
    assert store.get_review_queue(queue.queue_id).created_by == "bob"


def test_change_owner_preserves_case(store):
    exp_id = _create_experiments(store, "chown_case")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    updated = store.update_review_queue(queue.queue_id, new_owner="  Bob  ")
    # Stripped but case-preserved (owner matching is case-insensitive elsewhere).
    assert updated.created_by == "Bob"


def test_change_owner_leaves_associations_untouched(store):
    exp_id = _create_experiments(store, "chown_partial")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["bob"], schema_ids=[ls.schema_id]
    )
    updated = store.update_review_queue(queue.queue_id, new_owner="carol")
    assert updated.created_by == "carol"
    assert updated.name == "q"
    assert updated.users == ["bob"]
    assert updated.schema_ids == [ls.schema_id]


def test_change_owner_user_queue_raises(store):
    exp_id = _create_experiments(store, "chown_user")
    queue = store.create_review_queue(exp_id, name="alice", queue_type="user")
    with pytest.raises(MlflowException, match="fixed and cannot be updated") as exc:
        store.update_review_queue(queue.queue_id, new_owner="bob")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_change_owner_missing_queue_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.update_review_queue("rq-missing", new_owner="bob")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_change_owner_rejects_empty(store):
    exp_id = _create_experiments(store, "chown_empty")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    with pytest.raises(MlflowException, match="non-empty string") as exc:
        store.update_review_queue(queue.queue_id, new_owner="   ")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_update_questions_locks_queue_row_for_update(store):
    # The freeze check reads the item count then swaps the schema set; it must hold
    # a row lock so a concurrent attach can't slip an item in between.
    exp_id = _create_experiments(store, "update_row_lock")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", schema_ids=[ls.schema_id]
    )
    original = type(store)._get_sql_review_queue
    with mock.patch.object(
        type(store), "_get_sql_review_queue", autospec=True, side_effect=original
    ) as spy:
        store.update_review_queue(queue.queue_id, schema_ids=[ls.schema_id])
    assert spy.call_args.kwargs["for_update"] is True


def test_add_items_locks_queue_row_for_update(store):
    exp_id = _create_experiments(store, "add_row_lock")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", schema_ids=[ls.schema_id]
    )
    original = type(store)._get_sql_review_queue
    with mock.patch.object(
        type(store), "_get_sql_review_queue", autospec=True, side_effect=original
    ) as spy:
        store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    assert spy.call_args.kwargs["for_update"] is True


def test_get_or_create_user_queue_owner_is_the_user(store):
    exp_id = _create_experiments(store, "user_queue_owner")
    # A user queue is owned by its user — there is no caller-supplied owner.
    queue = store.get_or_create_user_queue(exp_id, user="Alice")
    assert queue.created_by == "alice"


# --------------------------------------------------------------------------
# Delete
# --------------------------------------------------------------------------


def test_delete_review_queue_removes_queue_and_children(store):
    exp_id = _create_experiments(store, "delete")
    ls = _pass_fail(store, exp_id, "quality")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["bob"], schema_ids=[ls.schema_id]
    )
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])

    store.delete_review_queue(queue.queue_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_review_queue(queue.queue_id)

    # The label schema itself survives; only the association is removed.
    assert store.get_label_schema(ls.schema_id).schema_id == ls.schema_id


def test_delete_missing_queue_is_noop(store):
    store.delete_review_queue("rq-missing")  # no raise


# --------------------------------------------------------------------------
# Attach / detach items
# --------------------------------------------------------------------------


def test_add_traces_returns_items_in_order(store):
    exp_id = _create_experiments(store, "attach")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    items = store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-3", "tr-1", "tr-2"])
    assert [i.item_id for i in items] == ["tr-3", "tr-1", "tr-2"]
    assert all(i.status == ReviewStatus.PENDING for i in items)
    assert all(i.item_type == ReviewItemType.TRACE for i in items)
    assert all(i.completed_by is None for i in items)


def test_add_traces_dedups_within_call(store):
    exp_id = _create_experiments(store, "attach_dedup")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    items = store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-1"])
    assert len(items) == 1


def test_add_traces_is_idempotent_and_preserves_status(store):
    exp_id = _create_experiments(store, "attach_idempotent")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="bob"
    )
    items = store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2"])
    by_id = {i.item_id: i for i in items}
    assert by_id["tr-1"].status == ReviewStatus.COMPLETE
    assert by_id["tr-1"].completed_by == "bob"
    assert by_id["tr-2"].status == ReviewStatus.PENDING


def test_add_traces_to_missing_queue_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.add_items_to_review_queue("rq-missing", item_ids=["tr-1"])
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_add_traces_rejects_empty_list(store):
    exp_id = _create_experiments(store, "attach_empty")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    with pytest.raises(MlflowException, match="non-empty list") as exc:
        store.add_items_to_review_queue(queue.queue_id, item_ids=[])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_add_traces_rejects_whole_batch_over_queue_item_cap(store):
    exp_id = _create_experiments(store, "item_cap")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    _insert_pending_items(store, queue.queue_id, MAX_ITEMS_PER_QUEUE - 1)

    with pytest.raises(MlflowException, match="999 of at most 1000 items") as exc:
        store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-a", "tr-b"])
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)
    assert _count_items(store, queue.queue_id) == MAX_ITEMS_PER_QUEUE - 1

    # The last free slot still fits, and re-adding items already in a full queue is a no-op.
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-a"])
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-a", "tr-fill-0"])
    assert _count_items(store, queue.queue_id) == MAX_ITEMS_PER_QUEUE


def test_add_traces_rejects_request_over_item_id_cap(store):
    exp_id = _create_experiments(store, "item_id_cap")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    item_ids = [f"tr-{i}" for i in range(MAX_ITEM_IDS_PER_ADD_REQUEST + 1)]

    with pytest.raises(MlflowException, match="at most 100 items") as exc:
        store.add_items_to_review_queue(queue.queue_id, item_ids=item_ids)
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)
    assert _count_items(store, queue.queue_id) == 0

    store.add_items_to_review_queue(
        queue.queue_id, item_ids=item_ids[:MAX_ITEM_IDS_PER_ADD_REQUEST]
    )
    assert _count_items(store, queue.queue_id) == MAX_ITEM_IDS_PER_ADD_REQUEST


def test_remove_traces(store):
    exp_id = _create_experiments(store, "detach")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2", "tr-3"])
    store.remove_items_from_review_queue(queue.queue_id, item_ids=["tr-2"])
    remaining = {i.item_id for i in store.list_review_queue_items(queue.queue_id)}
    assert remaining == {"tr-1", "tr-3"}


def test_remove_unattached_trace_is_noop(store):
    exp_id = _create_experiments(store, "detach_noop")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    store.remove_items_from_review_queue(queue.queue_id, item_ids=["tr-9"])
    assert len(store.list_review_queue_items(queue.queue_id)) == 1


def test_same_trace_in_two_queues_has_independent_status(store):
    exp_id = _create_experiments(store, "two_queues")
    q1 = store.create_review_queue(exp_id, name="q1", queue_type="custom")
    q2 = store.create_review_queue(exp_id, name="q2", queue_type="custom")
    store.add_items_to_review_queue(q1.queue_id, item_ids=["tr-1"])
    store.add_items_to_review_queue(q2.queue_id, item_ids=["tr-1"])
    store.set_review_queue_item_status(
        q1.queue_id, item_id="tr-1", status="complete", completed_by="bob"
    )
    item_q1 = store.list_review_queue_items(q1.queue_id)[0]
    item_q2 = store.list_review_queue_items(q2.queue_id)[0]
    assert item_q1.status == ReviewStatus.COMPLETE
    assert item_q2.status == ReviewStatus.PENDING


# --------------------------------------------------------------------------
# List items
# --------------------------------------------------------------------------


def test_list_traces_filtered_by_status(store):
    exp_id = _create_experiments(store, "list_traces_status")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2", "tr-3"])
    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="bob"
    )
    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-2", status="declined", completed_by="carol"
    )

    pending = {i.item_id for i in store.list_review_queue_items(queue.queue_id, status="pending")}
    assert pending == {"tr-3"}
    complete = {i.item_id for i in store.list_review_queue_items(queue.queue_id, status="complete")}
    assert complete == {"tr-1"}
    declined = {i.item_id for i in store.list_review_queue_items(queue.queue_id, status="declined")}
    assert declined == {"tr-2"}


def test_list_traces_pagination(store):
    exp_id = _create_experiments(store, "list_traces_paginate")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=[f"tr-{i}" for i in range(5)])
    page1 = store.list_review_queue_items(queue.queue_id, max_results=2)
    assert len(page1) == 2
    assert page1.token is not None
    page2 = store.list_review_queue_items(queue.queue_id, max_results=2, page_token=page1.token)
    page3 = store.list_review_queue_items(queue.queue_id, max_results=2, page_token=page2.token)
    all_ids = {i.item_id for i in [*page1, *page2, *page3]}
    assert all_ids == {f"tr-{i}" for i in range(5)}


def test_list_traces_missing_queue_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.list_review_queue_items("rq-missing")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


# --------------------------------------------------------------------------
# Get one item
# --------------------------------------------------------------------------


def test_get_review_queue_item_matches_list_entry(store):
    exp_id = _create_experiments(store, "get_item_matches_list")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom", users=["bob"])
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2"])
    store.set_review_queue_item_assignees(queue.queue_id, item_id="tr-1", assignees=["bob"])
    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-2", status="complete", completed_by="bob"
    )
    listed = store.list_review_queue_items(queue.queue_id)
    assert len(listed) == 2
    for item in listed:
        assert store.get_review_queue_item(queue.queue_id, item_id=item.item_id) == item
    assert store.get_review_queue_item(queue.queue_id, item_id="tr-1").assignees == ["bob"]


def test_get_review_queue_item_not_attached_raises(store):
    exp_id = _create_experiments(store, "get_item_not_attached")
    queue = store.create_review_queue(exp_id, name="q1", queue_type="custom")
    other = store.create_review_queue(exp_id, name="q2", queue_type="custom")
    store.add_items_to_review_queue(other.queue_id, item_ids=["tr-1"])
    assert store.get_review_queue_item(other.queue_id, item_id="tr-1").queue_id == other.queue_id
    with pytest.raises(MlflowException, match="not attached") as exc:
        store.get_review_queue_item(queue.queue_id, item_id="tr-1")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_get_review_queue_item_missing_queue_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.get_review_queue_item("rq-missing", item_id="tr-1")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


# --------------------------------------------------------------------------
# Status transitions (shared-pool semantics)
# --------------------------------------------------------------------------


def test_complete_records_attribution(store):
    exp_id = _create_experiments(store, "complete")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    item = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="Bob"
    )
    assert item.status == ReviewStatus.COMPLETE
    assert item.completed_by == "bob"  # normalized
    assert item.completed_time_ms is not None


def test_decline_records_attribution(store):
    exp_id = _create_experiments(store, "decline")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    item = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="declined", completed_by="carol"
    )
    assert item.status == ReviewStatus.DECLINED
    assert item.completed_by == "carol"
    assert item.completed_time_ms is not None


def test_reopen_clears_attribution(store):
    exp_id = _create_experiments(store, "reopen")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="bob"
    )
    reopened = store.set_review_queue_item_status(queue.queue_id, item_id="tr-1", status="pending")
    assert reopened.status == ReviewStatus.PENDING
    assert reopened.completed_by is None
    assert reopened.completed_time_ms is None


def test_repeat_same_status_preserves_attribution(store):
    exp_id = _create_experiments(store, "repeat_status")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    first = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="bob"
    )
    # Re-completing with the same status (a repeat or a concurrent second
    # reviewer) is a no-op and must not overwrite the original completer.
    again = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="carol"
    )
    assert again.completed_by == "bob"
    assert again.completed_time_ms == first.completed_time_ms


def test_terminal_status_change_reattributes(store):
    exp_id = _create_experiments(store, "status_change")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="bob"
    )
    # A genuine status change (complete -> declined) is a real action and
    # re-records the reviewer who made it.
    changed = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="declined", completed_by="carol"
    )
    assert changed.status == ReviewStatus.DECLINED
    assert changed.completed_by == "carol"


def test_complete_requires_completed_by(store):
    exp_id = _create_experiments(store, "complete_requires")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    with pytest.raises(MlflowException, match="`completed_by` is required") as exc:
        store.set_review_queue_item_status(queue.queue_id, item_id="tr-1", status="complete")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_reopen_rejects_completed_by(store):
    exp_id = _create_experiments(store, "reopen_rejects")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    with pytest.raises(MlflowException, match="must not be set when reopening") as exc:
        store.set_review_queue_item_status(
            queue.queue_id, item_id="tr-1", status="pending", completed_by="bob"
        )
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


def test_hydrates_item_assignees_and_removes_stale_assignments(store):
    exp_id = _create_experiments(store, "item_assignees")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom", users=["amy", "bob"])
    attached = store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2"])
    assert all(item.assignees == [] for item in attached)

    assign = store.set_review_queue_item_assignees
    assert assign(queue.queue_id, item_id="tr-1", assignees=[" Bob ", "amy"]).assignees == [
        "amy",
        "bob",
    ]
    assert assign(queue.queue_id, item_id="tr-1", assignees=["amy"]).assignees == ["amy"]
    assert assign(queue.queue_id, item_id="tr-1", assignees=[]).assignees == []
    assign(queue.queue_id, item_id="tr-1", assignees=["bob", "amy"])
    items = {item.item_id: item.assignees for item in store.list_review_queue_items(queue.queue_id)}
    assert items == {"tr-1": ["amy", "bob"], "tr-2": []}

    store.update_review_queue(queue.queue_id, users=["bob", "carl"])
    items = {item.item_id: item.assignees for item in store.list_review_queue_items(queue.queue_id)}
    assert items == {"tr-1": ["bob"], "tr-2": []}

    store.remove_items_from_review_queue(queue.queue_id, item_ids=["tr-1"])
    assert store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])[0].assignees == []


@pytest.mark.parametrize(
    ("queue_type", "item_id", "assignees", "message", "error_code"),
    [
        ("custom", "tr-1", ["zoe"], "must belong", INVALID_PARAMETER_VALUE),
        ("custom", "tr-1", ["a", "b", "c", "d", "e", "f"], "at most 5", INVALID_PARAMETER_VALUE),
        ("custom", "missing", ["a"], "not attached", RESOURCE_DOES_NOT_EXIST),
        ("user", "tr-1", [], "Only custom", INVALID_PARAMETER_VALUE),
    ],
)
def test_item_assignee_rejections(store, queue_type, item_id, assignees, message, error_code):
    exp_id = _create_experiments(store, "item_assignees_invalid")
    users = ["a", "b", "c", "d", "e", "f"] if queue_type == "custom" else None
    queue = store.create_review_queue(exp_id, name="q", queue_type=queue_type, users=users)
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    with pytest.raises(MlflowException, match=message) as exc:
        store.set_review_queue_item_assignees(queue.queue_id, item_id=item_id, assignees=assignees)
    _assert_error_code(exc, error_code)


def test_item_assignee_status_requires_assignment(store):
    exp_id = _create_experiments(store, "assignee_status")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom", users=["amy", "bob"])
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
    store.set_review_queue_item_assignees(queue.queue_id, item_id="tr-1", assignees=["amy"])

    with pytest.raises(MlflowException, match="Only an assignee") as exc:
        store.set_review_queue_item_status(
            queue.queue_id, item_id="tr-1", status="complete", completed_by="bob", reviewer="bob"
        )
    _assert_error_code(exc, PERMISSION_DENIED)
    assert store.list_review_queue_items(queue.queue_id)[0].status == ReviewStatus.PENDING

    item = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="complete", completed_by="amy", reviewer="Amy"
    )
    assert item.status == ReviewStatus.COMPLETE
    assert item.assignees == ["amy"]

    with pytest.raises(MlflowException, match="Only an assignee") as exc:
        store.set_review_queue_item_status(
            queue.queue_id, item_id="tr-1", status="pending", reviewer="bob"
        )
    _assert_error_code(exc, PERMISSION_DENIED)

    store.set_review_queue_item_assignees(queue.queue_id, item_id="tr-1", assignees=[])
    item = store.set_review_queue_item_status(
        queue.queue_id, item_id="tr-1", status="pending", reviewer="bob"
    )
    assert item.status == ReviewStatus.PENDING


def test_set_status_on_unattached_trace_raises(store):
    exp_id = _create_experiments(store, "status_unattached")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")
    with pytest.raises(MlflowException, match="not attached") as exc:
        store.set_review_queue_item_status(
            queue.queue_id, item_id="tr-x", status="complete", completed_by="bob"
        )
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_set_status_missing_queue_raises(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.set_review_queue_item_status(
            "rq-missing", item_id="tr-1", status="complete", completed_by="bob"
        )
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


# --------------------------------------------------------------------------
# Reserved queue name
# --------------------------------------------------------------------------


def test_create_custom_queue_rejects_default_name(store):
    exp_id = _create_experiments(store, "default_reserved")
    with pytest.raises(MlflowException, match="reserved queue name") as exc:
        store.create_review_queue(exp_id, name="Default", queue_type="custom")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize("name", ["DEFAULT", "DeFault", "default", "  Default  "])
def test_create_custom_queue_rejects_default_name_case_insensitive(store, name):
    exp_id = _create_experiments(store, "default_reserved_ci")
    with pytest.raises(MlflowException, match="reserved queue name") as exc:
        store.create_review_queue(exp_id, name=name, queue_type="custom")
    _assert_error_code(exc, INVALID_PARAMETER_VALUE)


# --------------------------------------------------------------------------
# Concurrency edge cases (error-code correctness)
# --------------------------------------------------------------------------


def test_create_queue_experiment_fk_violation_maps_to_not_found(store):
    # If the experiment is deleted between the existence pre-check and the insert,
    # the experiment-FK violation must surface as RESOURCE_DOES_NOT_EXIST, not a
    # misleading "already exists". Patch out the pre-check so a missing experiment
    # reaches the flush and trips the FK.
    with mock.patch.object(type(store), "_validate_experiment_exists", autospec=True):
        with pytest.raises(MlflowException, match="does not exist") as exc:
            store.create_review_queue("999999", name="q", queue_type="custom")
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)


def test_create_queue_duplicate_race_maps_to_already_exists(store):
    # When two creators race, the loser misses the name pre-check and the unique
    # constraint rejects the insert. That IntegrityError must still map to
    # RESOURCE_ALREADY_EXISTS. Force the pre-check to miss so the flush is what
    # rejects the duplicate.
    exp_id = _create_experiments(store, "dup_race")
    store.create_review_queue(exp_id, name="dupe", queue_type="custom")

    real_review_queue_query = type(store)._review_queue_query
    calls = {"n": 0}

    # Only the pre-check is stubbed into a miss; the handler's re-query
    # (`session.query(SqlReviewQueue)`) stays unmocked and hits the real DB, so the
    # IntegrityError disambiguation is genuinely exercised.
    def first_call_misses(self, session):
        calls["n"] += 1
        if calls["n"] == 1:
            # The name pre-check: pretend no existing row so the insert proceeds.
            empty = mock.MagicMock()
            empty.filter.return_value.one_or_none.return_value = None
            return empty
        return real_review_queue_query(self, session)

    with mock.patch.object(type(store), "_review_queue_query", first_call_misses):
        with pytest.raises(MlflowException, match="already exists") as exc:
            store.create_review_queue(exp_id, name="dupe", queue_type="custom")
    _assert_error_code(exc, RESOURCE_ALREADY_EXISTS)


def test_add_items_skips_rows_removed_mid_attach(store):
    # A concurrent remove/delete can drop a just-attached row between the inserts
    # and the final read-back; the dropped id must be skipped, not raise KeyError.
    from sqlalchemy.orm import Query

    exp_id = _create_experiments(store, "attach_race")
    queue = store.create_review_queue(exp_id, name="q", queue_type="custom")

    real_all = Query.all

    def flaky_all(self):
        rows = real_all(self)
        # Perturb only the final read-back, which selects full SqlReviewQueueItem
        # entities; the existing-items pre-read selects item_id scalars, so keying
        # on the row type targets the right query without counting calls. Drop a
        # row to mimic a concurrent removal landing before the read-back.
        if rows and isinstance(rows[0], SqlReviewQueueItem):
            return rows[:-1]
        return rows

    with mock.patch.object(Query, "all", flaky_all):
        items = store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2"])

    assert len(items) == 1
    assert {i.item_id for i in items} <= {"tr-1", "tr-2"}


def test_delete_trace_removes_its_review_queue_items(store):
    exp_id = _create_experiments(store, "delete_trace_items")
    _create_trace(store, "tr-keep", experiment_id=exp_id)
    _create_trace(store, "tr-del", experiment_id=exp_id)
    queue = store.create_review_queue(exp_id, name="Q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-keep", "tr-del"])

    store.delete_traces(exp_id, trace_ids=["tr-del"])

    remaining = {i.item_id for i in store.list_review_queue_items(queue.queue_id)}
    assert remaining == {"tr-keep"}


def test_delete_trace_removes_items_from_every_queue(store):
    exp_id = _create_experiments(store, "delete_trace_items_multi")
    _create_trace(store, "tr-del", experiment_id=exp_id)
    q1 = store.create_review_queue(exp_id, name="Q1", queue_type="custom")
    q2 = store.create_review_queue(exp_id, name="Q2", queue_type="custom")
    store.add_items_to_review_queue(q1.queue_id, item_ids=["tr-del"])
    store.add_items_to_review_queue(q2.queue_id, item_ids=["tr-del"])

    store.delete_traces(exp_id, trace_ids=["tr-del"])

    assert list(store.list_review_queue_items(q1.queue_id)) == []
    assert list(store.list_review_queue_items(q2.queue_id)) == []


def test_delete_traces_by_timestamp_removes_review_queue_items(store):
    exp_id = _create_experiments(store, "delete_trace_items_ts")
    _create_trace(store, "tr-old", experiment_id=exp_id, request_time=1000)
    queue = store.create_review_queue(exp_id, name="Q", queue_type="custom")
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-old"])

    store.delete_traces(exp_id, max_timestamp_millis=5000)

    assert list(store.list_review_queue_items(queue.queue_id)) == []


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("round_robin", ["bob", "cara", "amy"]), ("least_assigned", ["bob", "cara", "bob"])],
)
def test_auto_assign_preview_matches_write_and_skips_ineligible_items(store, strategy, expected):
    exp_id = _create_experiments(store, "auto_assignment")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["amy", "bob", "cara"]
    )
    selected = ["tr-3", "tr-2", "tr-1"]
    store.add_items_to_review_queue(
        queue.queue_id, item_ids=[*selected, "load-1", "load-2", "done"]
    )
    for item_id in ["load-1", "load-2"]:
        store.set_review_queue_item_assignees(queue.queue_id, item_id=item_id, assignees=["amy"])
    store.set_review_queue_item_status(
        queue.queue_id, item_id="done", status="complete", completed_by="bob"
    )
    store.set_review_queue_item_assignees(queue.queue_id, item_id="done", assignees=["bob"])

    kwargs = {
        "strategy": strategy,
        "assignees_per_item": 1,
        "item_ids": ["load-1", *selected, "done"],
    }
    preview = store.auto_assign_review_queue_items(queue.queue_id, **kwargs, validate_only=True)
    assert [(item.item_id, item.assignees) for item in preview] == list(
        zip(selected, [[assignee] for assignee in expected], strict=True)
    )
    approved = [{"item_id": item.item_id, "assignees": item.assignees} for item in preview]
    store.remove_items_from_review_queue(queue.queue_id, item_ids=["tr-3"])
    with pytest.raises(MlflowException, match="The queue changed") as exc:
        store.auto_assign_review_queue_items(
            queue.queue_id, **kwargs, expected_assignments=approved
        )
    assert exc.value.get_http_status_code() == 409
    fresh = exc.value.json_kwargs["items"]
    assert [item["item_id"] for item in fresh] == ["tr-2", "tr-1"]
    assert all(
        not item.assignees
        for item in store.list_review_queue_items(queue.queue_id)
        if item.item_id in selected
    )

    kwargs["item_ids"].remove("tr-3")
    applied = store.auto_assign_review_queue_items(
        queue.queue_id, **kwargs, expected_assignments=fresh
    )
    assert [{"item_id": item.item_id, "assignees": item.assignees} for item in applied] == fresh
    assert store.auto_assign_review_queue_items(queue.queue_id, **kwargs) == []
    assert (
        store.auto_assign_review_queue_items(
            queue.queue_id, strategy=strategy, assignees_per_item=1
        )
        == []
    )


def test_auto_assign_queue_wide_validates_targets_and_candidates(store):
    exp_id = _create_experiments(store, "auto_assignment_validation")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["amy", "bob", "cara"]
    )
    store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1", "tr-2"])

    kwargs = {"strategy": "round_robin", "assignees_per_item": 2}
    with pytest.raises(MlflowException, match="not attached") as exc:
        store.auto_assign_review_queue_items(queue.queue_id, **kwargs, item_ids=["tr-1", "missing"])
    _assert_error_code(exc, RESOURCE_DOES_NOT_EXIST)
    with pytest.raises(MlflowException, match="must belong"):
        store.auto_assign_review_queue_items(queue.queue_id, **kwargs, candidates=["amy", "zoe"])

    for validate_only in (True, False):
        with pytest.raises(MlflowException, match="item_ids.*non-empty") as exc:
            store.auto_assign_review_queue_items(
                queue.queue_id, **kwargs, item_ids=[], validate_only=validate_only
            )
        _assert_error_code(exc, INVALID_PARAMETER_VALUE)
        with pytest.raises(MlflowException, match="too few eligible reviewers") as exc:
            store.auto_assign_review_queue_items(
                queue.queue_id, **kwargs, candidates=[], validate_only=validate_only
            )
        _assert_error_code(exc, INVALID_PARAMETER_VALUE)

    assert all(not item.assignees for item in store.list_review_queue_items(queue.queue_id))
    items = store.auto_assign_review_queue_items(
        queue.queue_id, **kwargs, candidates=["Bob", "amy"]
    )
    assert {item.item_id: item.assignees for item in items} == {
        "tr-1": ["amy", "bob"],
        "tr-2": ["amy", "bob"],
    }


def test_bulk_modify_review_queue_item_assignees_is_atomic_and_idempotent(store):
    exp_id = _create_experiments(store, "bulk_assignment")
    queue = store.create_review_queue(
        exp_id, name="q", queue_type="custom", users=["amy", "bob", "cara", "dan", "el", "farah"]
    )
    item_ids = ["tr-1", "tr-2"]
    store.add_items_to_review_queue(queue.queue_id, item_ids=item_ids)
    store.set_review_queue_item_assignees(
        queue.queue_id, item_id="tr-2", assignees=["amy", "cara", "dan", "el", "farah"]
    )

    with pytest.raises(MlflowException, match="at most 5 assignees"):
        store.modify_review_queue_item_assignees(
            queue.queue_id, item_ids=item_ids, assignees=["bob"], operation="add"
        )
    snapshot = {
        item.item_id: item.assignees for item in store.list_review_queue_items(queue.queue_id)
    }
    assert snapshot == {"tr-1": [], "tr-2": ["amy", "cara", "dan", "el", "farah"]}

    updated = store.modify_review_queue_item_assignees(
        queue.queue_id, item_ids=item_ids, assignees=["amy"], operation="remove"
    )
    assert [item.assignees for item in updated] == [[], ["cara", "dan", "el", "farah"]]
    for _ in range(2):
        updated = store.modify_review_queue_item_assignees(
            queue.queue_id, item_ids=item_ids, assignees=["bob"], operation="add"
        )
        assert [item.assignees for item in updated] == [
            ["bob"],
            ["bob", "cara", "dan", "el", "farah"],
        ]

    deletes = []

    def capture_delete(_conn, statement, *_args):
        if isinstance(statement, Delete):
            deletes.append(statement)

    event.listen(store.engine, "before_execute", capture_delete)
    try:
        store.modify_review_queue_item_assignees(
            queue.queue_id, item_ids=item_ids, assignees=["bob"], operation="remove"
        )
    finally:
        event.remove(store.engine, "before_execute", capture_delete)

    assert len(deletes) == 1
    assert {
        item.item_id: item.assignees for item in store.list_review_queue_items(queue.queue_id)
    } == {"tr-1": [], "tr-2": ["cara", "dan", "el", "farah"]}

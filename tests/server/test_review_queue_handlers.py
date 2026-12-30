import json
from types import SimpleNamespace
from unittest import mock

import pytest
from flask import Flask
from sqlalchemy import text

from mlflow.genai.review_queues import (
    ReviewItemType,
    ReviewQueue,
    ReviewQueueItem,
    ReviewQueueType,
    ReviewStatus,
)
from mlflow.protos.review_queues_pb2 import (
    COMPLETE,
    CUSTOM,
    PENDING,
    REVIEW_QUEUE_TYPE_UNSPECIFIED,
    REVIEW_STATUS_UNSPECIFIED,
    TRACE,
    USER,
    AddItemsToReviewQueue,
    CreateReviewQueue,
    DeleteReviewQueue,
    GetOrCreateUserQueue,
    GetReviewQueue,
    GetReviewQueueByName,
    GetReviewQueueItem,
    ListReviewQueueItems,
    ListReviewQueues,
    RemoveItemsFromReviewQueue,
    SetReviewQueueItemStatus,
    UpdateReviewQueue,
)
from mlflow.server.handlers import (
    _add_items_to_review_queue,
    _auto_assign_review_queue_items,
    _create_review_queue,
    _delete_review_queue,
    _get_or_create_user_queue,
    _get_review_queue,
    _get_review_queue_by_name,
    _get_review_queue_item,
    _list_review_queue_items,
    _list_review_queues,
    _remove_items_from_review_queue,
    _set_review_queue_item_assignees,
    _set_review_queue_item_status,
    _update_review_queue,
)
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

_BASE_PATCH = "mlflow.server.handlers"


def _queue_entity(
    queue_id="rq-1",
    experiment_id="1",
    name="alice",
    queue_type=ReviewQueueType.USER,
    created_by="alice@example.com",
    users=None,
    schema_ids=None,
):
    return ReviewQueue(
        queue_id=queue_id,
        experiment_id=experiment_id,
        name=name,
        queue_type=queue_type,
        created_by=created_by,
        creation_time_ms=1000,
        last_update_time_ms=1000,
        users=users if users is not None else ["alice"],
        schema_ids=schema_ids if schema_ids is not None else [],
    )


def _item_entity(item_id="tr-1", status=ReviewStatus.PENDING, completed_by=None):
    return ReviewQueueItem(
        queue_id="rq-1",
        item_type=ReviewItemType.TRACE,
        item_id=item_id,
        status=status,
        creation_time_ms=1000,
        last_update_time_ms=1000,
        completed_by=completed_by,
        completed_time_ms=2000 if completed_by else None,
    )


def _run_handler(handler, request_message, store_attr, return_value):
    with (
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
        mock.patch(f"{_BASE_PATCH}._get_request_message", return_value=request_message),
        # `_create_review_queue` stamps the owner from the authenticated user
        # (read off `flask.g`); these are routing tests, so default to no auth.
        # Owner-stamping behavior itself is covered in `test_handlers.py`.
        mock.patch(f"{_BASE_PATCH}._get_request_username", return_value=None),
    ):
        getattr(mock_store.return_value, store_attr).return_value = return_value
        response = handler()
        return mock_store.return_value, response


def test_create_review_queue_routes_custom_with_users_and_schemas():
    request_message = CreateReviewQueue(
        experiment_id="1",
        name="Q3",
        queue_type=CUSTOM,
        users=["bob", "carol"],
        schema_ids=["ls-1"],
    )
    entity = _queue_entity(
        queue_id="rq-2",
        name="Q3",
        queue_type=ReviewQueueType.CUSTOM,
        users=["bob", "carol"],
        schema_ids=["ls-1"],
    )
    store, response = _run_handler(
        _create_review_queue, request_message, "create_review_queue", entity
    )
    kwargs = store.create_review_queue.call_args[1]
    assert kwargs["experiment_id"] == "1"
    assert kwargs["name"] == "Q3"
    assert kwargs["queue_type"] == ReviewQueueType.CUSTOM
    assert kwargs["users"] == ["bob", "carol"]
    assert kwargs["schema_ids"] == ["ls-1"]

    body = json.loads(response.get_data())
    assert body["review_queue"]["queue_id"] == "rq-2"
    assert body["review_queue"]["queue_type"] == "CUSTOM"
    assert body["review_queue"]["users"] == ["bob", "carol"]


def test_create_review_queue_omits_created_by_when_absent():
    request_message = CreateReviewQueue(experiment_id="1", name="alice", queue_type=USER)
    store, _ = _run_handler(
        _create_review_queue, request_message, "create_review_queue", _queue_entity()
    )
    assert "created_by" not in store.create_review_queue.call_args[1]


def test_create_review_queue_rejects_unspecified_type():
    request_message = CreateReviewQueue(
        experiment_id="1", name="x", queue_type=REVIEW_QUEUE_TYPE_UNSPECIFIED
    )
    with (
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
        mock.patch(f"{_BASE_PATCH}._get_request_message", return_value=request_message),
    ):
        response = _create_review_queue()
        assert response.status_code == 400
        assert json.loads(response.get_data())["error_code"] == "INVALID_PARAMETER_VALUE"
        mock_store.return_value.create_review_queue.assert_not_called()


def test_get_or_create_user_queue_routes():
    request_message = GetOrCreateUserQueue(experiment_id="1", user="Alice")
    store, response = _run_handler(
        _get_or_create_user_queue,
        request_message,
        "get_or_create_user_queue",
        _queue_entity(),
    )
    args, kwargs = store.get_or_create_user_queue.call_args
    assert args == ("1",)
    assert kwargs == {"user": "Alice"}
    assert json.loads(response.get_data())["review_queue"]["queue_id"] == "rq-1"


def test_get_review_queue_routes():
    request_message = GetReviewQueue(queue_id="rq-1")
    store, response = _run_handler(
        _get_review_queue, request_message, "get_review_queue", _queue_entity()
    )
    store.get_review_queue.assert_called_once_with("rq-1")
    assert json.loads(response.get_data())["review_queue"]["name"] == "alice"


def test_get_review_queue_by_name_routes():
    request_message = GetReviewQueueByName(experiment_id="1", name="alice")
    store, response = _run_handler(
        _get_review_queue_by_name,
        request_message,
        "get_review_queue_by_name",
        _queue_entity(),
    )
    store.get_review_queue_by_name.assert_called_once_with("1", name="alice")
    assert json.loads(response.get_data())["review_queue"]["queue_id"] == "rq-1"


def test_list_review_queues_passes_user_filter_and_paginates():
    request_message = ListReviewQueues(experiment_id="1", user="bob", max_results=10)
    paged = PagedList([_queue_entity()], token="next-tok")
    store, response = _run_handler(
        _list_review_queues, request_message, "list_review_queues", paged
    )
    kwargs = store.list_review_queues.call_args[1]
    assert kwargs["user"] == "bob"
    assert kwargs["max_results"] == 10
    assert kwargs["page_token"] is None
    body = json.loads(response.get_data())
    assert body["next_page_token"] == "next-tok"
    assert len(body["review_queues"]) == 1


def test_list_review_queues_defaults_user_to_none():
    request_message = ListReviewQueues(experiment_id="1")
    store, _ = _run_handler(
        _list_review_queues, request_message, "list_review_queues", PagedList([], token=None)
    )
    assert store.list_review_queues.call_args[1]["user"] is None
    assert store.list_review_queues.call_args[1]["item_id"] is None


def test_list_review_queues_passes_item_filter():
    request_message = ListReviewQueues(experiment_id="1", item_id="tr-1")
    store, _ = _run_handler(
        _list_review_queues,
        request_message,
        "list_review_queues",
        PagedList([_queue_entity()], token=None),
    )
    assert store.list_review_queues.call_args[1]["item_id"] == "tr-1"


@pytest.mark.parametrize(
    ("update_users", "users", "update_schema_ids", "schema_ids", "exp_users", "exp_schema_ids"),
    [
        # flag off -> None (untouched); flag on -> replace with the (possibly empty) list.
        (True, ["dave"], False, [], ["dave"], None),
        (True, [], False, [], [], None),
        (False, [], True, ["ls-1"], None, ["ls-1"]),
        (False, [], True, [], None, []),
        (True, ["dave"], True, ["ls-1"], ["dave"], ["ls-1"]),
        (False, [], False, [], None, None),
    ],
)
def test_update_review_queue_flag_gated_replacement(
    update_users, users, update_schema_ids, schema_ids, exp_users, exp_schema_ids
):
    request_message = UpdateReviewQueue(
        queue_id="rq-2",
        update_users=update_users,
        users=users,
        update_schema_ids=update_schema_ids,
        schema_ids=schema_ids,
    )
    entity = _queue_entity(queue_id="rq-2", queue_type=ReviewQueueType.CUSTOM)
    store, _ = _run_handler(_update_review_queue, request_message, "update_review_queue", entity)
    kwargs = store.update_review_queue.call_args[1]
    assert kwargs["users"] == exp_users
    assert kwargs["schema_ids"] == exp_schema_ids


def test_delete_review_queue_routes():
    request_message = DeleteReviewQueue(queue_id="rq-1")
    store, response = _run_handler(
        _delete_review_queue, request_message, "delete_review_queue", None
    )
    store.delete_review_queue.assert_called_once_with("rq-1")
    assert response.status_code == 200


def _trace_info(trace_id, experiment_id="1"):
    # The add-items handler only reads .trace_id / .experiment_id off the
    # batch_get_trace_infos result, so a lightweight stand-in suffices.
    return SimpleNamespace(trace_id=trace_id, experiment_id=experiment_id)


def _run_add_items(request_message, *, queue_experiment_id="1", trace_infos, add_return):
    with (
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
        mock.patch(f"{_BASE_PATCH}._get_request_message", return_value=request_message),
    ):
        store = mock_store.return_value
        store.get_review_queue.return_value = _queue_entity(experiment_id=queue_experiment_id)
        store.batch_get_trace_infos.return_value = trace_infos
        store.add_items_to_review_queue.return_value = add_return
        return store, _add_items_to_review_queue()


def test_add_items_defaults_item_type_to_trace():
    request_message = AddItemsToReviewQueue(queue_id="rq-1", item_ids=["tr-1", "tr-2"])
    store, response = _run_add_items(
        request_message,
        trace_infos=[_trace_info("tr-1"), _trace_info("tr-2")],
        add_return=[_item_entity("tr-1"), _item_entity("tr-2")],
    )
    kwargs = store.add_items_to_review_queue.call_args[1]
    assert kwargs["item_ids"] == ["tr-1", "tr-2"]
    # Unset item_type is not forwarded; the store applies its TRACE default.
    assert "item_type" not in kwargs
    # The existence check ran against exactly the requested ids.
    store.batch_get_trace_infos.assert_called_once_with(["tr-1", "tr-2"])
    body = json.loads(response.get_data())
    assert [i["item_id"] for i in body["items"]] == ["tr-1", "tr-2"]


def test_add_items_forwards_explicit_item_type():
    request_message = AddItemsToReviewQueue(queue_id="rq-1", item_type=TRACE, item_ids=["tr-1"])
    store, _ = _run_add_items(
        request_message,
        trace_infos=[_trace_info("tr-1")],
        add_return=[_item_entity("tr-1")],
    )
    assert store.add_items_to_review_queue.call_args[1]["item_type"] == ReviewItemType.TRACE
    store.batch_get_trace_infos.assert_called_once_with(["tr-1"])


def test_add_items_normalizes_ids_before_existence_check():
    # Whitespace-padded / duplicate ids must be stripped + de-duped BEFORE the
    # trace-existence check, so the check validates the same ids the store writes.
    # Otherwise a padded-but-valid id (" tr-1 ") is looked up raw, misses, and is
    # wrongly rejected as non-existent even though the store would store it stripped.
    request_message = AddItemsToReviewQueue(queue_id="rq-1", item_ids=[" tr-1 ", "tr-1", "tr-2\t"])
    store, response = _run_add_items(
        request_message,
        trace_infos=[_trace_info("tr-1"), _trace_info("tr-2")],
        add_return=[_item_entity("tr-1"), _item_entity("tr-2")],
    )
    assert response.status_code == 200
    # Both the existence check and the store write see the normalized, de-duped ids.
    store.batch_get_trace_infos.assert_called_once_with(["tr-1", "tr-2"])
    assert store.add_items_to_review_queue.call_args[1]["item_ids"] == ["tr-1", "tr-2"]


def test_add_items_rejects_traces_not_in_queue_experiment():
    # tr-2 doesn't exist anywhere; tr-3 exists but in a different experiment.
    request_message = AddItemsToReviewQueue(queue_id="rq-1", item_ids=["tr-1", "tr-2", "tr-3"])
    store, response = _run_add_items(
        request_message,
        queue_experiment_id="1",
        trace_infos=[_trace_info("tr-1", "1"), _trace_info("tr-3", "2")],
        add_return=[],
    )
    assert response.status_code == 404
    body = json.loads(response.get_data())
    assert body["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    assert "tr-2" in body["message"]
    assert "tr-3" in body["message"]
    store.add_items_to_review_queue.assert_not_called()


def test_add_items_reports_missing_padded_id_by_its_stripped_form():
    # A padded id that doesn't exist is checked (and reported) by its normalized
    # form, not the raw padded form -- the existence lookup uses the stripped id.
    request_message = AddItemsToReviewQueue(queue_id="rq-1", item_ids=[" tr-9 "])
    store, response = _run_add_items(
        request_message,
        queue_experiment_id="1",
        trace_infos=[],
        add_return=[],
    )
    assert response.status_code == 404
    body = json.loads(response.get_data())
    assert body["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    assert "tr-9" in body["message"]
    store.batch_get_trace_infos.assert_called_once_with(["tr-9"])
    store.add_items_to_review_queue.assert_not_called()


@pytest.mark.parametrize("item_ids", [[], ["   ", "\t"]])
def test_add_items_rejects_malformed_ids_before_touching_the_store(item_ids):
    # Malformed input fails fast: an empty list, or ids that are empty after
    # stripping, are rejected before the queue lookup / existence check / store write.
    request_message = AddItemsToReviewQueue(queue_id="rq-1", item_ids=item_ids)
    store, response = _run_add_items(request_message, trace_infos=[], add_return=[])
    assert response.status_code == 400
    body = json.loads(response.get_data())
    assert body["error_code"] == "INVALID_PARAMETER_VALUE"
    store.get_review_queue.assert_not_called()
    store.batch_get_trace_infos.assert_not_called()
    store.add_items_to_review_queue.assert_not_called()


def test_remove_items_routes():
    request_message = RemoveItemsFromReviewQueue(queue_id="rq-1", item_ids=["tr-2"])
    store, response = _run_handler(
        _remove_items_from_review_queue,
        request_message,
        "remove_items_from_review_queue",
        None,
    )
    store.remove_items_from_review_queue.assert_called_once_with("rq-1", item_ids=["tr-2"])
    assert response.status_code == 200


@pytest.mark.parametrize("include_assignees", [None, "false", "true", "True", "TRUE"])
def test_list_review_queue_items_filters_status(include_assignees):
    assigned = _item_entity("tr-1", ReviewStatus.COMPLETE, "bob")
    assigned.assignees = ["bob"]
    unassigned = _item_entity("tr-2", ReviewStatus.COMPLETE, "alice")
    unassigned.assignees = []
    paged = PagedList([assigned, unassigned], token="next")
    query = {"include_assignees": include_assignees} if include_assignees is not None else {}
    with Flask(__name__).test_request_context(query_string=query):
        store, response = _run_handler(
            _list_review_queue_items,
            ListReviewQueueItems(queue_id="rq-1", status=COMPLETE),
            "list_review_queue_items",
            paged,
        )
    assert store.list_review_queue_items.call_args[1]["status"] == ReviewStatus.COMPLETE
    body = response.get_json()
    assert body["next_page_token"] == "next"
    assert body["items"][0]["status"] == "COMPLETE"
    assert body["items"][0]["completed_by"] == "bob"
    if include_assignees and include_assignees.lower() == "true":
        assert [result["assignees"] for result in body["items"]] == [["bob"], []]
    else:
        assert all("assignees" not in result for result in body["items"])


def test_list_review_queue_items_rejects_invalid_include_assignees():
    with Flask(__name__).test_request_context(query_string={"include_assignees": "1"}):
        response = _list_review_queue_items()
    assert response.status_code == 400
    assert response.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"


def test_list_review_queue_items_no_status_filter():
    request_message = ListReviewQueueItems(queue_id="rq-1")
    with Flask(__name__).test_request_context():
        store, _ = _run_handler(
            _list_review_queue_items,
            request_message,
            "list_review_queue_items",
            PagedList([], token=None),
        )
    assert store.list_review_queue_items.call_args[1]["status"] is None


@pytest.mark.parametrize("include_assignees", [None, "false", "true"])
def test_get_review_queue_item_returns_item(include_assignees):
    entity = _item_entity("tr-1", ReviewStatus.COMPLETE, "bob")
    entity.assignees = ["bob"]
    query = {"include_assignees": include_assignees} if include_assignees is not None else {}
    with Flask(__name__).test_request_context(query_string=query):
        store, response = _run_handler(
            _get_review_queue_item,
            GetReviewQueueItem(queue_id="rq-1", item_id="tr-1"),
            "get_review_queue_item",
            entity,
        )
    store.get_review_queue_item.assert_called_once_with("rq-1", item_id="tr-1")
    item = response.get_json()["item"]
    assert item["item_id"] == "tr-1"
    assert item["status"] == "COMPLETE"
    assert item["completed_by"] == "bob"
    if include_assignees == "true":
        assert item["assignees"] == ["bob"]
    else:
        assert "assignees" not in item


@pytest.mark.parametrize(
    "query",
    [{"queue_id": "rq-1"}, {"queue_id": "rq-1", "item_id": "tr-1", "include_assignees": "1"}],
)
def test_get_review_queue_item_rejects_invalid_request(query):
    with Flask(__name__).test_request_context(query_string=query):
        response = _get_review_queue_item()
    assert response.status_code == 400
    assert response.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"


def test_set_status_forwards_completed_by():
    request_message = SetReviewQueueItemStatus(
        queue_id="rq-1", item_id="tr-1", status=COMPLETE, completed_by="bob"
    )
    entity = _item_entity("tr-1", ReviewStatus.COMPLETE, "bob")
    store, response = _run_handler(
        _set_review_queue_item_status,
        request_message,
        "set_review_queue_item_status",
        entity,
    )
    kwargs = store.set_review_queue_item_status.call_args[1]
    assert kwargs["item_id"] == "tr-1"
    assert kwargs["status"] == ReviewStatus.COMPLETE
    assert kwargs["completed_by"] == "bob"
    body = json.loads(response.get_data())
    assert body["item"]["status"] == "COMPLETE"


def test_set_status_reopen_omits_completed_by():
    request_message = SetReviewQueueItemStatus(queue_id="rq-1", item_id="tr-1", status=PENDING)
    store, _ = _run_handler(
        _set_review_queue_item_status,
        request_message,
        "set_review_queue_item_status",
        _item_entity("tr-1", ReviewStatus.PENDING),
    )
    assert store.set_review_queue_item_status.call_args[1]["completed_by"] is None


def test_set_status_rejects_unspecified_status():
    # `status` is required in the proto but is intentionally absent from the
    # handler's input schema; rejection of the proto2 zero-value is delegated
    # to ReviewStatus.from_proto, so an absent/UNSPECIFIED status must 400.
    request_message = SetReviewQueueItemStatus(
        queue_id="rq-1", item_id="tr-1", status=REVIEW_STATUS_UNSPECIFIED
    )
    with (
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
        mock.patch(f"{_BASE_PATCH}._get_request_message", return_value=request_message),
    ):
        response = _set_review_queue_item_status()
        assert response.status_code == 400
        assert json.loads(response.get_data())["error_code"] == "INVALID_PARAMETER_VALUE"
        mock_store.return_value.set_review_queue_item_status.assert_not_called()


@pytest.mark.parametrize("assignees", [["bob"], []])
def test_set_item_assignees_allows_replace_and_clear(assignees):
    with (
        Flask(__name__).test_request_context(
            method="POST", json={"queue_id": "rq-1", "item_id": "tr-1", "assignees": assignees}
        ),
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
    ):
        writer = mock_store.return_value.set_review_queue_item_assignees
        writer.return_value.assignees = assignees
        response = _set_review_queue_item_assignees()

    writer.assert_called_once_with("rq-1", item_id="tr-1", assignees=assignees)
    assert response.get_json() == {"assignees": assignees}


@pytest.mark.parametrize("operation", ["add", "remove", None])
def test_set_item_assignees_rejects_operation_for_single_item(operation):
    with (
        Flask(__name__).test_request_context(
            method="POST",
            json={
                "queue_id": "rq-1",
                "item_id": "tr-1",
                "assignees": ["bob"],
                "operation": operation,
            },
        ),
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
    ):
        response = _set_review_queue_item_assignees()

    assert response.status_code == 400
    assert response.get_json()["message"] == "operation requires item_ids."
    mock_store.assert_not_called()


def test_set_item_assignees_requires_explicit_assignees():
    with (
        Flask(__name__).test_request_context(
            method="POST", json={"queue_id": "rq-1", "item_id": "tr-1"}
        ),
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
    ):
        response = _set_review_queue_item_assignees()

    assert response.status_code == 400
    mock_store.assert_not_called()


def test_item_assignee_status_uses_authenticated_reviewer():
    store = mock.Mock(spec=SqlAlchemyStore)
    store.set_review_queue_item_status.return_value = _item_entity(
        status=ReviewStatus.COMPLETE, completed_by="alice"
    )
    with (
        mock.patch(f"{_BASE_PATCH}._get_tracking_store", return_value=store),
        mock.patch(f"{_BASE_PATCH}._get_request_username", return_value="alice"),
        mock.patch(
            f"{_BASE_PATCH}._get_request_message",
            return_value=SetReviewQueueItemStatus(
                queue_id="rq-1", item_id="tr-1", status=COMPLETE, completed_by="bob"
            ),
        ),
    ):
        _set_review_queue_item_status()

    store.set_review_queue_item_status.assert_called_once_with(
        "rq-1", item_id="tr-1", status=ReviewStatus.COMPLETE, completed_by="alice", reviewer="alice"
    )


def test_auto_assign_review_queue_items_passes_preview_to_store():
    body = {
        "queue_id": "rq-1",
        "strategy": "least_assigned",
        "assignees_per_item": 2,
        "validate_only": True,
        "candidates": ["amy", "bob"],
        "item_ids": ["tr-1"],
    }
    with (
        Flask(__name__).test_request_context(method="POST", json=body),
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
    ):
        item = _item_entity()
        item.assignees = ["amy", "bob"]
        mock_store.return_value.auto_assign_review_queue_items.return_value = [item]
        response = _auto_assign_review_queue_items()

    mock_store.return_value.auto_assign_review_queue_items.assert_called_once_with(
        "rq-1",
        strategy="least_assigned",
        assignees_per_item=2,
        validate_only=True,
        expected_assignments=None,
        candidates=["amy", "bob"],
        item_ids=["tr-1"],
    )
    assert response.get_json() == {"items": [{"item_id": "tr-1", "assignees": ["amy", "bob"]}]}


def test_modify_item_assignees_accepts_a_batch_and_operation():
    body = {
        "queue_id": "rq-1",
        "item_ids": ["tr-1", "tr-2"],
        "assignees": ["bob"],
        "operation": "add",
    }
    items = [_item_entity(id) for id in body["item_ids"]]
    for item in items:
        item.assignees = ["bob"]
    with (
        Flask(__name__).test_request_context(method="POST", json=body),
        mock.patch(f"{_BASE_PATCH}._get_tracking_store") as mock_store,
    ):
        writer = mock_store.return_value.modify_review_queue_item_assignees
        writer.return_value = items
        response = _set_review_queue_item_assignees()

    writer.assert_called_once_with(
        "rq-1", item_ids=["tr-1", "tr-2"], assignees=["bob"], operation="add"
    )
    assert response.get_json() == {
        "items": [{"item_id": item.item_id, "assignees": ["bob"]} for item in items]
    }


def _sql_status_counts(store, queue_id):
    with store.engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT status, COUNT(*) FROM review_queue_items "
                "WHERE queue_id = :queue_id GROUP BY status"
            ),
            {"queue_id": queue_id},
        )
        return dict(rows.all())


def test_get_and_list_review_queue_json_item_counts_match_sql(tmp_path, db_uri):
    artifact_uri = tmp_path / "artifacts"
    artifact_uri.mkdir()
    sql_store = SqlAlchemyStore(db_uri, artifact_uri.as_uri())
    exp_id = sql_store.create_experiment("item_counts")
    full = sql_store.create_review_queue(exp_id, name="full", queue_type="custom")
    empty = sql_store.create_review_queue(exp_id, name="empty", queue_type="custom")
    item_ids = [f"tr-{i}" for i in range(5)]
    sql_store.add_items_to_review_queue(full.queue_id, item_ids=item_ids)
    for item_id in item_ids[3:]:
        sql_store.set_review_queue_item_status(
            full.queue_id, item_id=item_id, status="complete", completed_by="bob"
        )

    with (
        mock.patch(f"{_BASE_PATCH}._get_tracking_store", return_value=sql_store) as get_store,
        mock.patch(
            f"{_BASE_PATCH}._get_request_message",
            side_effect=[
                GetReviewQueue(queue_id=full.queue_id),
                GetReviewQueue(queue_id=empty.queue_id),
                GetReviewQueueByName(experiment_id=exp_id, name="full"),
                GetReviewQueueByName(experiment_id=exp_id, name="empty"),
                ListReviewQueues(experiment_id=exp_id),
            ],
        ),
    ):
        fetched = [json.loads(_get_review_queue().get_data())["review_queue"] for _ in range(2)]
        fetched += [
            json.loads(_get_review_queue_by_name().get_data())["review_queue"] for _ in range(2)
        ]
        listed = json.loads(_list_review_queues().get_data())["review_queues"]
    assert get_store.call_count == 5
    assert len(listed) == 2

    expected = {full.queue_id: (5, 3), empty.queue_id: (0, 0)}
    for body in fetched + listed:
        want = expected[body["queue_id"]]
        counts = _sql_status_counts(sql_store, body["queue_id"])
        assert (sum(counts.values()), counts.get(str(ReviewStatus.PENDING), 0)) == want
        # Present even when zero, and serialized as JSON numbers.
        assert (body["total_item_count"], body["pending_item_count"]) == want

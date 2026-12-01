from unittest import mock

import pandas as pd
import pytest
import requests

import mlflow
from mlflow.entities import (
    Trace,
    TraceData,
    TraceInfo,
    TraceLocation,
    TraceLocationType,
    TraceState,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.databricks.review_queues import (
    InputCategorical,
    InputText,
    ItemKind,
    QuestionType,
    ReviewQueueMember,
    ReviewQueueType,
    ReviewStatus,
    _client,
    _grants,
    add_review_queue_item_assignees,
    add_review_queue_items,
    add_review_queue_member,
    add_review_queue_members,
    create_review_question,
    create_review_queue,
    delete_review_question,
    delete_review_queue,
    get_review_question,
    get_review_queue,
    list_review_questions,
    list_review_queue_items,
    list_review_queue_members,
    list_review_queues,
    migrate_labeling_session,
    remove_review_queue_item_assignees,
    remove_review_queue_items,
    remove_review_queue_member,
    resolve_effective_review_questions,
    set_review_queue_item_assignees,
    set_review_queue_item_status,
    set_review_queue_members,
    update_review_question,
    update_review_queue,
)
from mlflow.genai.labeling import LabelingSession
from mlflow.genai.labeling.stores import DatabricksLabelingStore
from mlflow.protos.databricks_pb2 import (
    ABORTED,
    INVALID_PARAMETER_VALUE,
    INVALID_STATE,
    PERMISSION_DENIED,
)

_CALL = "mlflow.genai.databricks.review_queues._client.call"


@pytest.fixture(autouse=True)
def grant_reviewer_access():
    with mock.patch.object(_grants, "grant_reviewer_access") as mock_grant:
        yield mock_grant


_QUESTION = {
    "name": "experiments/1/reviewQuestions/q1",
    "title": "Correct?",
    "type": "FEEDBACK",
    "categorical": {"options": ["yes", "no"], "multi_select": False},
}
_QUEUE = {
    "name": "experiments/1/reviewQueues/rq1",
    "display_name": "My queue",
    "queue_type": "CUSTOM",
}
_ITEM = {
    "name": "experiments/1/reviewQueues/rq1/items/i1",
    "kind": "V4_TRACE",
    "status": "PENDING",
    "v4_trace": {"trace_id": "tr-1"},
}


def test_create_review_question():
    with mock.patch(_CALL, return_value=_QUESTION) as mock_call:
        question = create_review_question(
            "1",
            title="Correct?",
            type="FEEDBACK",
            input=InputCategorical(options=["yes", "no"]),
            instruction="Check it",
            enable_comment=True,
        )

    mock_call.assert_called_once_with(
        "POST",
        "experiments/1/reviewQuestions",
        json={
            "title": "Correct?",
            "type": "FEEDBACK",
            "categorical": {"options": ["yes", "no"], "multi_select": False},
            "instruction": "Check it",
            "enable_comment": True,
        },
    )
    assert question.question_id == "q1"
    assert question.type == QuestionType.FEEDBACK


def test_create_review_question_rejects_invalid_type():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(ValueError, match="INVALID"):
            create_review_question("1", title="t", type="INVALID", input=InputText())
    mock_call.assert_not_called()


def test_get_review_question():
    with mock.patch(_CALL, return_value=_QUESTION) as mock_call:
        question = get_review_question("1", "q1")
    mock_call.assert_called_once_with("GET", "experiments/1/reviewQuestions/q1")
    assert question.question_id == "q1"


def test_list_review_questions():
    resp = {"review_questions": [_QUESTION], "next_page_token": "tok2"}
    with mock.patch(_CALL, return_value=resp) as mock_call:
        questions = list_review_questions("1", max_results=10, page_token="tok1")
    mock_call.assert_called_once_with(
        "GET",
        "experiments/1/reviewQuestions",
        params={"page_size": 10, "page_token": "tok1"},
    )
    assert [q.question_id for q in questions] == ["q1"]
    assert questions.token == "tok2"


def test_list_review_questions_empty():
    with mock.patch(_CALL, return_value={}) as mock_call:
        questions = list_review_questions("1")
    mock_call.assert_called_once()
    assert list(questions) == []
    assert questions.token is None


def test_update_review_question():
    with mock.patch(_CALL, return_value=_QUESTION) as mock_call:
        update_review_question("1", "q1", title="New", input=InputText(max_length=5))
    mock_call.assert_called_once_with(
        "PATCH",
        "experiments/1/reviewQuestions/q1",
        json={
            "name": "experiments/1/reviewQuestions/q1",
            "title": "New",
            "text": {"max_length": 5},
        },
        params={"update_mask": "title,text"},
    )


def test_update_review_question_requires_a_field():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="at least one field"):
            update_review_question("1", "q1")
    mock_call.assert_not_called()


def test_delete_review_question():
    with mock.patch(_CALL, return_value={}) as mock_call:
        delete_review_question("1", "q1")
    mock_call.assert_called_once_with("DELETE", "experiments/1/reviewQuestions/q1")


def test_create_review_queue():
    with mock.patch(_CALL, return_value=_QUEUE) as mock_call:
        queue = create_review_queue("1", "My queue", question_ids=["q1", "q2"])
    mock_call.assert_called_once_with(
        "POST",
        "experiments/1/reviewQueues",
        json={
            "display_name": "My queue",
            "queue_type": "CUSTOM",
            "question_names": [
                "experiments/1/reviewQuestions/q1",
                "experiments/1/reviewQuestions/q2",
            ],
        },
    )
    assert queue.queue_id == "rq1"
    assert queue.queue_type == ReviewQueueType.CUSTOM


def test_create_review_queue_user_sets_owner():
    with mock.patch(_CALL, return_value={**_QUEUE, "queue_type": "USER"}) as mock_call:
        queue = create_review_queue("1", "alice@example.com", queue_type="USER")
    mock_call.assert_called_once_with(
        "POST",
        "experiments/1/reviewQueues",
        json={
            "display_name": "alice@example.com",
            "queue_type": "USER",
            "owner": "alice@example.com",
        },
    )
    assert queue.queue_type == ReviewQueueType.USER


def test_create_review_queue_with_members():
    responses = [_QUEUE, {"user": "alice@example.com"}, {"user": "bob@example.com"}]
    with mock.patch(_CALL, side_effect=responses) as mock_call:
        queue = create_review_queue(
            "1", "My queue", members=["alice@example.com", "bob@example.com"]
        )
    members_path = "experiments/1/reviewQueues/rq1/members"
    assert mock_call.call_args_list == [
        mock.call(
            "POST",
            "experiments/1/reviewQueues",
            json={"display_name": "My queue", "queue_type": "CUSTOM"},
        ),
        mock.call("POST", members_path, json={"user": "alice@example.com"}),
        mock.call("POST", members_path, json={"user": "bob@example.com"}),
    ]
    assert queue.queue_id == "rq1"


def test_create_review_queue_names_the_queue_when_a_member_fails():
    failure = MlflowException("Not a workspace user.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=[_QUEUE, failure]):
        with pytest.raises(MlflowException, match="Created review queue 'rq1'") as e:
            create_review_queue("1", "My queue", members=["nobody@example.com"])
    assert "Not a workspace user." in e.value.message
    assert e.value.error_code == "INVALID_STATE"


def test_create_review_queue_checks_members_before_creating():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="must be a list of users"):
            create_review_queue("1", "My queue", members="alice@example.com")
    mock_call.assert_not_called()


def test_create_review_queue_grants_its_members(grant_reviewer_access):
    with mock.patch(_CALL, side_effect=[_QUEUE, {"user": "alice@example.com"}]):
        create_review_queue("1", "My queue", members=["alice@example.com"])
    # A new CUSTOM queue has no items, so there are no dataset tables to look up.
    grant_reviewer_access.assert_called_once_with("1", ["alice@example.com"], queue_id=None)


def test_create_review_queue_user_grants_the_datasets_already_in_it(grant_reviewer_access):
    queue = {**_QUEUE, "queue_type": "USER"}
    with mock.patch(_CALL, side_effect=[queue, {"user": "alice@example.com"}]):
        create_review_queue(
            "1", "alice@example.com", queue_type="USER", members=["alice@example.com"]
        )
    # Creating a USER queue that already exists returns it, so it may hold dataset records.
    grant_reviewer_access.assert_called_once_with("1", ["alice@example.com"], queue_id="rq1")


@pytest.mark.parametrize(
    ("kwargs", "responses"),
    [
        ({}, [_QUEUE]),
        ({"members": ["alice@example.com"], "grant_access": False}, [_QUEUE, {"user": "a"}]),
    ],
)
def test_create_review_queue_without_grants(grant_reviewer_access, kwargs, responses):
    with mock.patch(_CALL, side_effect=responses):
        create_review_queue("1", "My queue", **kwargs)
    grant_reviewer_access.assert_not_called()


def test_get_review_queue():
    with mock.patch(_CALL, return_value=_QUEUE) as mock_call:
        queue = get_review_queue("1", "rq1")
    mock_call.assert_called_once_with("GET", "experiments/1/reviewQueues/rq1")
    assert queue.display_name == "My queue"


def test_list_review_queues():
    resp = {"review_queues": [_QUEUE], "next_page_token": "tok"}
    with mock.patch(_CALL, return_value=resp) as mock_call:
        queues = list_review_queues("1", filter_string="queue_type=USER", max_results=5)
    mock_call.assert_called_once_with(
        "GET",
        "experiments/1/reviewQueues",
        params={"filter": "queue_type=USER", "page_size": 5, "page_token": None},
    )
    assert [q.queue_id for q in queues] == ["rq1"]
    assert queues.token == "tok"


def test_update_review_queue():
    with mock.patch(_CALL, return_value=_QUEUE) as mock_call:
        update_review_queue("1", "rq1", owner="alice@example.com", question_ids=[])
    mock_call.assert_called_once_with(
        "PATCH",
        "experiments/1/reviewQueues/rq1",
        json={
            "name": "experiments/1/reviewQueues/rq1",
            "owner": "alice@example.com",
            "question_names": [],
        },
        params={"update_mask": "owner,question_names"},
    )


def test_update_review_queue_requires_a_field():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="at least one field"):
            update_review_queue("1", "rq1")
    mock_call.assert_not_called()


def test_delete_review_queue():
    with mock.patch(_CALL, return_value={}) as mock_call:
        delete_review_queue("1", "rq1")
    mock_call.assert_called_once_with("DELETE", "experiments/1/reviewQueues/rq1")


def test_add_review_queue_member():
    with mock.patch(_CALL, return_value={"user": "alice@example.com"}) as mock_call:
        member = add_review_queue_member("1", "rq1", "alice@example.com")
    mock_call.assert_called_once_with(
        "POST", "experiments/1/reviewQueues/rq1/members", json={"user": "alice@example.com"}
    )
    assert member.user == "alice@example.com"


def test_remove_review_queue_member_quotes_user():
    with mock.patch(_CALL, return_value={}) as mock_call:
        remove_review_queue_member("1", "rq1", "a+b/c@example.com")
    mock_call.assert_called_once_with(
        "DELETE",
        "experiments/1/reviewQueues/rq1/members/a%2Bb%2Fc@example.com",
        params={"parent": "experiments/1/reviewQueues/rq1"},
    )


def test_list_review_queue_members():
    resp = {"review_queue_members": [{"user": "alice@example.com"}]}
    with mock.patch(_CALL, return_value=resp) as mock_call:
        members = list_review_queue_members("1", "rq1", page_token="tok")
    mock_call.assert_called_once_with(
        "GET",
        "experiments/1/reviewQueues/rq1/members",
        params={"page_size": None, "page_token": "tok"},
    )
    assert [m.user for m in members] == ["alice@example.com"]
    assert members.token is None


_STORE = "mlflow.genai.labeling.stores._get_labeling_store"
_MEMBERS = "experiments/1/reviewQueues/rq1/members"


def _session(assigned_users, labeling_session_id="ls1"):
    return LabelingSession(
        name="My session",
        assigned_users=list(assigned_users),
        agent=None,
        label_schemas=[],
        labeling_session_id=labeling_session_id,
        mlflow_run_id="run1",
        review_app_id="app1",
        experiment_id="1",
        url="https://example.com/review",
        enable_multi_turn_chat=False,
        custom_inputs=None,
    )


@pytest.fixture
def labeling_store():
    store = mock.create_autospec(DatabricksLabelingStore, instance=True)
    store.set_session_assigned_users.side_effect = lambda session, users: _session(users)
    with mock.patch(_STORE, return_value=store):
        yield store


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("1", "rq1", "alice@example.com"), {}),
        (("1", "rq1"), {"user": "alice@example.com"}),
        ((), {"experiment_id": "1", "queue_id": "rq1", "user": "alice@example.com"}),
    ],
)
def test_add_review_queue_member_existing_call_forms(args, kwargs):
    with mock.patch(_CALL, return_value={"user": "alice@example.com"}) as mock_call:
        member = add_review_queue_member(*args, **kwargs)
    mock_call.assert_called_once_with("POST", _MEMBERS, json={"user": "alice@example.com"})
    assert member.user == "alice@example.com"


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("1", "rq1", "alice@example.com"), {}),
        ((), {"experiment_id": "1", "queue_id": "rq1", "user": "alice@example.com"}),
    ],
)
def test_remove_review_queue_member_existing_call_forms(args, kwargs):
    with mock.patch(_CALL, return_value={}) as mock_call:
        remove_review_queue_member(*args, **kwargs)
    mock_call.assert_called_once_with(
        "DELETE",
        f"{_MEMBERS}/alice@example.com",
        params={"parent": "experiments/1/reviewQueues/rq1"},
    )


def test_list_review_queue_members_existing_keyword_call_form():
    with mock.patch(_CALL, return_value={"review_queue_members": []}) as mock_call:
        list_review_queue_members(experiment_id="1", queue_id="rq1", max_results=5)
    mock_call.assert_called_once_with("GET", _MEMBERS, params={"page_size": 5, "page_token": None})


@pytest.mark.parametrize(
    ("func", "args", "match"),
    [
        (add_review_queue_member, ("1",), "`queue_id` is required"),
        (add_review_queue_member, ("1", "rq1"), "`user` is required"),
        (remove_review_queue_member, ("1", "rq1"), "`user` is required"),
        (list_review_queue_members, ("1",), "`queue_id` is required"),
        (add_review_queue_members, ("1", "rq1"), "`users` is required"),
        (set_review_queue_members, ("1",), "`queue_id` is required"),
    ],
)
def test_member_functions_require_queue_arguments(func, args, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            func(*args)
    mock_call.assert_not_called()


def test_add_review_queue_member_to_labeling_session(labeling_store):
    # The caller's object is stale: someone else has since assigned carol.
    current = _session(["alice@example.com", "carol@example.com"])
    labeling_store.get_labeling_sessions.return_value = [_session([], "ls2"), current]

    with mock.patch(_CALL) as mock_call:
        member = add_review_queue_member(_session(["alice@example.com"]), user="bob@example.com")

    labeling_store.get_labeling_sessions.assert_called_once_with("1")
    labeling_store.set_session_assigned_users.assert_called_once_with(
        current, ["alice@example.com", "carol@example.com", "bob@example.com"]
    )
    mock_call.assert_not_called()
    assert member == ReviewQueueMember(user="bob@example.com")


def test_add_review_queue_member_to_labeling_session_already_assigned(labeling_store):
    labeling_store.get_labeling_sessions.return_value = [_session(["alice@example.com"])]
    member = add_review_queue_member(_session([]), user="alice@example.com")
    labeling_store.set_session_assigned_users.assert_not_called()
    assert member.user == "alice@example.com"


def test_labeling_session_not_found(labeling_store):
    labeling_store.get_labeling_sessions.return_value = [_session([], "ls2")]
    with pytest.raises(MlflowException, match="'ls1' was not found in experiment '1'") as e:
        add_review_queue_member(_session([]), user="alice@example.com")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    labeling_store.set_session_assigned_users.assert_not_called()


@pytest.mark.parametrize(
    ("func", "args", "match"),
    [
        (add_review_queue_member, ("alice@example.com",), "Pass `user` by keyword"),
        (remove_review_queue_member, ("alice@example.com",), "Pass `user` by keyword"),
        (add_review_queue_members, (["alice@example.com"],), "Pass `users` by keyword"),
        (set_review_queue_members, (["alice@example.com"],), "Pass `users` by keyword"),
        (list_review_queue_members, ("rq1",), "takes no `queue_id`"),
    ],
)
def test_labeling_session_rejects_positional_arguments(labeling_store, func, args, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            func(_session([]), *args)
    mock_call.assert_not_called()
    labeling_store.get_labeling_sessions.assert_not_called()
    labeling_store.set_session_assigned_users.assert_not_called()


def test_remove_review_queue_member_from_labeling_session(labeling_store):
    current = _session(["alice@example.com", "bob@example.com"])
    labeling_store.get_labeling_sessions.return_value = [current]

    remove_review_queue_member(_session(["alice@example.com"]), user="bob@example.com")

    labeling_store.set_session_assigned_users.assert_called_once_with(
        current, ["alice@example.com"]
    )


def test_remove_review_queue_member_from_labeling_session_not_assigned(labeling_store):
    labeling_store.get_labeling_sessions.return_value = [_session(["alice@example.com"])]
    remove_review_queue_member(_session([]), user="bob@example.com")
    labeling_store.set_session_assigned_users.assert_not_called()


def test_list_review_queue_members_of_labeling_session(labeling_store):
    labeling_store.get_labeling_sessions.return_value = [
        _session(["alice@example.com", "bob@example.com"])
    ]
    with mock.patch(_CALL) as mock_call:
        members = list_review_queue_members(_session(["alice@example.com"]))
    mock_call.assert_not_called()
    assert [m.user for m in members] == ["alice@example.com", "bob@example.com"]
    assert members.token is None


@pytest.mark.parametrize("kwargs", [{"max_results": 5}, {"page_token": "tok"}])
def test_list_review_queue_members_of_labeling_session_rejects_paging(labeling_store, kwargs):
    with pytest.raises(MlflowException, match="apply only to review queues"):
        list_review_queue_members(_session([]), **kwargs)
    labeling_store.get_labeling_sessions.assert_not_called()


def test_add_review_queue_members_to_queue():
    responses = [{"user": "alice@example.com"}, {"user": "bob@example.com"}]
    with mock.patch(_CALL, side_effect=responses) as mock_call:
        members = add_review_queue_members(
            "1", "rq1", ["alice@example.com", "bob@example.com", "alice@example.com"]
        )
    assert mock_call.call_args_list == [
        mock.call("POST", _MEMBERS, json={"user": "alice@example.com"}),
        mock.call("POST", _MEMBERS, json={"user": "bob@example.com"}),
    ]
    assert [m.user for m in members] == ["alice@example.com", "bob@example.com"]


def test_add_review_queue_members_to_queue_names_members_added_before_a_failure():
    cap = MlflowException("Queue rq1 already has the maximum of 10 reviewers.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=[{"user": "alice@example.com"}, cap]):
        with pytest.raises(MlflowException, match="Couldn't add 'bob@example.com'") as e:
            add_review_queue_members("1", "rq1", ["alice@example.com", "bob@example.com"])
    assert "before this one: ['alice@example.com']" in e.value.message
    assert "maximum of 10 reviewers" in e.value.message
    assert e.value.error_code == "INVALID_STATE"


def test_add_review_queue_members_rejects_a_string():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="must be a list of users, not a string"):
            add_review_queue_members("1", "rq1", "alice@example.com")
    mock_call.assert_not_called()


def test_add_review_queue_members_to_labeling_session(labeling_store):
    current = _session(["alice@example.com"])
    labeling_store.get_labeling_sessions.return_value = [current]

    members = add_review_queue_members(
        _session([]), users=["bob@example.com", "alice@example.com", "carol@example.com"]
    )

    labeling_store.set_session_assigned_users.assert_called_once_with(
        current, ["alice@example.com", "bob@example.com", "carol@example.com"]
    )
    assert [m.user for m in members] == [
        "bob@example.com",
        "alice@example.com",
        "carol@example.com",
    ]


def test_set_review_queue_members_on_queue():
    pages = [
        {
            "review_queue_members": [
                {"user": "alice@example.com", "added_by": "owner@example.com"},
                {"user": "bob@example.com"},
            ],
            "next_page_token": "tok",
        },
        {"review_queue_members": [{"user": "carol@example.com"}]},
    ]
    with mock.patch(_CALL, side_effect=[*pages, {}, {}, {"user": "dave@example.com"}]) as mock_call:
        members = set_review_queue_members("1", "rq1", ["dave@example.com", "alice@example.com"])

    parent = {"parent": "experiments/1/reviewQueues/rq1"}
    assert mock_call.call_args_list == [
        mock.call("GET", _MEMBERS, params={"page_size": None, "page_token": None}),
        mock.call("GET", _MEMBERS, params={"page_size": None, "page_token": "tok"}),
        # Unassign before assigning, so a full replacement never hits the reviewer limit.
        mock.call("DELETE", f"{_MEMBERS}/bob@example.com", params=parent),
        mock.call("DELETE", f"{_MEMBERS}/carol@example.com", params=parent),
        mock.call("POST", _MEMBERS, json={"user": "dave@example.com"}),
    ]
    assert members == [
        ReviewQueueMember(user="dave@example.com"),
        ReviewQueueMember(user="alice@example.com", added_by="owner@example.com"),
    ]


def test_set_review_queue_members_on_queue_names_steps_done_before_a_failure():
    listing = {"review_queue_members": [{"user": "bob@example.com"}]}
    failure = MlflowException("Not allowed.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=[listing, {}, failure]):
        with pytest.raises(MlflowException, match="stopped partway") as e:
            set_review_queue_members("1", "rq1", ["alice@example.com"])
    assert "Removed so far: ['bob@example.com']. Added so far: []" in e.value.message
    assert e.value.error_code == "INVALID_STATE"


def test_set_review_queue_members_on_labeling_session(labeling_store):
    session = _session(["alice@example.com"])
    with mock.patch(_CALL) as mock_call:
        members = set_review_queue_members(
            session, users=["bob@example.com", "carol@example.com", "bob@example.com"]
        )
    labeling_store.set_session_assigned_users.assert_called_once_with(
        session, ["bob@example.com", "carol@example.com"]
    )
    labeling_store.get_labeling_sessions.assert_not_called()
    mock_call.assert_not_called()
    assert [m.user for m in members] == ["bob@example.com", "carol@example.com"]


def test_add_review_queue_member_grants_the_reviewer_access(grant_reviewer_access):
    with mock.patch(_CALL, return_value={"user": "alice@example.com"}):
        add_review_queue_member("1", "rq1", "alice@example.com")
    grant_reviewer_access.assert_called_once_with("1", ["alice@example.com"], queue_id="rq1")


def test_add_review_queue_members_grants_the_reviewers_added(grant_reviewer_access):
    responses = [{"user": "alice@example.com"}, {"user": "bob@example.com"}]
    with mock.patch(_CALL, side_effect=responses):
        add_review_queue_members("1", "rq1", ["alice@example.com", "bob@example.com"])
    grant_reviewer_access.assert_called_once_with(
        "1", ["alice@example.com", "bob@example.com"], queue_id="rq1"
    )


def test_add_review_queue_members_grants_the_ones_added_before_a_failure(grant_reviewer_access):
    failure = MlflowException("Too many reviewers.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=[{"user": "alice@example.com"}, failure]):
        with pytest.raises(MlflowException, match="Couldn't add 'bob@example.com'"):
            add_review_queue_members("1", "rq1", ["alice@example.com", "bob@example.com"])
    grant_reviewer_access.assert_called_once_with("1", ["alice@example.com"], queue_id="rq1")


def test_set_review_queue_members_grants_only_new_reviewers(grant_reviewer_access):
    listing = {"review_queue_members": [{"user": "alice@example.com"}, {"user": "bob@example.com"}]}
    with mock.patch(_CALL, side_effect=[listing, {}, {"user": "carol@example.com"}]):
        set_review_queue_members("1", "rq1", ["alice@example.com", "carol@example.com"])
    grant_reviewer_access.assert_called_once_with("1", ["carol@example.com"], queue_id="rq1")


def test_set_review_queue_members_grants_the_ones_added_before_a_failure(grant_reviewer_access):
    failure = MlflowException("Too many reviewers.", INVALID_STATE)
    listing = {"review_queue_members": []}
    with mock.patch(_CALL, side_effect=[listing, {"user": "alice@example.com"}, failure]):
        with pytest.raises(MlflowException, match="stopped partway"):
            set_review_queue_members("1", "rq1", ["alice@example.com", "bob@example.com"])
    grant_reviewer_access.assert_called_once_with("1", ["alice@example.com"], queue_id="rq1")


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (add_review_queue_member, ("1", "rq1", "alice@example.com")),
        (add_review_queue_members, ("1", "rq1", ["alice@example.com"])),
        (set_review_queue_members, ("1", "rq1", ["alice@example.com"])),
    ],
)
def test_grant_access_false_adds_without_granting(grant_reviewer_access, func, args):
    response = {"user": "alice@example.com", "review_queue_members": []}
    with mock.patch(_CALL, return_value=response) as mock_call:
        func(*args, grant_access=False)
    mock_call.assert_any_call("POST", _MEMBERS, json={"user": "alice@example.com"})
    grant_reviewer_access.assert_not_called()


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [
        (add_review_queue_member, {"user": "alice@example.com"}),
        (add_review_queue_members, {"users": ["alice@example.com"]}),
        (set_review_queue_members, {"users": ["alice@example.com"]}),
    ],
)
def test_labeling_session_rejects_grant_access_false(
    labeling_store, grant_reviewer_access, func, kwargs
):
    with pytest.raises(MlflowException, match="can't take `grant_access=False` with a"):
        func(_session([]), **kwargs, grant_access=False)
    labeling_store.get_labeling_sessions.assert_not_called()
    labeling_store.set_session_assigned_users.assert_not_called()
    grant_reviewer_access.assert_not_called()


def test_labeling_session_grants_only_through_the_labeling_sdk(
    labeling_store, grant_reviewer_access
):
    labeling_store.get_labeling_sessions.return_value = [_session([])]
    add_review_queue_member(_session([]), user="alice@example.com")
    set_review_queue_members(_session([]), users=["bob@example.com"])
    assert labeling_store.set_session_assigned_users.call_count == 2
    grant_reviewer_access.assert_not_called()


def test_add_review_queue_items():
    parent = "experiments/1/reviewQueues/rq1"
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call:
        items = add_review_queue_items(
            "1",
            "rq1",
            trace_ids=["tr-1", "trace:/catalog.schema/tr-2"],
            dataset_id="ds1",
            dataset_record_ids=["r1"],
        )
    mock_call.assert_called_once_with(
        "POST",
        f"{parent}/items:batchCreate",
        json={
            "requests": [
                {
                    "parent": parent,
                    "review_queue_item": {"kind": "V4_TRACE", "v4_trace": {"trace_id": "tr-1"}},
                },
                {
                    "parent": parent,
                    "review_queue_item": {
                        "kind": "V4_TRACE",
                        "v4_trace": {"trace_id": "tr-2"},
                    },
                },
                {
                    "parent": parent,
                    "review_queue_item": {
                        "kind": "DATASET_RECORD",
                        "dataset_record": {"dataset_id": "ds1", "dataset_record_id": "r1"},
                    },
                },
            ]
        },
    )
    assert [i.item_id for i in items] == ["i1"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "Specify `trace_ids` and/or `dataset_record_ids`"),
        ({"trace_ids": []}, "Specify `trace_ids` and/or `dataset_record_ids`"),
        ({"dataset_record_ids": ["r1"]}, "`dataset_id` is required"),
    ],
)
def test_add_review_queue_items_validation(kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            add_review_queue_items("1", "rq1", **kwargs)
    mock_call.assert_not_called()


_CALL_API = "mlflow.genai.databricks.review_queues._client.call_api"
_ITEMS_PATH = "experiments/1/reviewQueues/rq1/items:batchCreate"


def _trace(trace_id, location):
    info = TraceInfo(
        trace_id=trace_id, trace_location=location, request_time=0, state=TraceState.OK
    )
    return Trace(info=info, data=TraceData(spans=[]))


def _v3_trace(trace_id, experiment_id="1"):
    return _trace(trace_id, TraceLocation.from_experiment_id(experiment_id))


def _uc_trace(trace_id, prefix="pfx"):
    location = TraceLocation.from_databricks_uc_table_prefix("main", "traces", prefix)
    return _trace(f"trace:/main.traces.{prefix}/{trace_id}", location)


def _experiment_at(location):
    tags = [{"key": "mlflow.experiment.databricksTraceDestinationPath", "value": location}]
    return {"experiment": {"tags": tags if location else []}}


def _sent_items(mock_call):
    return [
        r["review_queue_item"]
        for c in mock_call.call_args_list
        if c.args[1].endswith(":batchCreate")
        for r in c.kwargs["json"]["requests"]
    ]


def _trace_items(*trace_ids):
    return [{"kind": "V4_TRACE", "v4_trace": {"trace_id": t}} for t in trace_ids]


def _record_items(dataset_id, *record_ids):
    return [
        {
            "kind": "DATASET_RECORD",
            "dataset_record": {"dataset_id": dataset_id, "dataset_record_id": r},
        }
        for r in record_ids
    ]


@pytest.mark.parametrize(
    "traces",
    [
        [_v3_trace("tr-1"), _v3_trace("tr-2")],
        [_v3_trace("tr-1").to_json(), _v3_trace("tr-2").to_json()],
        pd.DataFrame({"trace": [_v3_trace("tr-1"), _v3_trace("tr-2").to_json()]}),
    ],
)
def test_add_review_queue_items_from_traces(traces):
    with (
        mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call,
        mock.patch(_CALL_API) as mock_call_api,
    ):
        items = add_review_queue_items("1", "rq1", traces=traces)
    assert _sent_items(mock_call) == _trace_items("tr-1", "tr-2")
    assert [i.item_id for i in items] == ["i1"]
    # Traces stored in the experiment need no lookup to check where they're from.
    mock_call_api.assert_not_called()


def test_add_review_queue_items_from_uc_traces_checks_the_experiment_location():
    with (
        mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call,
        mock.patch(_CALL_API, return_value=_experiment_at("main.traces.pfx")) as mock_call_api,
    ):
        add_review_queue_items("1", "rq1", traces=[_uc_trace("a1"), _uc_trace("a2")])
    mock_call_api.assert_called_once_with(
        "GET", "/api/2.0/mlflow/experiments/get", params={"experiment_id": "1"}
    )
    assert _sent_items(mock_call) == _trace_items("a1", "a2")


@pytest.mark.parametrize(
    ("trace", "experiment", "match"),
    [
        (_v3_trace("tr-9", "2"), None, "is in experiment '2', but a review queue can only hold"),
        (
            _uc_trace("a1", "other"),
            "main.traces.pfx",
            "which stores its traces in 'main.traces.pfx'",
        ),
        (_uc_trace("a1"), None, "which doesn't store traces in Unity Catalog"),
        (
            _trace("tr-9", TraceLocation(type=TraceLocationType.INFERENCE_TABLE)),
            None,
            r"isn't stored in an experiment or in Unity Catalog \(its location type is "
            r"INFERENCE_TABLE\), but a review queue can only hold traces from its own experiment",
        ),
        (
            _trace("tr-9", TraceLocation(type=TraceLocationType.TRACE_LOCATION_TYPE_UNSPECIFIED)),
            None,
            r"its location type is TRACE_LOCATION_TYPE_UNSPECIFIED",
        ),
    ],
)
def test_add_review_queue_items_rejects_traces_from_elsewhere(trace, experiment, match):
    with (
        mock.patch(_CALL) as mock_call,
        mock.patch(_CALL_API, return_value=_experiment_at(experiment)),
    ):
        with pytest.raises(MlflowException, match=match):
            add_review_queue_items("1", "rq1", trace_ids=["tr-1"], traces=[trace])
    mock_call.assert_not_called()


@pytest.mark.parametrize(
    ("traces", "match"),
    [
        (pd.DataFrame({"trace_id": ["tr-1"]}), "must have a 'trace' column"),
        (["tr-1"], "pass trace IDs with `trace_ids`"),
        ([1], "got int"),
        ([None], "got NoneType"),
    ],
)
def test_add_review_queue_items_rejects_what_isnt_a_trace(traces, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            add_review_queue_items("1", "rq1", traces=traces)
    mock_call.assert_not_called()


def test_add_review_queue_items_dataset_by_name_adds_every_record():
    records = "datasets/tid-1/records"
    responses = {
        ("GET", records, None): {
            "dataset_records": [{"dataset_record_id": "r1"}, {"dataset_record_id": "r2"}],
            "next_page_token": "tok",
        },
        ("GET", records, "tok"): {"dataset_records": [{"dataset_record_id": "r3"}]},
        ("POST", _ITEMS_PATH, None): {"review_queue_items": [_ITEM]},
    }

    def call(method, path, *, json=None, params=None):
        return responses[(method, path, (params or {}).get("page_token"))]

    with (
        mock.patch(_CALL, side_effect=call) as mock_call,
        mock.patch(_CALL_API, return_value={"table_id": "tid-1"}) as mock_call_api,
    ):
        add_review_queue_items("1", "rq1", dataset="`main`.`evals`.`set a`")
    mock_call_api.assert_called_once_with("GET", "/api/2.1/unity-catalog/tables/main.evals.set%20a")
    assert _sent_items(mock_call) == _record_items("tid-1", "r1", "r2", "r3")


def test_add_review_queue_items_dataset_by_name_with_record_ids():
    with (
        mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call,
        mock.patch(_CALL_API, return_value={"table_id": "tid-1"}),
    ):
        add_review_queue_items(
            "1", "rq1", dataset="main.evals.set_a", dataset_record_ids=["r2"], trace_ids=["tr-1"]
        )
    # Only the records asked for: the dataset's records aren't listed.
    assert mock_call.call_count == 1
    assert _sent_items(mock_call) == _trace_items("tr-1") + _record_items("tid-1", "r2")


def test_add_review_queue_items_empty_dataset():
    with (
        mock.patch(_CALL, return_value={"dataset_records": []}) as mock_call,
        mock.patch(_CALL_API, return_value={"table_id": "tid-1"}),
    ):
        with pytest.raises(MlflowException, match="Dataset 'main.evals.empty' has no records"):
            add_review_queue_items("1", "rq1", dataset="main.evals.empty")
    assert _sent_items(mock_call) == []


def test_add_review_queue_items_rejects_dataset_and_dataset_id():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="not both"):
            add_review_queue_items("1", "rq1", dataset="main.evals.set_a", dataset_id="ds1")
    mock_call.assert_not_called()


def test_add_review_queue_items_dataset_id_without_records_is_unchanged():
    # As before `dataset` was added, `dataset_id` only qualifies `dataset_record_ids`.
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call:
        add_review_queue_items("1", "rq1", trace_ids=["tr-1"], dataset_id="ds1")
    assert _sent_items(mock_call) == _trace_items("tr-1")


def test_add_review_queue_items_sends_each_item_once():
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call:
        add_review_queue_items(
            "1", "rq1", trace_ids=["tr-1", "tr-2", "tr-1"], traces=[_v3_trace("tr-2")]
        )
    assert _sent_items(mock_call) == _trace_items("tr-1", "tr-2")


def test_add_review_queue_items_sends_batches_of_100():
    trace_ids = [f"tr-{i}" for i in range(250)]

    def call(method, path, *, json=None, params=None):
        name = f"experiments/1/reviewQueues/rq1/items/b{len(json['requests'])}"
        return {"review_queue_items": [{**_ITEM, "name": name}]}

    with mock.patch(_CALL, side_effect=call) as mock_call:
        items = add_review_queue_items("1", "rq1", trace_ids=trace_ids)
    assert [len(c.kwargs["json"]["requests"]) for c in mock_call.call_args_list] == [100, 100, 50]
    assert _sent_items(mock_call) == _trace_items(*trace_ids)
    assert [i.item_id for i in items] == ["b100", "b100", "b50"]


def test_add_review_queue_items_says_some_may_be_attached_when_a_later_batch_fails():
    cap = MlflowException("Queue rq1 has 100 of at most 150 items.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=[{"review_queue_items": [_ITEM]}, cap]):
        with pytest.raises(MlflowException, match="some may already be attached") as e:
            add_review_queue_items("1", "rq1", trace_ids=[f"tr-{i}" for i in range(160)])
    assert "Couldn't attach all 160 items" in e.value.message
    assert "Attaching the same items again is safe." in e.value.message
    assert "Queue rq1 has 100 of at most 150 items." in e.value.message
    assert e.value.error_code == "INVALID_STATE"


def test_add_review_queue_items_says_some_may_be_attached_when_the_first_batch_fails():
    # The server attaches items one at a time, so even the first batch can fail partway.
    cap = MlflowException("Queue rq1 has 150 of at most 150 items.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=cap):
        with pytest.raises(MlflowException, match="some may already be attached") as e:
            add_review_queue_items("1", "rq1", trace_ids=["tr-1", "tr-2"])
    assert "Attached" not in e.value.message


def test_add_review_queue_items_first_batch_failure_is_unchanged():
    cap = MlflowException("Queue rq1 has 150 of at most 150 items.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=cap):
        with pytest.raises(MlflowException, match="^Queue rq1 has 150 of at most 150 items.$"):
            add_review_queue_items("1", "rq1", trace_ids=["tr-1"])


def test_add_review_queue_items_with_assignees():
    parent = "experiments/1/reviewQueues/rq1"
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call:
        add_review_queue_items(
            "1",
            "rq1",
            trace_ids=["tr-1"],
            dataset_id="ds1",
            dataset_record_ids=["r1"],
            assignees=["Alice@example.com", "bob@example.com", "Alice@example.com"],
        )
    # Emails are sent as given: the server doesn't normalize case.
    assignees = ["Alice@example.com", "bob@example.com"]
    mock_call.assert_called_once_with(
        "POST",
        f"{parent}/items:batchCreate",
        json={
            "requests": [
                {
                    "parent": parent,
                    "review_queue_item": {
                        "kind": "V4_TRACE",
                        "v4_trace": {"trace_id": "tr-1"},
                        "assignees": assignees,
                    },
                },
                {
                    "parent": parent,
                    "review_queue_item": {
                        "kind": "DATASET_RECORD",
                        "dataset_record": {"dataset_id": "ds1", "dataset_record_id": "r1"},
                        "assignees": assignees,
                    },
                },
            ]
        },
    )


def test_add_review_queue_items_with_assignees_dedupes_items_ignoring_assignees():
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call:
        add_review_queue_items("1", "rq1", trace_ids=["tr-1", "tr-1"], assignees=["a@x.com"])
    assert _sent_items(mock_call) == [
        {"kind": "V4_TRACE", "v4_trace": {"trace_id": "tr-1"}, "assignees": ["a@x.com"]}
    ]


def test_add_review_queue_items_rejects_assignees_as_a_string():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="`assignees` must be a list"):
            add_review_queue_items("1", "rq1", trace_ids=["tr-1"], assignees="a@x.com")
    mock_call.assert_not_called()


def test_remove_review_queue_items():
    with mock.patch(_CALL, return_value={}) as mock_call:
        remove_review_queue_items("1", "rq1", ["i1", "i2"])
    mock_call.assert_called_once_with(
        "POST",
        "experiments/1/reviewQueues/rq1/items:batchDelete",
        json={
            "names": [
                "experiments/1/reviewQueues/rq1/items/i1",
                "experiments/1/reviewQueues/rq1/items/i2",
            ]
        },
    )


@pytest.mark.parametrize(
    ("status", "expected_filter"),
    [
        (None, None),
        ("COMPLETE", "status=COMPLETE"),
        (ReviewStatus.PENDING, "status=PENDING"),
    ],
)
def test_list_review_queue_items(status, expected_filter):
    resp = {"review_queue_items": [_ITEM], "next_page_token": "tok"}
    with mock.patch(_CALL, return_value=resp) as mock_call:
        items = list_review_queue_items("1", "rq1", status=status, max_results=20)
    mock_call.assert_called_once_with(
        "GET",
        "experiments/1/reviewQueues/rq1/items",
        params={"filter": expected_filter, "page_size": 20, "page_token": None},
    )
    assert [i.item_id for i in items] == ["i1"]
    assert items.token == "tok"


@pytest.mark.parametrize(
    ("kwargs", "expected_filter"),
    [
        ({"assignee": "Alice@example.com"}, 'assignee="Alice@example.com"'),
        ({"unassigned": True}, "unassigned=true"),
        ({"unassigned": None}, None),
    ],
)
def test_list_review_queue_items_by_assignee(kwargs, expected_filter):
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}) as mock_call:
        list_review_queue_items("1", "rq1", **kwargs)
    mock_call.assert_called_once_with(
        "GET",
        "experiments/1/reviewQueues/rq1/items",
        params={"filter": expected_filter, "page_size": None, "page_token": None},
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"status": "PENDING", "assignee": "a@x.com"}, "Pass at most one of `status`"),
        ({"status": "PENDING", "unassigned": True}, "Pass at most one of `status`"),
        ({"assignee": "a@x.com", "unassigned": True}, "Pass at most one of `status`"),
        ({"unassigned": False}, "`unassigned=False` isn't supported"),
        ({"assignee": 'a"@x.com'}, "can't contain a double quote"),
    ],
)
def test_list_review_queue_items_rejects_filter_combinations(kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match) as e:
            list_review_queue_items("1", "rq1", **kwargs)
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    mock_call.assert_not_called()


def test_set_review_queue_item_status():
    resp = {**_ITEM, "status": "COMPLETE", "completed_by": "alice@example.com"}
    with mock.patch(_CALL, return_value=resp) as mock_call:
        item = set_review_queue_item_status("1", "rq1", "i1", "COMPLETE")
    name = "experiments/1/reviewQueues/rq1/items/i1"
    mock_call.assert_called_once_with(
        "PATCH",
        name,
        json={"name": name, "status": "COMPLETE"},
        params={"update_mask": "status"},
    )
    assert item.status == ReviewStatus.COMPLETE
    assert item.completed_by == "alice@example.com"


@pytest.mark.parametrize(
    ("item_kind", "expected"),
    [(None, None), ("V4_TRACE", "V4_TRACE"), (ItemKind.DATASET_RECORD, "DATASET_RECORD")],
)
def test_resolve_effective_review_questions(item_kind, expected):
    with mock.patch(_CALL, return_value={"review_questions": [_QUESTION]}) as mock_call:
        questions = resolve_effective_review_questions("1", "rq1", item_kind=item_kind)
    mock_call.assert_called_once_with(
        "GET",
        "experiments/1/reviewQueues/rq1/effectiveQuestions:resolve",
        params={"item_kind": expected},
    )
    assert [q.question_id for q in questions] == ["q1"]


_MIGRATE_PATH = "experiments/1/reviewQueues:migrateLabelingSession"
_MIGRATION_PLAN = {"review_queue": "experiments/1/reviewQueues/rq-ls1", "items_to_add": 2}
_WARNING = {
    "code": "TEXT_LIST_QUESTION_DROPPED",
    "severity": "WARNING",
    "count": 1,
    "message": "1 text-list question(s) are not migrated.",
}
_READY_DRY_RUN = {"plan": _MIGRATION_PLAN, "issues": [_WARNING], "plan_token": "v1.tok"}
_BLOCKED_DRY_RUN = {
    "plan": _MIGRATION_PLAN,
    "issues": [
        _WARNING,
        {
            "code": "TOO_MANY_MEMBERS",
            "severity": "BLOCKING",
            "count": 18,
            "limit": 16,
            "message": "The review queue would have 18 members, more than a review queue allows.",
        },
    ],
}
_MIGRATED = {"plan": _MIGRATION_PLAN, "issues": [_WARNING], "review_queue": _QUEUE}


def test_migrate_labeling_session_dry_run():
    with mock.patch(_CALL, return_value=_READY_DRY_RUN) as mock_call:
        result = migrate_labeling_session("1", "ls1", dry_run=True)

    mock_call.assert_called_once_with(
        "POST", _MIGRATE_PATH, json={"labeling_session_id": "ls1", "dry_run": True}
    )
    assert result.plan.review_queue_id == "rq-ls1"
    assert [w.code for w in result.warnings] == ["TEXT_LIST_QUESTION_DROPPED"]
    assert result.plan_token == "v1.tok"
    assert result.review_queue is None


def test_migrate_labeling_session_with_plan_token():
    with mock.patch(_CALL, return_value=_MIGRATED) as mock_call:
        result = migrate_labeling_session("1", "ls1", plan_token="v1.tok")

    mock_call.assert_called_once_with(
        "POST",
        _MIGRATE_PATH,
        json={"labeling_session_id": "ls1", "dry_run": False, "plan_token": "v1.tok"},
    )
    assert result.review_queue.queue_id == "rq1"


def test_migrate_labeling_session_previews_then_migrates():
    with mock.patch(_CALL, side_effect=[_READY_DRY_RUN, _MIGRATED]) as mock_call:
        result = migrate_labeling_session("1", "ls1")

    assert mock_call.call_args_list == [
        mock.call("POST", _MIGRATE_PATH, json={"labeling_session_id": "ls1", "dry_run": True}),
        mock.call(
            "POST",
            _MIGRATE_PATH,
            json={"labeling_session_id": "ls1", "dry_run": False, "plan_token": "v1.tok"},
        ),
    ]
    assert result.review_queue.queue_id == "rq1"
    assert [w.code for w in result.warnings] == ["TEXT_LIST_QUESTION_DROPPED"]


def test_migrate_labeling_session_raises_when_blocked():
    with mock.patch(_CALL, return_value=_BLOCKED_DRY_RUN) as mock_call:
        with pytest.raises(
            MlflowException, match="18 members, more than a review queue allows"
        ) as e:
            migrate_labeling_session("1", "ls1")

    mock_call.assert_called_once_with(
        "POST", _MIGRATE_PATH, json={"labeling_session_id": "ls1", "dry_run": True}
    )
    assert e.value.error_code == "INVALID_STATE"
    # Only blocking issues explain the failure.
    assert "text-list" not in e.value.message


def test_migrate_labeling_session_rejects_dry_run_with_plan_token():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="can't be combined with `dry_run=True`"):
            migrate_labeling_session("1", "ls1", dry_run=True, plan_token="v1.tok")
    mock_call.assert_not_called()


@pytest.mark.parametrize(
    ("status_code", "error_code"),
    [(403, "FEATURE_DISABLED"), (409, "ABORTED"), (400, "INVALID_STATE")],
)
def test_migrate_labeling_session_surfaces_server_error_codes(status_code, error_code):
    mlflow.set_tracking_uri("databricks")
    response = requests.Response()
    response.status_code = status_code
    response._content = f'{{"error_code": "{error_code}", "message": "Rejected."}}'.encode()
    with (
        mock.patch.object(_client, "get_databricks_host_creds") as mock_creds,
        mock.patch.object(_client, "http_request", return_value=response) as mock_request,
    ):
        with pytest.raises(MlflowException, match="Rejected.") as exc_info:
            migrate_labeling_session("1", "ls1", plan_token="v1.tok")

    mock_creds.assert_called_once_with("databricks")
    mock_request.assert_called_once()
    assert exc_info.value.error_code == error_code


def test_set_review_queue_item_status_surfaces_permission_denied_on_assigned_items():
    denied = MlflowException("Only the item's assignees can review it.", PERMISSION_DENIED)
    with mock.patch(_CALL, side_effect=denied):
        with pytest.raises(MlflowException, match="assignees") as e:
            set_review_queue_item_status("1", "rq1", "i1", "COMPLETE")
    assert e.value.error_code == "PERMISSION_DENIED"


# ---- Item assignees ----

_PARENT = "experiments/1/reviewQueues/rq1"
_MODIFY = f"{_PARENT}/items:batchModifyAssignees"


@pytest.fixture(autouse=True)
def no_sleep():
    with mock.patch("mlflow.genai.databricks.review_queues.api.time.sleep") as mock_sleep:
        yield mock_sleep


def _modify_response(method, path, *, json=None, params=None):
    return {
        "review_queue_items": [
            {**_ITEM, "name": n, "assignees": json.get("add_assignees", [])} for n in json["names"]
        ]
    }


def _item_names(n):
    return [f"{_PARENT}/items/i{i}" for i in range(n)]


@pytest.mark.parametrize(
    ("num_users", "expected_sizes"),
    [(1, [99, 99, 52]), (3, [97, 97, 56]), (5, [95, 95, 60])],
)
def test_add_review_queue_item_assignees_batches_by_names_plus_users(num_users, expected_sizes):
    users = [f"u{i}@example.com" for i in range(num_users)]
    item_ids = [f"i{i}" for i in range(250)]
    with mock.patch(_CALL, side_effect=_modify_response) as mock_call:
        items = add_review_queue_item_assignees("1", "rq1", item_ids, users)
    sizes = [len(c.kwargs["json"]["names"]) for c in mock_call.call_args_list]
    assert sizes == expected_sizes
    for c in mock_call.call_args_list:
        assert c.args == ("POST", _MODIFY)
        assert c.kwargs["json"]["add_assignees"] == users
        assert "remove_assignees" not in c.kwargs["json"]
        assert len(c.kwargs["json"]["names"]) + len(users) <= 100
    assert [n for c in mock_call.call_args_list for n in c.kwargs["json"]["names"]] == (
        _item_names(250)
    )
    assert [i.item_id for i in items] == item_ids
    assert items[0].assignees == users


def test_add_review_queue_item_assignees_dedupes_items_and_users():
    with mock.patch(_CALL, side_effect=_modify_response) as mock_call:
        add_review_queue_item_assignees(
            "1", "rq1", ["i0", "i1", "i0"], ["Alice@example.com", "Alice@example.com", "b@x.com"]
        )
    mock_call.assert_called_once_with(
        "POST",
        _MODIFY,
        json={"names": _item_names(2), "add_assignees": ["Alice@example.com", "b@x.com"]},
    )


def test_remove_review_queue_item_assignees_batches_of_100():
    item_ids = [f"i{i}" for i in range(250)]
    with mock.patch(_CALL, side_effect=_modify_response) as mock_call:
        items = remove_review_queue_item_assignees(
            "1", "rq1", item_ids, ["a@x.com", "b@x.com", "c@x.com"]
        )
    assert [len(c.kwargs["json"]["names"]) for c in mock_call.call_args_list] == [100, 100, 50]
    for c in mock_call.call_args_list:
        assert c.kwargs["json"]["remove_assignees"] == ["a@x.com", "b@x.com", "c@x.com"]
        assert "add_assignees" not in c.kwargs["json"]
    assert len(items) == 250


@pytest.mark.parametrize(
    ("func", "verb", "done"),
    [
        (add_review_queue_item_assignees, "Added assignees to", 99),
        (remove_review_queue_item_assignees, "Removed assignees from", 100),
    ],
)
def test_modify_item_assignees_reports_the_earlier_batches_when_a_later_one_fails(func, verb, done):
    error = MlflowException("b@x.com is not a member of the queue.", INVALID_PARAMETER_VALUE)
    first = _modify_response("POST", _MODIFY, json={"names": _item_names(1)})
    with mock.patch(_CALL, side_effect=[first, error]) as mock_call:
        with pytest.raises(MlflowException, match=f"{verb} {done} of 250 items") as e:
            func("1", "rq1", [f"i{i}" for i in range(250)], ["a@x.com"])
    assert mock_call.call_count == 2
    assert "Repeating the call is safe." in e.value.message
    assert "b@x.com is not a member of the queue." in e.value.message
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    "func", [add_review_queue_item_assignees, remove_review_queue_item_assignees]
)
def test_modify_item_assignees_first_batch_failure_is_unchanged(func):
    error = MlflowException("b@x.com is not a member of the queue.", INVALID_PARAMETER_VALUE)
    with mock.patch(_CALL, side_effect=error):
        with pytest.raises(MlflowException, match="^b@x.com is not a member of the queue.$"):
            func("1", "rq1", ["i0"], ["b@x.com"])


@pytest.mark.parametrize(
    "call",
    [
        lambda: add_review_queue_item_assignees("1", "rq1", ["i0"], ["a@x.com"]),
        lambda: remove_review_queue_item_assignees("1", "rq1", ["i0"], ["a@x.com"]),
        lambda: set_review_queue_item_assignees("1", "rq1", "i0", ["a@x.com"]),
    ],
)
def test_item_assignee_functions_retry_aborted_then_raise(call, no_sleep):
    aborted = MlflowException("Transaction conflict.", ABORTED)
    with mock.patch(_CALL, side_effect=aborted) as mock_call:
        with pytest.raises(MlflowException, match="Transaction conflict.") as e:
            call()
    assert e.value.error_code == "ABORTED"
    assert mock_call.call_count == 4
    assert [c.args[0] for c in no_sleep.call_args_list] == [1.0, 2.0, 4.0]
    # Every attempt sends the same request.
    assert all(c == mock_call.call_args_list[0] for c in mock_call.call_args_list)


def test_item_assignee_functions_retry_aborted_then_succeed(no_sleep):
    aborted = MlflowException("Transaction conflict.", ABORTED)
    ok = _modify_response("POST", _MODIFY, json={"names": [f"{_PARENT}/items/i0"]})
    with mock.patch(_CALL, side_effect=[aborted, ok]) as mock_call:
        items = add_review_queue_item_assignees("1", "rq1", ["i0"], ["a@x.com"])
    assert mock_call.call_count == 2
    assert no_sleep.call_count == 1
    assert [i.item_id for i in items] == ["i0"]


def test_item_assignee_functions_do_not_retry_other_errors(no_sleep):
    denied = MlflowException("Requires CAN_EDIT.", PERMISSION_DENIED)
    with mock.patch(_CALL, side_effect=denied) as mock_call:
        with pytest.raises(MlflowException, match="Requires CAN_EDIT."):
            add_review_queue_item_assignees("1", "rq1", ["i0"], ["a@x.com"])
    assert mock_call.call_count == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize(
    "call",
    [
        lambda: add_review_queue_item_assignees("1", "rq1", [f"i{i}" for i in range(250)], ["a"]),
        lambda: remove_review_queue_item_assignees(
            "1", "rq1", [f"i{i}" for i in range(250)], ["a"]
        ),
        lambda: set_review_queue_item_assignees("1", "rq1", "i0", ["a", "b"]),
        lambda: add_review_queue_items("1", "rq1", trace_ids=["tr-1", "tr-2"], assignees=["a"]),
    ],
)
def test_assignee_calls_send_identical_requests_when_repeated(call):
    with mock.patch(_CALL, side_effect=_modify_or_item_response) as first:
        call()
    with mock.patch(_CALL, side_effect=_modify_or_item_response) as second:
        call()
    assert first.call_args_list == second.call_args_list


def _modify_or_item_response(method, path, *, json=None, params=None):
    if path.endswith(":batchModifyAssignees"):
        return _modify_response(method, path, json=json)
    if path.endswith(":batchCreate"):
        return {"review_queue_items": [_ITEM]}
    return {**_ITEM, "assignees": json["assignees"]}


@pytest.mark.parametrize(
    ("assignees", "expected"),
    [(["Alice@example.com", "b@x.com", "b@x.com"], ["Alice@example.com", "b@x.com"]), ([], [])],
)
def test_set_review_queue_item_assignees(assignees, expected):
    resp = {**_ITEM, "assignees": expected}
    with mock.patch(_CALL, return_value=resp) as mock_call:
        item = set_review_queue_item_assignees("1", "rq1", "i1", assignees)
    name = f"{_PARENT}/items/i1"
    mock_call.assert_called_once_with(
        "PATCH",
        name,
        json={"name": name, "assignees": expected},
        params={"update_mask": "assignees"},
    )
    assert item.assignees == expected


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: add_review_queue_item_assignees("1", "rq1", ["i0"], []), "must not be empty"),
        (lambda: remove_review_queue_item_assignees("1", "rq1", ["i0"], []), "must not be empty"),
        (
            lambda: add_review_queue_item_assignees("1", "rq1", ["i0"], "a@x.com"),
            "`assignees` must be a list",
        ),
        (
            lambda: add_review_queue_item_assignees("1", "rq1", "i0", ["a@x.com"]),
            "`item_ids` must be a list",
        ),
        (
            lambda: set_review_queue_item_assignees("1", "rq1", "i0", "a@x.com"),
            "`assignees` must be a list",
        ),
        (
            lambda: add_review_queue_item_assignees(
                "1", "rq1", ["i0"], [f"u{i}" for i in range(100)]
            ),
            "Can't add 100 assignees at once",
        ),
    ],
)
def test_item_assignee_functions_validate_arguments(call, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            call()
    mock_call.assert_not_called()


def test_modify_item_assignees_with_no_items_sends_nothing():
    with mock.patch(_CALL) as mock_call:
        assert add_review_queue_item_assignees("1", "rq1", [], ["a@x.com"]) == []
    mock_call.assert_not_called()

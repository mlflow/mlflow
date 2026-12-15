import inspect
import logging
from unittest import mock

import pandas as pd
import pytest
import requests

import mlflow
from mlflow.entities import (
    Expectation,
    Feedback,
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
    assign_review_queue_items,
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
    sync_review_queue_to_dataset,
    update_review_question,
    update_review_queue,
)
from mlflow.genai.databricks.review_queues.api import _fetch_trace
from mlflow.genai.labeling import LabelingSession
from mlflow.genai.labeling.stores import DatabricksLabelingStore
from mlflow.protos.databricks_pb2 import (
    ABORTED,
    FEATURE_DISABLED,
    INVALID_PARAMETER_VALUE,
    INVALID_STATE,
    NOT_FOUND,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
)

_CALL = "mlflow.genai.databricks.review_queues._client.call"


@pytest.fixture(autouse=True)
def grant_reviewer_access():
    with mock.patch.object(_grants, "grant_reviewer_access") as mock_grant:
        yield mock_grant


@pytest.fixture(autouse=True)
def grant_item_access():
    with mock.patch.object(_grants, "grant_item_access") as mock_grant:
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


def _question(question_id, title, type="FEEDBACK"):
    return {
        "name": f"experiments/1/reviewQuestions/{question_id}",
        "title": title,
        "type": type,
        "text": {},
    }


def _questions_pages(*pages):
    # Each page is answered in turn; every page but the last links to the next.
    responses = {
        None if i == 0 else f"tok{i}": {
            "review_questions": page,
            **({"next_page_token": f"tok{i + 1}"} if i + 1 < len(pages) else {}),
        }
        for i, page in enumerate(pages)
    }
    return lambda method, path, *, params=None, json=None: responses[params["page_token"]]


def test_get_review_question_by_title_pages_and_matches_exactly():
    pages = _questions_pages(
        [_question("q1", "correct?"), _question("q2", "Correct? ")],
        [_question("q3", "Correct?")],
    )
    with mock.patch(_CALL, side_effect=pages) as mock_call:
        question = get_review_question("1", title="Correct?")
    assert question.question_id == "q3"
    assert [c.kwargs["params"]["page_token"] for c in mock_call.call_args_list] == [None, "tok1"]
    assert {c.args[:2] for c in mock_call.call_args_list} == {
        ("GET", "experiments/1/reviewQuestions")
    }


def test_get_review_question_by_title_not_found():
    with mock.patch(_CALL, side_effect=_questions_pages([_question("q1", "Other")])):
        with pytest.raises(MlflowException, match="No review question titled 'Correct\\?'") as e:
            get_review_question("1", title="Correct?")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_get_review_question_by_title_with_several_matches():
    pages = _questions_pages([_question("q1", "Correct?")], [_question("q2", "Correct?")])
    with mock.patch(_CALL, side_effect=pages):
        with pytest.raises(MlflowException, match="2 review questions") as e:
            get_review_question("1", title="Correct?")
    assert "'q1', 'q2'. Pass its `question_id` instead." in e.value.message
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (("q1",), {"title": "Correct?"}, "not both"),
        ((), {}, "Pass `question_id` or `title`.$"),
    ],
)
def test_get_review_question_needs_one_of_id_and_title(args, kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            get_review_question("1", *args, **kwargs)
    mock_call.assert_not_called()


def test_create_review_question_overwrite_updates_the_question_with_that_title():
    listed = {"review_questions": [_question("q1", "Other"), _question("q2", "Correct?")]}
    with mock.patch(_CALL, side_effect=[listed, _question("q2", "Correct?")]) as mock_call:
        question = create_review_question(
            "1",
            title="Correct?",
            type="FEEDBACK",
            input=InputCategorical(options=["yes", "no"]),
            overwrite=True,
        )
    assert question.question_id == "q2"
    # What isn't passed is reset, as a new question's would be; the type and title stay.
    assert mock_call.call_args_list[-1] == mock.call(
        "PATCH",
        "experiments/1/reviewQuestions/q2",
        json={
            "name": "experiments/1/reviewQuestions/q2",
            "instruction": "",
            "categorical": {"options": ["yes", "no"], "multi_select": False},
            "enable_comment": False,
        },
        params={"update_mask": "instruction,categorical,enable_comment"},
    )
    assert not any(c.args[0] == "POST" for c in mock_call.call_args_list)


def test_create_review_question_overwrite_creates_when_no_question_has_that_title():
    with mock.patch(_CALL) as mock_call:
        mock_call.side_effect = [{"review_questions": [_question("q1", "Other")]}, _QUESTION]
        question = create_review_question(
            "1", title="Correct?", type="FEEDBACK", input=InputText(), overwrite=True
        )
    assert question.question_id == "q1"
    assert mock_call.call_args_list[-1] == mock.call(
        "POST",
        "experiments/1/reviewQuestions",
        json={"title": "Correct?", "type": "FEEDBACK", "text": {}},
    )


@pytest.mark.parametrize(
    ("questions", "match"),
    [
        (
            [_question("q1", "Correct?"), _question("q2", "Correct?")],
            "'q1', 'q2'. Update the one you mean with `update_review_question`.",
        ),
        ([_question("q1", "Correct?", type="EXPECTATION")], "has type EXPECTATION"),
    ],
)
def test_create_review_question_overwrite_changes_nothing_it_cant_update(questions, match):
    with mock.patch(_CALL, return_value={"review_questions": questions}) as mock_call:
        with pytest.raises(MlflowException, match=match) as e:
            create_review_question(
                "1", title="Correct?", type="FEEDBACK", input=InputText(), overwrite=True
            )
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    assert [c.args[0] for c in mock_call.call_args_list] == ["GET"]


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


def test_get_review_queue_by_run(labeling_store):
    other = _session([], labeling_session_id="ls0", mlflow_run_id="run0")
    session = _session([])
    labeling_store.get_labeling_sessions.return_value = [other, session]
    with mock.patch(_CALL) as mock_call:
        found = get_review_queue("1", run_id="run1")
    assert found is session
    labeling_store.get_labeling_sessions.assert_called_once_with("1")
    mock_call.assert_not_called()


def test_get_review_queue_by_run_not_found(labeling_store):
    labeling_store.get_labeling_sessions.return_value = [_session([])]
    match = "No labeling session for run 'run9' was found in experiment '1'"
    with pytest.raises(MlflowException, match=match) as e:
        get_review_queue("1", run_id="run9")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"queue_id": "rq1", "run_id": "run1"}, "not both"),
        ({}, "Pass `queue_id`, or `run_id` for a labeling session"),
    ],
)
def test_get_review_queue_needs_queue_id_or_run_id(labeling_store, kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            get_review_queue("1", **kwargs)
    mock_call.assert_not_called()
    labeling_store.get_labeling_sessions.assert_not_called()


def test_delete_review_queue_session(labeling_store):
    session = _session([])
    with (
        mock.patch("mlflow.genai.labeling._get_labeling_store", return_value=labeling_store),
        # `delete_labeling_session` returns the review app, which it looks up after deleting.
        mock.patch("mlflow.genai.labeling.get_databricks_review_app"),
        mock.patch(_CALL) as mock_call,
    ):
        delete_review_queue(session)
    labeling_store.delete_labeling_session.assert_called_once_with(session)
    mock_call.assert_not_called()


def test_delete_review_queue_session_rejects_queue_id(labeling_store):
    with mock.patch("mlflow.genai.labeling._get_labeling_store", return_value=labeling_store):
        with pytest.raises(MlflowException, match="takes no `queue_id`"):
            delete_review_queue(_session([]), "rq1")
    labeling_store.delete_labeling_session.assert_not_called()


def test_delete_review_queue_requires_queue_id():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="`queue_id` is required"):
            delete_review_queue("1")
    mock_call.assert_not_called()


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


def _session(assigned_users, labeling_session_id="ls1", mlflow_run_id="run1"):
    return LabelingSession(
        name="My session",
        assigned_users=list(assigned_users),
        agent=None,
        label_schemas=[],
        labeling_session_id=labeling_session_id,
        mlflow_run_id=mlflow_run_id,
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


def test_add_review_queue_items_grants_the_queues_reviewers(grant_item_access):
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}):
        add_review_queue_items(
            "1",
            "rq1",
            trace_ids=["tr-1", "trace:/main.traces.pfx/a1"],
            dataset_id="ds1",
            dataset_record_ids=["r1", "r2"],
        )
    grant_item_access.assert_called_once_with(
        "1", "rq1", trace_ids=["tr-1", "a1"], dataset_ids=["ds1"], trace_tables_held=False
    )


@pytest.mark.parametrize(
    ("advisories", "held"),
    [
        (["ASSIGNEE_ASSET_ACCESS_HAS_ACCESS", "ASSIGNEE_ASSET_ACCESS_HAS_ACCESS"], True),
        (["ASSIGNEE_ASSET_ACCESS_HAS_ACCESS", "ASSIGNEE_ASSET_ACCESS_NO_ACCESS"], False),
        (["ASSIGNEE_ASSET_ACCESS_HAS_ACCESS", None], False),
    ],
)
def test_add_review_queue_items_passes_on_the_servers_access_check(
    grant_item_access, advisories, held
):
    responses = [{"review_queue_items": [], "assignee_asset_access": a} for a in advisories]
    with mock.patch(_CALL, side_effect=[{k: v for k, v in r.items() if v} for r in responses]):
        add_review_queue_items("1", "rq1", trace_ids=[f"tr-{i}" for i in range(150)])
    assert grant_item_access.call_args.kwargs["trace_tables_held"] is held


def test_add_review_queue_items_without_grants(grant_item_access):
    with mock.patch(_CALL, return_value={"review_queue_items": [_ITEM]}):
        add_review_queue_items("1", "rq1", trace_ids=["tr-1"], grant_access=False)
    grant_item_access.assert_not_called()


def test_add_review_queue_items_grants_what_was_attached_before_a_failure(grant_item_access):
    cap = MlflowException("Queue rq1 has 100 of at most 150 items.", INVALID_STATE)
    trace_ids = [f"tr-{i}" for i in range(160)]
    with mock.patch(_CALL, side_effect=[{"review_queue_items": []}, cap]):
        with pytest.raises(MlflowException, match="some may already be attached"):
            add_review_queue_items("1", "rq1", trace_ids=trace_ids)
    assert grant_item_access.call_args.kwargs["trace_ids"] == trace_ids[:100]


def test_add_review_queue_items_grants_nothing_when_nothing_was_attached(grant_item_access):
    cap = MlflowException("Queue rq1 has 150 of at most 150 items.", INVALID_STATE)
    with mock.patch(_CALL, side_effect=cap):
        with pytest.raises(MlflowException, match="150 of at most 150"):
            add_review_queue_items("1", "rq1", trace_ids=["tr-1"])
    grant_item_access.assert_not_called()


def test_add_review_queue_items_session_keeps_the_labeling_sdks_grants(
    labeling_store, grant_item_access
):
    session = _session([])
    add_review_queue_items(session, dataset="main.evals.set_a")
    grant_item_access.assert_not_called()
    with pytest.raises(MlflowException, match="can't take `grant_access=False`"):
        add_review_queue_items(session, dataset="main.evals.set_a", grant_access=False)
    labeling_store.add_dataset_to_session.assert_called_once()


_FETCH_TRACE = "mlflow.genai.databricks.review_queues.api._fetch_trace"
_TRACING_CLIENT = "mlflow.genai.databricks.review_queues.api.TracingClient"


@pytest.mark.parametrize(
    "traces",
    [
        # A trace from another experiment too: the labeling SDK copies it in, as it does today.
        [_v3_trace("tr-1", "2"), _v3_trace("tr-2").to_json()],
        pd.DataFrame({"trace": [_v3_trace("tr-1", "2"), _v3_trace("tr-2")]}),
    ],
)
def test_add_review_queue_items_session_traces(labeling_store, traces):
    session = _session([])
    with mock.patch(_CALL) as mock_call:
        items = add_review_queue_items(session, traces=traces)
    assert items is None
    mock_call.assert_not_called()
    [call] = labeling_store.add_traces_to_session.call_args_list
    assert call.args[0] is session
    assert [t.info.trace_id for t in call.args[1]] == ["tr-1", "tr-2"]


def test_add_review_queue_items_session_fetches_trace_ids(labeling_store):
    fetched = {"tr-1": _v3_trace("tr-1"), "tr-2": _v3_trace("tr-2")}
    with (
        mock.patch(_FETCH_TRACE, side_effect=fetched.get),
        mock.patch(_CALL_API) as mock_call_api,
    ):
        add_review_queue_items(_session([]), trace_ids=["tr-1", "tr-2"])
    [call] = labeling_store.add_traces_to_session.call_args_list
    assert call.args[1] == [fetched["tr-1"], fetched["tr-2"]]
    # `tr-` IDs need no lookup of where the experiment stores its traces.
    mock_call_api.assert_not_called()


def test_add_review_queue_items_session_finds_plain_ids_in_the_sessions_experiment(
    labeling_store,
):
    # Not in the active experiment's location, which `mlflow.get_trace` would use.
    with (
        mock.patch(_FETCH_TRACE, side_effect=lambda trace_id: _v3_trace(trace_id)) as mock_fetch,
        mock.patch(_CALL_API, return_value=_experiment_at("main.traces.pfx")) as mock_call_api,
    ):
        add_review_queue_items(_session([]), trace_ids=["tr-1", "a1", "trace:/main.other.pfx/b1"])
    mock_call_api.assert_called_once_with(
        "GET", "/api/2.0/mlflow/experiments/get", params={"experiment_id": "1"}
    )
    assert [c.args[0] for c in mock_fetch.call_args_list] == [
        "tr-1",
        "trace:/main.traces.pfx/a1",
        "trace:/main.other.pfx/b1",
    ]


@pytest.mark.parametrize("error_code", [NOT_FOUND, RESOURCE_DOES_NOT_EXIST])
def test_fetch_trace_returns_none_for_a_missing_trace(error_code):
    with mock.patch(_TRACING_CLIENT) as mock_client:
        mock_client.return_value.get_trace.side_effect = MlflowException(
            "missing", error_code=error_code
        )
        assert _fetch_trace("tr-1") is None
    mock_client.return_value.get_trace.assert_called_once_with("tr-1")


def test_fetch_trace_raises_other_errors():
    with mock.patch(_TRACING_CLIENT) as mock_client:
        mock_client.return_value.get_trace.side_effect = MlflowException(
            "denied", error_code=PERMISSION_DENIED
        )
        with pytest.raises(MlflowException, match="denied"):
            _fetch_trace("tr-1")


def test_add_review_queue_items_session_missing_trace_adds_nothing(labeling_store):
    with mock.patch(_FETCH_TRACE, side_effect=[_v3_trace("tr-1"), None]):
        with pytest.raises(MlflowException, match="Trace 'tr-9' was not found") as e:
            add_review_queue_items(_session([]), trace_ids=["tr-1", "tr-9"])
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    labeling_store.add_traces_to_session.assert_not_called()


@pytest.mark.parametrize("record_ids", [None, ["r1"]])
def test_add_review_queue_items_session_dataset(labeling_store, record_ids):
    session = _session([])
    with mock.patch(_CALL) as mock_call:
        add_review_queue_items(session, dataset="main.evals.set_a", dataset_record_ids=record_ids)
    mock_call.assert_not_called()
    labeling_store.add_dataset_to_session.assert_called_once_with(
        session, "main.evals.set_a", record_ids
    )


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (("rq1",), {"dataset": "main.evals.set_a"}, "takes no `queue_id`"),
        ((), {"dataset_id": "ds1", "dataset_record_ids": ["r1"]}, "instead of `dataset_id`"),
        ((), {"dataset_record_ids": ["r1"]}, "`dataset` is required"),
        ((), {}, "Specify `trace_ids`, `traces` or `dataset`"),
        ((), {"trace_ids": ["tr-1"], "assignees": ["a@x.com"]}, "can't take `assignees`"),
        ((), {"trace_ids": ["tr-1"], "assignees": ""}, "`assignees` must be a list"),
    ],
)
def test_add_review_queue_items_session_validation(labeling_store, args, kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            add_review_queue_items(_session([]), *args, **kwargs)
    mock_call.assert_not_called()
    labeling_store.add_traces_to_session.assert_not_called()
    labeling_store.add_dataset_to_session.assert_not_called()


def test_add_review_queue_items_requires_queue_id():
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="`queue_id` is required"):
            add_review_queue_items("1", trace_ids=["tr-1"])
    mock_call.assert_not_called()


@pytest.mark.parametrize(
    ("function", "args", "kwargs"),
    [
        (remove_review_queue_items, (), {"item_ids": ["i1"]}),
        (remove_review_queue_items, (["i1"],), {}),
        (list_review_queue_items, (), {}),
        (set_review_queue_item_status, (), {"item_id": "i1", "status": "COMPLETE"}),
        (set_review_queue_item_status, ("i1", "COMPLETE"), {}),
        (update_review_queue, (), {"display_name": "New name"}),
        (resolve_effective_review_questions, (), {}),
        (set_review_queue_item_assignees, (), {"item_id": "i1", "assignees": ["a@x.com"]}),
        (add_review_queue_item_assignees, (), {"item_ids": ["i1"], "assignees": ["a@x.com"]}),
        (remove_review_queue_item_assignees, (), {"item_ids": ["i1"], "assignees": ["a@x.com"]}),
        (assign_review_queue_items, (), {"strategy": "ROUND_ROBIN", "assignees_per_item": 1}),
    ],
)
def test_queue_only_functions_reject_sessions(function, args, kwargs):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="works on review queues only") as e:
            function(_session([]), *args, **kwargs)
        with pytest.raises(MlflowException, match="works on review queues only"):
            function(experiment_id=_session([]), **kwargs)
    assert f"`{function.__name__}`" in e.value.message
    assert "`migrate_labeling_session`" in e.value.message
    mock_call.assert_not_called()


@pytest.mark.parametrize(
    "function",
    [
        remove_review_queue_items,
        list_review_queue_items,
        set_review_queue_item_status,
        update_review_queue,
        resolve_effective_review_questions,
        set_review_queue_item_assignees,
        add_review_queue_item_assignees,
        remove_review_queue_item_assignees,
    ],
)
def test_queue_only_functions_keep_their_signatures(function):
    assert inspect.signature(function).parameters["queue_id"].default is inspect.Parameter.empty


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


@pytest.mark.parametrize("assignees", ["a@x.com", ""])
def test_add_review_queue_items_rejects_assignees_as_a_string(assignees):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match="`assignees` must be a list"):
            add_review_queue_items("1", "rq1", trace_ids=["tr-1"], assignees=assignees)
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
        ({"assignee": ""}, "`assignee` can't be empty"),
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


_GET_DATASET = "mlflow.genai.databricks.review_queues.api.get_dataset"


def _synced_trace(request, *, location=None, tags=None, metadata=None, assessments=()):
    return mock.Mock(
        data=mock.Mock(request=request),
        info=mock.Mock(
            trace_location=location or TraceLocation.from_experiment_id("1"),
            trace_metadata=metadata or {},
            tags=tags or {},
            assessments=list(assessments),
        ),
    )


def _items_page(items, token=None):
    return {"review_queue_items": items, **({"next_page_token": token} if token else {})}


def _trace_item_dict(trace_id):
    return {
        **_ITEM,
        "name": f"experiments/1/reviewQueues/rq1/items/{trace_id}",
        "v4_trace": {"trace_id": trace_id},
    }


_RECORD_ITEM = {
    "name": "experiments/1/reviewQueues/rq1/items/r1",
    "kind": "DATASET_RECORD",
    "status": "COMPLETE",
    "dataset_record": {"dataset_id": "ds1", "dataset_record_id": "r1"},
}


def test_sync_review_queue_to_dataset_copies_the_queues_traces(caplog):
    v3 = _synced_trace(
        '{"question": "hi"}',
        tags={"mlflow.user": "alice@example.com"},
        assessments=[
            Expectation(name="answer", value="hello"),
            Feedback(name="correct", value=True),
        ],
    )
    uc = _synced_trace('{"question": "bye"}', metadata={"reviewApp.userName": "bob@example.com"})
    items = "experiments/1/reviewQueues/rq1/items"
    pages = {
        None: _items_page([_trace_item_dict("tr-1"), _RECORD_ITEM], token="tok"),
        "tok": _items_page([_trace_item_dict("a" * 32)]),
    }
    traces = {"tr-1": v3, f"trace:/main.traces.pfx/{'a' * 32}": uc}
    with (
        mock.patch(
            _CALL, side_effect=lambda m, p, params=None: pages[params["page_token"]]
        ) as mock_call,
        mock.patch(_CALL_API, return_value=_experiment_at("main.traces.pfx")),
        mock.patch(_FETCH_TRACE, side_effect=traces.get) as mock_fetch,
        mock.patch(_GET_DATASET) as mock_get_dataset,
        caplog.at_level(logging.INFO, logger="mlflow.genai.databricks.review_queues.api"),
    ):
        result = sync_review_queue_to_dataset("1", "rq1", "main.evals.set_a")
    assert result is None
    # The `tr-` trace keeps its ID even though the experiment stores traces in Unity Catalog.
    assert [c.args[0] for c in mock_fetch.call_args_list] == list(traces)
    assert {c.args[1] for c in mock_call.call_args_list} == {items}
    mock_get_dataset.assert_called_once_with(name="main.evals.set_a")
    mock_get_dataset.return_value.merge_records.assert_called_once_with([
        {
            "inputs": {"question": "hi"},
            "trace": v3,
            "source_id": "alice@example.com",
            "source_type": "HUMAN",
            "tags": {"mlflow.user": "alice@example.com"},
            "expectations": {"answer": "hello"},
        },
        {
            "inputs": {"question": "bye"},
            "trace": uc,
            "source_id": "bob@example.com",
            "source_type": "HUMAN",
        },
    ])
    assert "Skipped 1 dataset records in review queue 'rq1'" in caplog.text


def test_sync_review_queue_to_dataset_skips_traces_it_cant_find(caplog):
    found = _synced_trace(None)
    with (
        mock.patch(
            _CALL, return_value=_items_page([_trace_item_dict("tr-1"), _trace_item_dict("tr-2")])
        ),
        mock.patch(_CALL_API) as mock_call_api,
        mock.patch(_FETCH_TRACE, side_effect=[None, found]),
        mock.patch(_GET_DATASET) as mock_get_dataset,
        caplog.at_level(logging.INFO, logger="mlflow.genai.databricks.review_queues.api"),
    ):
        sync_review_queue_to_dataset("1", "rq1", "main.evals.set_a")
    # Traces stored in MLflow need no lookup of where the experiment keeps its traces.
    mock_call_api.assert_not_called()
    mock_get_dataset.return_value.merge_records.assert_called_once_with([
        {"inputs": {}, "trace": found}
    ])
    assert "Trace 'tr-1' in review queue 'rq1' wasn't found." in caplog.text


_UC_LOCATION = TraceLocation.from_databricks_uc_table_prefix("main", "traces", "pfx")


@pytest.mark.parametrize(
    ("request_json", "location", "inputs"),
    [
        ('{"question": "hi"}', None, {"question": "hi"}),
        # How a trace stored in Unity Catalog comes back.
        ('"{\\"question\\": \\"hi\\"}"', _UC_LOCATION, {"question": "hi"}),
        ('"just text"', _UC_LOCATION, "just text"),
        # Outside Unity Catalog, a string input stays a string even when it looks like JSON.
        ('"{\\"question\\": \\"hi\\"}"', None, '{"question": "hi"}'),
        ('"just text"', None, "just text"),
        # A request that isn't JSON is kept as it is, rather than failing the sync.
        ("not json", None, "not json"),
        ("not json", _UC_LOCATION, "not json"),
    ],
)
def test_sync_review_queue_to_dataset_decodes_inputs(request_json, location, inputs):
    trace = _synced_trace(request_json, location=location)
    with (
        mock.patch(_CALL, return_value=_items_page([_trace_item_dict("tr-1")])),
        mock.patch(_FETCH_TRACE, return_value=trace),
        mock.patch(_GET_DATASET) as mock_get_dataset,
    ):
        sync_review_queue_to_dataset("1", "rq1", "main.evals.set_a")
    [records] = mock_get_dataset.return_value.merge_records.call_args.args
    assert records[0]["inputs"] == inputs


def test_sync_review_queue_to_dataset_keeps_the_newest_expectation_of_each_name():
    trace = _synced_trace(
        '{"question": "hi"}',
        assessments=[
            Expectation(name="answer", value="old", last_update_time_ms=1),
            Expectation(name="answer", value="new", last_update_time_ms=3),
            Expectation(name="answer", value="middle", last_update_time_ms=2),
            Expectation(name="tone", value="formal", last_update_time_ms=1),
        ],
    )
    with (
        mock.patch(_CALL, return_value=_items_page([_trace_item_dict("tr-1")])),
        mock.patch(_FETCH_TRACE, return_value=trace),
        mock.patch(_GET_DATASET) as mock_get_dataset,
    ):
        sync_review_queue_to_dataset("1", "rq1", "main.evals.set_a")
    [records] = mock_get_dataset.return_value.merge_records.call_args.args
    assert records[0]["expectations"] == {"answer": "new", "tone": "formal"}


def test_sync_review_queue_to_dataset_with_no_traces_merges_nothing(caplog):
    with (
        mock.patch(_CALL, return_value=_items_page([_RECORD_ITEM])),
        mock.patch(_GET_DATASET) as mock_get_dataset,
        caplog.at_level(logging.INFO, logger="mlflow.genai.databricks.review_queues.api"),
    ):
        sync_review_queue_to_dataset("1", "rq1", "main.evals.set_a")
    mock_get_dataset.assert_not_called()
    assert "Review queue 'rq1' has no traces to sync" in caplog.text


def test_sync_review_queue_to_dataset_session(labeling_store):
    session = _session([])
    with mock.patch(_CALL) as mock_call, mock.patch(_GET_DATASET) as mock_get_dataset:
        sync_review_queue_to_dataset(session, dataset_name="main.evals.set_a")
    labeling_store.sync_session_expectations.assert_called_once_with(session, "main.evals.set_a")
    mock_call.assert_not_called()
    mock_get_dataset.assert_not_called()


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((_session([]), "main.evals.set_a"), {}, "Pass `dataset_name` by keyword"),
        ((_session([]),), {}, "`dataset_name` is required"),
        (("1",), {"dataset_name": "main.evals.set_a"}, "`queue_id` is required"),
        (("1", "rq1"), {}, "`dataset_name` is required"),
    ],
)
def test_sync_review_queue_to_dataset_validation(labeling_store, args, kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            sync_review_queue_to_dataset(*args, **kwargs)
    mock_call.assert_not_called()
    labeling_store.sync_session_expectations.assert_not_called()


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


# ---- Assignment strategies ----

_ASSIGN = f"{_PARENT}/items:assign"


def _assign_response(method, path, *, json=None, params=None):
    names = json.get("names", [f"{_PARENT}/items/i0"])
    return {"review_queue_items": [{**_ITEM, "name": n, "assignees": ["a@x.com"]} for n in names]}


def test_assign_review_queue_items_round_robin():
    with mock.patch(_CALL, side_effect=_assign_response) as mock_call:
        items = assign_review_queue_items(
            "123", "rq-1", strategy="ROUND_ROBIN", assignees_per_item=2, item_ids=["i0", "i1", "i0"]
        )
    parent = "experiments/123/reviewQueues/rq-1"
    mock_call.assert_called_once_with(
        "POST",
        f"{parent}/items:assign",
        json={
            "strategy": {"type": "ROUND_ROBIN", "assignees_per_item": 2},
            "names": [f"{parent}/items/i0", f"{parent}/items/i1"],
        },
    )
    assert [i.item_id for i in items] == ["i0", "i1"]
    assert items[0].assignees == ["a@x.com"]


def test_assign_review_queue_items_least_assigned_over_the_whole_queue():
    with mock.patch(_CALL, side_effect=_assign_response) as mock_call:
        items = assign_review_queue_items(
            "1",
            "rq1",
            strategy="LEAST_ASSIGNED",
            assignees_per_item=1,
            candidates=["Alice@example.com", "Alice@example.com", "b@x.com"],
        )
    mock_call.assert_called_once_with(
        "POST",
        _ASSIGN,
        json={
            "strategy": {
                "type": "LEAST_ASSIGNED",
                "assignees_per_item": 1,
                "candidates": ["Alice@example.com", "b@x.com"],
            },
        },
    )
    assert [i.item_id for i in items] == ["i0"]


def test_assign_review_queue_items_with_no_eligible_items_returns_nothing():
    with mock.patch(_CALL, return_value={}) as mock_call:
        assert (
            assign_review_queue_items("1", "rq1", strategy="ROUND_ROBIN", assignees_per_item=1)
            == []
        )
    mock_call.assert_called_once_with(
        "POST", _ASSIGN, json={"strategy": {"type": "ROUND_ROBIN", "assignees_per_item": 1}}
    )


def test_assign_review_queue_items_with_no_item_ids_sends_nothing():
    with mock.patch(_CALL) as mock_call:
        assert (
            assign_review_queue_items(
                "1", "rq1", strategy="ROUND_ROBIN", assignees_per_item=1, item_ids=[]
            )
            == []
        )
    mock_call.assert_not_called()


def test_assign_review_queue_items_batches_of_100():
    item_ids = [f"i{i}" for i in range(250)]
    with mock.patch(_CALL, side_effect=_assign_response) as mock_call:
        items = assign_review_queue_items(
            "1", "rq1", strategy="ROUND_ROBIN", assignees_per_item=1, item_ids=item_ids
        )
    assert [len(c.kwargs["json"]["names"]) for c in mock_call.call_args_list] == [100, 100, 50]
    for c in mock_call.call_args_list:
        assert c.args == ("POST", _ASSIGN)
        assert c.kwargs["json"]["strategy"] == {"type": "ROUND_ROBIN", "assignees_per_item": 1}
    assert [n for c in mock_call.call_args_list for n in c.kwargs["json"]["names"]] == (
        _item_names(250)
    )
    assert [i.item_id for i in items] == item_ids


def test_assign_review_queue_items_reports_the_earlier_batches_when_a_later_one_fails():
    error = MlflowException("b@x.com is not a member of the queue.", INVALID_PARAMETER_VALUE)
    first = _assign_response("POST", _ASSIGN, json={"names": _item_names(100)})
    with mock.patch(_CALL, side_effect=[first, error]) as mock_call:
        with pytest.raises(MlflowException, match="Assigned 100 of 250 items") as e:
            assign_review_queue_items(
                "1",
                "rq1",
                strategy="ROUND_ROBIN",
                assignees_per_item=1,
                item_ids=[f"i{i}" for i in range(250)],
            )
    assert mock_call.call_count == 2
    assert "repeating the call is safe" in e.value.message
    assert "b@x.com is not a member of the queue." in e.value.message
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


def test_assign_review_queue_items_first_batch_failure_is_unchanged():
    error = MlflowException("Assignment strategies are disabled.", FEATURE_DISABLED)
    with mock.patch(_CALL, side_effect=error) as mock_call:
        with pytest.raises(MlflowException, match="^Assignment strategies are disabled.$") as e:
            assign_review_queue_items(
                "1", "rq1", strategy="ROUND_ROBIN", assignees_per_item=1, item_ids=["i0"]
            )
    assert e.value.error_code == "FEATURE_DISABLED"
    mock_call.assert_called_once_with(
        "POST",
        _ASSIGN,
        json={
            "strategy": {"type": "ROUND_ROBIN", "assignees_per_item": 1},
            "names": _item_names(1),
        },
    )


def test_assign_review_queue_items_preview_failure_says_nothing_was_assigned():
    error = MlflowException("Transient error.", INVALID_PARAMETER_VALUE)
    first = _assign_response("POST", _ASSIGN, json={"names": _item_names(100)})
    with mock.patch(_CALL, side_effect=[first, error]):
        with pytest.raises(MlflowException, match="Previewed 100 of 150 items") as e:
            assign_review_queue_items(
                "1",
                "rq1",
                strategy="ROUND_ROBIN",
                assignees_per_item=1,
                item_ids=[f"i{i}" for i in range(150)],
                validate_only=True,
            )
    assert "nothing was assigned" in e.value.message
    assert "may also have assigned" not in e.value.message


def test_assign_review_queue_items_validate_only():
    with mock.patch(_CALL, side_effect=_assign_response) as mock_call:
        items = assign_review_queue_items(
            "1",
            "rq1",
            strategy="LEAST_ASSIGNED",
            assignees_per_item=1,
            item_ids=["i0"],
            validate_only=True,
        )
    mock_call.assert_called_once_with(
        "POST",
        _ASSIGN,
        json={
            "strategy": {"type": "LEAST_ASSIGNED", "assignees_per_item": 1},
            "validate_only": True,
            "names": _item_names(1),
        },
    )
    assert [(i.item_id, i.assignees) for i in items] == [("i0", ["a@x.com"])]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"strategy": "RANDOM", "assignees_per_item": 1}, "`strategy` must be one of"),
        ({"strategy": "ROUND_ROBIN", "assignees_per_item": 0}, "must be at least 1"),
        (
            {"strategy": "ROUND_ROBIN", "assignees_per_item": 1, "item_ids": "i0"},
            "`item_ids` must be a list",
        ),
        (
            {"strategy": "ROUND_ROBIN", "assignees_per_item": 1, "candidates": "a@x.com"},
            "`candidates` must be a list",
        ),
        (
            {"strategy": "ROUND_ROBIN", "assignees_per_item": 1, "candidates": []},
            "`candidates` must not be empty. Omit it",
        ),
    ],
)
def test_assign_review_queue_items_validates_arguments(kwargs, match):
    with mock.patch(_CALL) as mock_call:
        with pytest.raises(MlflowException, match=match):
            assign_review_queue_items("1", "rq1", **kwargs)
    mock_call.assert_not_called()


def test_assign_review_queue_items_retries_aborted(no_sleep):
    aborted = MlflowException("Transaction conflict.", ABORTED)
    ok = _assign_response("POST", _ASSIGN, json={})
    with mock.patch(_CALL, side_effect=[aborted, ok]) as mock_call:
        items = assign_review_queue_items("1", "rq1", strategy="ROUND_ROBIN", assignees_per_item=1)
    assert mock_call.call_count == 2
    assert mock_call.call_args_list[0] == mock_call.call_args_list[1]
    assert no_sleep.call_count == 1
    assert [i.item_id for i in items] == ["i0"]


def test_assign_review_queue_items_sends_identical_requests_when_repeated():
    def call():
        assign_review_queue_items(
            "1",
            "rq1",
            strategy="LEAST_ASSIGNED",
            assignees_per_item=2,
            candidates=["a@x.com", "b@x.com"],
            item_ids=[f"i{i}" for i in range(150)],
        )

    with mock.patch(_CALL, side_effect=_assign_response) as first:
        call()
    with mock.patch(_CALL, side_effect=_assign_response) as second:
        call()
    assert first.call_args_list == second.call_args_list
